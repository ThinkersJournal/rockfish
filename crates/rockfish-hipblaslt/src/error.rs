// SPDX-License-Identifier: MIT OR Apache-2.0
//! The error type of the safe layer.

use rockfish_core::LoadError;
use rockfish_hipblaslt_sys::*;

/// Why a `rockfish-hipblaslt` call failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The hipBLASLt library, or the entry point for this call, is absent.
    #[error(transparent)]
    Load(#[from] LoadError),
    /// A `rockfish-hip` call made on hipBLASLt's behalf failed.
    #[error(transparent)]
    Hip(#[from] rockfish_hip::Error),
    /// A hipBLASLt call, or the algorithm it offered, returned a non-success status.
    #[error("{call} failed: {name} ({code})")]
    Api {
        /// The hipBLASLt function that failed.
        call: &'static str,
        /// The raw `hipblasStatus_t`.
        code: hipblasStatus_t,
        /// Its name, such as `HIPBLAS_STATUS_INVALID_VALUE`.
        name: String,
    },
    /// hipBLASLt offered no algorithm for this shape and these types.
    #[error("hipBLASLt offered no algorithm for this shape")]
    NoAlgorithm,
    /// The algorithm hipBLASLt offered needs more workspace than the handle
    /// allows; see `Handle::set_max_workspace_bytes`.
    #[error("the algorithm needs {needed} bytes of workspace; the limit is {limit}")]
    WorkspaceLimit {
        /// Bytes the algorithm asked for.
        needed: usize,
        /// The handle's limit.
        limit: usize,
    },
    /// The safe layer refused the call before reaching hipBLASLt.
    #[error("{0}")]
    Misuse(&'static str),
}

/// `Result` with [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Name of a status code, from the constants in the vendored `hipblas-common.h`.
#[allow(non_upper_case_globals, reason = "bindgen constant names")]
pub fn builtin_name(code: hipblasStatus_t) -> Option<&'static str> {
    Some(match code {
        hipblasStatus_t_HIPBLAS_STATUS_SUCCESS => "HIPBLAS_STATUS_SUCCESS",
        hipblasStatus_t_HIPBLAS_STATUS_NOT_INITIALIZED => "HIPBLAS_STATUS_NOT_INITIALIZED",
        hipblasStatus_t_HIPBLAS_STATUS_ALLOC_FAILED => "HIPBLAS_STATUS_ALLOC_FAILED",
        hipblasStatus_t_HIPBLAS_STATUS_INVALID_VALUE => "HIPBLAS_STATUS_INVALID_VALUE",
        hipblasStatus_t_HIPBLAS_STATUS_MAPPING_ERROR => "HIPBLAS_STATUS_MAPPING_ERROR",
        hipblasStatus_t_HIPBLAS_STATUS_EXECUTION_FAILED => "HIPBLAS_STATUS_EXECUTION_FAILED",
        hipblasStatus_t_HIPBLAS_STATUS_INTERNAL_ERROR => "HIPBLAS_STATUS_INTERNAL_ERROR",
        hipblasStatus_t_HIPBLAS_STATUS_NOT_SUPPORTED => "HIPBLAS_STATUS_NOT_SUPPORTED",
        hipblasStatus_t_HIPBLAS_STATUS_ARCH_MISMATCH => "HIPBLAS_STATUS_ARCH_MISMATCH",
        hipblasStatus_t_HIPBLAS_STATUS_HANDLE_IS_NULLPTR => "HIPBLAS_STATUS_HANDLE_IS_NULLPTR",
        hipblasStatus_t_HIPBLAS_STATUS_INVALID_ENUM => "HIPBLAS_STATUS_INVALID_ENUM",
        hipblasStatus_t_HIPBLAS_STATUS_UNKNOWN => "HIPBLAS_STATUS_UNKNOWN",
        _ => return None,
    })
}

/// Turn a status into `Ok(())` or an [`Error::Api`] naming `call`.
pub(crate) fn check(call: &'static str, code: hipblasStatus_t) -> Result<()> {
    if code == hipblasStatus_t_HIPBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    let name = builtin_name(code).map_or_else(|| format!("hipblasStatus_t({code})"), str::to_owned);
    Err(Error::Api { call, code, name })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_header_status_has_a_name_and_success_is_ok() {
        for code in 0..=11 {
            assert!(builtin_name(code).is_some(), "no name for {code}");
        }
        assert_eq!(builtin_name(12), None);
        assert!(check("x", 0).is_ok());
        match check("hipblasLtMatmul", 8) {
            Err(Error::Api { name, .. }) => assert_eq!(name, "HIPBLAS_STATUS_ARCH_MISMATCH"),
            other => panic!("expected Api error, got {other:?}"),
        }
    }
}
