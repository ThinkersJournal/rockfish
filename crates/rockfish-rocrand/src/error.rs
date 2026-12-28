// SPDX-License-Identifier: MIT OR Apache-2.0
//! The error type of the safe layer.

use rockfish_core::LoadError;
use rockfish_rocrand_sys::*;

/// Why a `rockfish-rocrand` call failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The rocRAND library, or the entry point for this call, is absent.
    #[error(transparent)]
    Load(#[from] LoadError),
    /// A `rockfish-hip` call made on rocRAND's behalf failed.
    #[error(transparent)]
    Hip(#[from] rockfish_hip::Error),
    /// A rocRAND call returned a non-success status.
    #[error("{call} failed: {name} ({code})")]
    Api {
        /// The rocRAND function that failed.
        call: &'static str,
        /// The raw `rocrand_status`.
        code: rocrand_status,
        /// Its name, such as `ROCRAND_STATUS_OUT_OF_RANGE`.
        name: String,
    },
    /// The safe layer refused the call before reaching rocRAND.
    #[error("{0}")]
    Misuse(&'static str),
}

/// `Result` with [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Name of a status code, from the constants in the vendored `rocrand.h`.
#[allow(non_upper_case_globals, reason = "bindgen constant names")]
pub fn builtin_name(code: rocrand_status) -> Option<&'static str> {
    Some(match code {
        rocrand_status_ROCRAND_STATUS_SUCCESS => "ROCRAND_STATUS_SUCCESS",
        rocrand_status_ROCRAND_STATUS_VERSION_MISMATCH => "ROCRAND_STATUS_VERSION_MISMATCH",
        rocrand_status_ROCRAND_STATUS_NOT_CREATED => "ROCRAND_STATUS_NOT_CREATED",
        rocrand_status_ROCRAND_STATUS_ALLOCATION_FAILED => "ROCRAND_STATUS_ALLOCATION_FAILED",
        rocrand_status_ROCRAND_STATUS_TYPE_ERROR => "ROCRAND_STATUS_TYPE_ERROR",
        rocrand_status_ROCRAND_STATUS_OUT_OF_RANGE => "ROCRAND_STATUS_OUT_OF_RANGE",
        rocrand_status_ROCRAND_STATUS_LENGTH_NOT_MULTIPLE => "ROCRAND_STATUS_LENGTH_NOT_MULTIPLE",
        rocrand_status_ROCRAND_STATUS_DOUBLE_PRECISION_REQUIRED => {
            "ROCRAND_STATUS_DOUBLE_PRECISION_REQUIRED"
        }
        rocrand_status_ROCRAND_STATUS_LAUNCH_FAILURE => "ROCRAND_STATUS_LAUNCH_FAILURE",
        rocrand_status_ROCRAND_STATUS_INTERNAL_ERROR => "ROCRAND_STATUS_INTERNAL_ERROR",
        _ => return None,
    })
}

/// Turn a status into `Ok(())` or an [`Error::Api`] naming `call`.
pub(crate) fn check(call: &'static str, code: rocrand_status) -> Result<()> {
    if code == rocrand_status_ROCRAND_STATUS_SUCCESS {
        return Ok(());
    }
    let name = builtin_name(code).map_or_else(|| format!("rocrand_status({code})"), str::to_owned);
    Err(Error::Api { call, code, name })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_header_status_has_a_name_and_success_is_ok() {
        for code in std::iter::once(0).chain(100..=108) {
            assert!(builtin_name(code).is_some(), "no name for {code}");
        }
        assert_eq!(builtin_name(109), None);
        assert!(check("x", 0).is_ok());
        match check("rocrand_generate", 105) {
            Err(Error::Api { name, .. }) => {
                assert_eq!(name, "ROCRAND_STATUS_LENGTH_NOT_MULTIPLE");
            }
            other => panic!("expected Api error, got {other:?}"),
        }
    }
}
