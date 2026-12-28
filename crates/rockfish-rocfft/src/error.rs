// SPDX-License-Identifier: MIT OR Apache-2.0
//! The error type of the safe layer.

use rockfish_core::LoadError;
use rockfish_rocfft_sys::*;

/// Why a `rockfish-rocfft` call failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The rocFFT library, or the entry point for this call, is absent.
    #[error(transparent)]
    Load(#[from] LoadError),
    /// A `rockfish-hip` call made on rocFFT's behalf failed.
    #[error(transparent)]
    Hip(#[from] rockfish_hip::Error),
    /// A rocFFT call returned a non-success status.
    #[error("{call} failed: {name} ({code})")]
    Api {
        /// The rocFFT function that failed.
        call: &'static str,
        /// The raw `rocfft_status`.
        code: rocfft_status,
        /// Its name, such as `rocfft_status_invalid_arg_value`.
        name: String,
    },
    /// The safe layer refused the call before reaching rocFFT.
    #[error("{0}")]
    Misuse(&'static str),
}

/// `Result` with [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Name of a status code, from the constants in the vendored `rocfft.h`.
#[allow(non_upper_case_globals, reason = "bindgen constant names")]
pub fn builtin_name(code: rocfft_status) -> Option<&'static str> {
    Some(match code {
        rocfft_status_e_rocfft_status_success => "rocfft_status_success",
        rocfft_status_e_rocfft_status_failure => "rocfft_status_failure",
        rocfft_status_e_rocfft_status_invalid_arg_value => "rocfft_status_invalid_arg_value",
        rocfft_status_e_rocfft_status_invalid_dimensions => "rocfft_status_invalid_dimensions",
        rocfft_status_e_rocfft_status_invalid_array_type => "rocfft_status_invalid_array_type",
        rocfft_status_e_rocfft_status_invalid_strides => "rocfft_status_invalid_strides",
        rocfft_status_e_rocfft_status_invalid_distance => "rocfft_status_invalid_distance",
        rocfft_status_e_rocfft_status_invalid_offset => "rocfft_status_invalid_offset",
        rocfft_status_e_rocfft_status_invalid_work_buffer => "rocfft_status_invalid_work_buffer",
        _ => return None,
    })
}

/// Turn a status into `Ok(())` or an [`Error::Api`] naming `call`.
pub(crate) fn check(call: &'static str, code: rocfft_status) -> Result<()> {
    if code == rocfft_status_e_rocfft_status_success {
        return Ok(());
    }
    let name = builtin_name(code).map_or_else(|| format!("rocfft_status({code})"), str::to_owned);
    Err(Error::Api { call, code, name })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_header_status_has_a_name_and_success_is_ok() {
        for code in 0..=8 {
            assert!(builtin_name(code).is_some(), "no name for {code}");
        }
        assert_eq!(builtin_name(9), None);
        assert!(check("x", 0).is_ok());
        match check("rocfft_execute", 8) {
            Err(Error::Api { name, .. }) => {
                assert_eq!(name, "rocfft_status_invalid_work_buffer");
            }
            other => panic!("expected Api error, got {other:?}"),
        }
    }
}
