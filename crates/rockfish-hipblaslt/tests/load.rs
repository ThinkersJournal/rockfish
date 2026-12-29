// SPDX-License-Identifier: MIT OR Apache-2.0
//! Without hipBLASLt a handle is a load error; with it, creating one works.
//! Each branch prints which it took. A "skipped" or "absent" line proves nothing
//! about GEMM, which is UNVERIFIED.

use rockfish_hip::Device;
use rockfish_hipblaslt::{Error, Handle};

#[test]
fn handle_creation_is_a_load_error_without_hipblaslt() {
    let device = match Device::get(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipped: no HIP device ({e})");
            return;
        }
    };
    match Handle::new(device) {
        Err(Error::Load(e)) => eprintln!("hipBLASLt absent: {e}"),
        Ok(h) => h.synchronize().expect("an idle stream synchronizes"),
        Err(e) => panic!("unexpected error: {e}"),
    }
}
