// SPDX-License-Identifier: MIT OR Apache-2.0
//! Without rocRAND a generator is a load error; with it, making one works. Each
//! branch prints which it took. A "skipped" or "absent" line proves nothing
//! about the numbers, which are UNVERIFIED.

use rockfish_hip::Device;
use rockfish_rocrand::{Error, Generator, Rng};

#[test]
fn creating_a_generator_is_a_load_error_without_rocrand() {
    let device = match Device::get(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipped: no HIP device ({e})");
            return;
        }
    };
    match Generator::new(device, Rng::Default) {
        Err(Error::Load(e)) => eprintln!("rocRAND absent: {e}"),
        Ok(g) => g.synchronize().expect("an idle stream synchronizes"),
        Err(e) => panic!("unexpected error: {e}"),
    }
}
