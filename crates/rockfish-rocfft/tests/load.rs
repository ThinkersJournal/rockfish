// SPDX-License-Identifier: MIT OR Apache-2.0
//! Without rocFFT a plan is a load error; with it, making one works. Each branch
//! prints which it took. A "skipped" or "absent" line proves nothing about the
//! transforms, which are UNVERIFIED.

use rockfish_hip::Device;
use rockfish_rocfft::{Error, Plan, PlanSpec, Transform};

#[test]
fn planning_is_a_load_error_without_rocfft() {
    let device = match Device::get(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipped: no HIP device ({e})");
            return;
        }
    };
    let spec = PlanSpec::new(Transform::ComplexForward, &[16]);
    match Plan::<f32>::new(device, &spec) {
        Err(Error::Load(e)) => eprintln!("rocFFT absent: {e}"),
        Ok(plan) => plan.synchronize().expect("an idle stream synchronizes"),
        Err(e) => panic!("unexpected error: {e}"),
    }
}
