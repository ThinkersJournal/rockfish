// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unpopped 0.66.0 take. **What this shows:** (1) `Stmt::ScheduleHint` is IGNORED: a kernel carrying
//! one lowers to HIP text byte-equal to the same kernel without it (top level only; nested placement is not tested);
//! (2) each of the 22 new libm members (`UnaryOp` x15, `BinaryOp` x7) is refused with a typed `Err`,
//! never a panic, by the typing gate or by this emitter's by-name decline. **What it does not show:**
//! a `__builtin_amdgcn_sched_barrier` lowering (a later row, UNVERIFIED) nor any HIP spelling of a libm
//! member (later rows), nor anything on a device.

use rockfish_hip_emit::Hip;
use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, KernelFn, LocalDecl, ScheduleHint, Stmt};
use unpopped_vocab::ElementKind;

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "hint_k",
        ElementKind::F32,
        vec![],
        vec![LocalDecl::scalar(ElementKind::F32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}
fn let_(init: ScalarExpr) -> Stmt {
    Stmt::Let { local: 0, init }
}
fn c(v: f64) -> Box<ScalarExpr> {
    Box::new(ScalarExpr::Const(v))
}
fn hints() -> Vec<Stmt> {
    vec![
        Stmt::ScheduleHint {
            hint: ScheduleHint::Barrier { mask: 0 },
        },
        Stmt::ScheduleHint {
            hint: ScheduleHint::GroupBarrier {
                mask: 6,
                size: 2,
                id: 1,
            },
        },
    ]
}
fn text(body: Vec<Stmt>) -> String {
    Hip.lower_kernel(&kernel(body)).expect("lowers").source
}

#[test]
fn schedule_hint_does_not_change_the_emitted_text() {
    let one = || let_(ScalarExpr::Const(1.0));
    let plain = text(vec![
        one(),
        Stmt::Assign {
            local: 0,
            value: *c(2.0),
        },
    ]);
    let mut with = vec![one()];
    with.extend(hints());
    with.push(Stmt::Assign {
        local: 0,
        value: *c(2.0),
    });
    assert_eq!(
        plain,
        text(with),
        "a top-level ScheduleHint changed the text"
    );
    // Positive control: a different statement DOES change the text.
    assert_ne!(
        plain,
        text(vec![
            one(),
            Stmt::Assign {
                local: 0,
                value: *c(3.0)
            }
        ])
    );
}

#[test]
fn the_22_libm_members_are_refused_typed_not_panicked() {
    use BinaryOp as B;
    use UnaryOp as U;
    let unary = [
        U::Erfinv,
        U::Erfcinv,
        U::Erfcx,
        U::Normcdf,
        U::Normcdfinv,
        U::Tgamma,
        U::Sinpi,
        U::Cospi,
        U::J0,
        U::J1,
        U::Y0,
        U::Y1,
        U::CylBesselI0,
        U::CylBesselI1,
        U::RoundAway,
    ];
    let binary = [
        B::Hypot,
        B::Rhypot,
        B::Ldexp,
        B::RemIeee,
        B::Fdim,
        B::Jn,
        B::Yn,
    ];
    assert_eq!(unary.len() + binary.len(), 22);
    let mut refused = 0;
    for op in unary {
        let k = kernel(vec![let_(ScalarExpr::Unary(op, c(0.5)))]);
        assert!(Hip.lower_kernel(&k).is_err(), "{op:?} lowered");
        refused += 1;
    }
    for op in binary {
        let k = kernel(vec![let_(ScalarExpr::Binary(op, c(0.5), c(1.0)))]);
        assert!(Hip.lower_kernel(&k).is_err(), "{op:?} lowered");
        refused += 1;
    }
    assert_eq!(refused, 22);
    // Positive control: a spelled member of the same shape lowers, so refusal is about the op.
    let ok = kernel(vec![let_(ScalarExpr::Binary(
        BinaryOp::Max,
        c(0.5),
        c(1.0),
    ))]);
    assert!(Hip.lower_kernel(&ok).is_ok(), "control Max failed to lower");
}
