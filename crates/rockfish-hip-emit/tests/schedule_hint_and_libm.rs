// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unpopped 0.66.0 take. **What this shows:** (1) `Stmt::ScheduleHint` is IGNORED: a kernel carrying
//! one lowers to HIP text byte-equal to the same kernel without it (top level only; nested placement is not tested);
//! (2) each of the 22 new libm members (`UnaryOp` x15, `BinaryOp` x7) is either spelled as a C call (text only) or still refused by the Unpopped checker as not computed. **What it does not show:**
//! a `__builtin_amdgcn_sched_barrier` lowering (a later row, UNVERIFIED) nor that hipcc accepts these spellings
//! (UNVERIFIED), nor anything on a device.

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

/// Lower an elementwise cell of `n_in` f32 inputs on `rocm:gfx906` (scalar schedule), or say why not.
fn elementwise(n_in: u8, body: unpopped::ir::Expr) -> Result<String, String> {
    use unpopped::ir::OpDef;
    use unpopped::plan::try_build_plan;
    use unpopped_vocab::{OpCategory, OperandDesc, TargetId, structure_key};
    let a = OperandDesc::new(1, &[1 << 20], &[1], ElementKind::F32, 4);
    let cat = if n_in == 1 {
        OpCategory::UnaryElementwise
    } else {
        OpCategory::BinaryElementwise
    };
    let key = structure_key(
        cat,
        &vec![a; n_in as usize + 1],
        TargetId::parse("rocm:gfx906").expect("target"),
    );
    let o = OpDef::elementwise("libm_k", n_in, &[ElementKind::F32], body);
    let plan = try_build_plan(&o, &key).map_err(|e| format!("plan: {e:?}"))?;
    Hip.lower(&plan)
        .map(|k| k.source)
        .map_err(|e| format!("lower: {e:?}"))
}

#[test]
fn the_22_libm_members_are_spelled_as_hip_calls() {
    use BinaryOp as B;
    use UnaryOp as U;
    use unpopped::ir::{input, konst};
    // (op, C name without the `f` suffix). UNVERIFIED: the names are the C / CUDA ones the IR
    // cites; text only, nothing compiled by hipcc and nothing run on a device.
    let unary = [
        (U::Erfinv, "erfinv"),
        (U::Erfcinv, "erfcinv"),
        (U::Erfcx, "erfcx"),
        (U::Normcdf, "normcdf"),
        (U::Normcdfinv, "normcdfinv"),
        (U::Tgamma, "tgamma"),
        (U::Sinpi, "sinpi"),
        (U::Cospi, "cospi"),
        (U::J0, "j0"),
        (U::J1, "j1"),
        (U::Y0, "y0"),
        (U::Y1, "y1"),
        (U::CylBesselI0, "cyl_bessel_i0"),
        (U::CylBesselI1, "cyl_bessel_i1"),
        (U::RoundAway, "round"),
    ];
    // Ldexp / Jn / Yn carry an integer-valued float operand, cast to `int` at the call.
    let binary = [
        (B::Hypot, "hypot", "(in0[i], in1[i])"),
        (B::Rhypot, "rhypot", "(in0[i], in1[i])"),
        (B::RemIeee, "remainder", "(in0[i], in1[i])"),
        (B::Fdim, "fdim", "(in0[i], in1[i])"),
        (B::Ldexp, "ldexp", "(in0[i], (int)("),
        (B::Jn, "jn", "((int)("),
        (B::Yn, "yn", "((int)("),
    ];
    assert_eq!(unary.len() + binary.len(), 22);
    // The Unpopped checker refuses an op its oracle does not compute yet before this emitter
    // sees it, so those arms are not reachable until Unpopped computes them. Each op is either
    // spelled as expected or refused with a typed error; the refusal reasons are printed.
    let mut spelled = Vec::new();
    let mut gated = Vec::new();
    for (op, name) in unary {
        match elementwise(1, input(0).unary(op)) {
            Ok(src) => {
                assert!(src.contains(&format!("{name}f(in0[i])")), "{op:?}: {src}");
                spelled.push(format!("{op:?}"));
            }
            Err(e) => gated.push(format!("{op:?}: {e}")),
        }
    }
    for (op, name, args) in binary {
        let rhs = if matches!(op, B::Ldexp | B::Jn | B::Yn) {
            konst(2.0)
        } else {
            input(1)
        };
        let body = if matches!(op, B::Jn | B::Yn) {
            konst(2.0).binary(op, input(0))
        } else {
            input(0).binary(op, rhs)
        };
        match elementwise(
            if matches!(op, B::Ldexp | B::Jn | B::Yn) {
                1
            } else {
                2
            },
            body,
        ) {
            Ok(src) => {
                assert!(src.contains(&format!("{name}f{args}")), "{op:?}: {src}");
                spelled.push(format!("{op:?}"));
            }
            Err(e) => gated.push(format!("{op:?}: {e}")),
        }
    }
    assert_eq!(spelled.len() + gated.len(), 22);
    eprintln!("spelled={spelled:?}\ngated={gated:#?}");
    for must in [
        "Normcdf",
        "Sinpi",
        "Cospi",
        "RoundAway",
        "Hypot",
        "Rhypot",
        "RemIeee",
        "Fdim",
    ] {
        assert!(
            spelled.iter().any(|o| o == must),
            "{must} not spelled; spelled={spelled:?} gated={gated:?}"
        );
    }
    // Positive control: Sqrt lowers through the same helper, so a failure above is about the op.
    let plain = elementwise(1, input(0).unary(U::Sqrt)).expect("control");
    assert!(plain.contains("sqrtf(in0[i])") && !plain.contains("erfinvf"));
}
