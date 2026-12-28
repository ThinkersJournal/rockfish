// SPDX-License-Identifier: MIT OR Apache-2.0
//! What the kernel layer's integer operators still refuse, by name; that the target-stated entry
//! point writes the guarded helpers too; and what an `f16` value (spelled only for a tile) may do.
//! Text only: nothing is compiled here.

use rockfish_hip_emit::Hip;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped_vocab::{ElementKind, TargetId};

use ElementKind::{F16, F32, I16, I32, U32};

fn local(l: u32) -> ScalarExpr {
    ScalarExpr::Local(l)
}
fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}
fn div(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Div(Box::new(a), Box::new(b))
}

/// `local2 = <e>` over two scalar parameters of type `ek` (locals 0 and 1).
fn scalar_kernel(ek: ElementKind, e: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "probe",
        F32,
        vec![Param::scalar("a", ek, 0), Param::scalar("b", ek, 1)],
        vec![
            LocalDecl::scalar(ek),
            LocalDecl::scalar(ek),
            LocalDecl::scalar(ek),
        ],
        Block(vec![Stmt::Let { local: 2, init: e }]),
    )
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]))
}

fn detail(k: &KernelFn) -> String {
    check_kernel(k).expect("checker-valid, so a refusal is the emitter's");
    match Hip.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn narrow_integers_stay_declined() {
    for e in [
        div(local(0), local(1)),
        bin(BinaryOp::Shl, local(0), local(1)),
        bin(BinaryOp::BitAnd, local(0), local(1)),
    ] {
        let d = detail(&scalar_kernel(I16, e));
        assert!(d.contains("dtype I16"), "{d}");
    }
    // Control: the same shape at I32 lowers.
    let k = scalar_kernel(I32, div(local(0), local(1)));
    let src = Hip.lower_kernel(&k).expect("lowers").source;
    assert!(src.contains("rockfish_div_i32(l0, l1)"), "{src}");
}

#[test]
fn the_target_stated_entry_point_writes_the_helpers() {
    let k = scalar_kernel(U32, bin(BinaryOp::Shr, local(0), local(1)));
    let t = TargetId::parse("rocm:gfx90a").unwrap();
    let src = Hip.lower_kernel_for(&k, &t).expect("lowers").source;
    assert!(
        src.contains("__forceinline__ unsigned int rockfish_shr_u32("),
        "{src}"
    );
}

/// An f16 WMMA tile kernel whose accumulator input `b` tile is replaced by a fill of `value`,
/// with two `f16` scalar parameters in locals 0 and 1.
fn f16_fill(value: ScalarExpr) -> KernelFn {
    let at = |b| Place::Logical {
        buffer: b,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    };
    let sixteen = || ScalarExpr::ConstInt(16, U32);
    let zero = || ScalarExpr::ConstInt(0, U32);
    KernelFn::new(
        "f16_fill",
        F32,
        vec![
            Param::buffer("a", F16, BufferRole::Read, Some(1)),
            Param::buffer("d", F32, BufferRole::ReadWrite, Some(1)),
            Param::scalar("x", F16, 0),
            Param::scalar("y", F16, 1),
        ],
        vec![LocalDecl::scalar(F16), LocalDecl::scalar(F16)],
        Block(vec![
            Stmt::TileLoad {
                d: 0,
                src: at(0),
                elements_per_row: sixteen(),
                origin: [zero(), zero()],
                transpose: false,
            },
            Stmt::TileFill { d: 1, value },
            Stmt::TileFill {
                d: 2,
                value: ScalarExpr::Const(0.0),
            },
            Stmt::TileMma {
                d: 2,
                a: 0,
                b: 1,
                c: 2,
            },
            Stmt::TileStore {
                a: 2,
                dst: at(1),
                elements_per_row: sixteen(),
                origin: [zero(), zero()],
                transpose: false,
            },
        ]),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(vec![
        AllocDecl::tile("a", F16, 16, 16),
        AllocDecl::tile("b", F16, 16, 16),
        AllocDecl::tile("d", F32, 16, 16),
    ])
}

fn lower_tile(value: ScalarExpr) -> Result<String, String> {
    let k = f16_fill(value);
    check_kernel(&k).expect("checker-valid, so a refusal is the emitter's");
    let t = TargetId::parse("rocm:gfx1100").unwrap();
    match Hip.lower_kernel_for(&k, &t) {
        Ok(g) => Ok(g.source),
        Err(LowerError::UnsupportedKernel { detail }) => Err(detail),
        Err(e) => panic!("{e:?}"),
    }
}

#[test]
fn an_f16_division_in_a_tile_fill_is_declined() {
    // Control: the value itself is spelled, so the refusal below is about the operator.
    lower_tile(local(0)).expect("an f16 scalar fill lowers");
    let d = lower_tile(div(local(0), local(1))).expect_err("f16 Div");
    assert!(d.contains("`Div` at F16"), "{d}");
}

#[test]
fn an_f16_max_in_a_tile_fill_propagates_nan() {
    let src = lower_tile(bin(BinaryOp::Max, local(0), local(1))).expect("lowers");
    assert!(src.contains("l0 != l0 ? l0"), "{src}");
}

#[test]
fn an_f16_neg_in_a_tile_fill_keeps_the_sign_of_zero() {
    let neg = ScalarExpr::Unary(UnaryOp::Neg, Box::new(local(0)));
    let src = lower_tile(neg).expect("lowers");
    assert!(src.contains("rf_v = (-l0);"), "{src}");
}

#[test]
fn a_cast_to_f16_is_declined() {
    let cast = ScalarExpr::Cast(
        Box::new(ScalarExpr::Const(-1.0)),
        CastSpec {
            to: F16,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    );
    let d = lower_tile(cast).expect_err("f32 to f16");
    assert!(d.contains("`Cast`"), "{d}");
}
