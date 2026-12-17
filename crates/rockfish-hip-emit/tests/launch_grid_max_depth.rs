//! `LaunchGrid` (device-side grid launch) and `KernelFn::max_depth` (bounded recursion) are
//! refused **by name** by the HIP emitter. Each has a negative control: the same kernel without
//! the construct lowers, so the refusal is caused by the construct and nothing else.
//! **Does not show:** that no AMD mechanism could ever spell them; none is decided.

use rockfish_hip_emit::Hip;
use unpopped::backend::{Backend, LowerError};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, KernelFn, LaunchStream, Stmt};
use unpopped_vocab::ElementKind;

fn kernel(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "launch_control",
        ElementKind::F32,
        Vec::new(),
        Vec::new(),
        Block(body),
    )
}

fn refusal(k: &KernelFn) -> String {
    match Hip.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected UnsupportedKernel, got {other:?}"),
    }
}

fn launch() -> Stmt {
    Stmt::LaunchGrid {
        callee: 0,
        grid: [
            ScalarExpr::ConstInt(1, ElementKind::I32),
            ScalarExpr::ConstInt(1, ElementKind::I32),
            ScalarExpr::ConstInt(1, ElementKind::I32),
        ],
        block: [1, 1, 1],
        stream: LaunchStream::Null,
        args: Vec::new(),
    }
}

#[test]
fn launch_grid_is_declined_by_name_at_any_depth() {
    Hip.lower_kernel(&kernel(Vec::new()))
        .expect("negative control: the empty kernel lowers");
    let top = refusal(&kernel(vec![launch()]));
    assert!(
        top.contains("`LaunchGrid`") && top.contains("declined by name"),
        "{top}"
    );
    let nested = refusal(&kernel(vec![Stmt::If {
        cond: ScalarExpr::Const(1.0),
        then: Block(vec![launch()]),
        els: Block(Vec::new()),
    }]));
    assert!(nested.contains("`LaunchGrid`"), "{nested}");
}

#[test]
fn max_depth_is_declined_by_name() {
    Hip.lower_kernel(&kernel(Vec::new()))
        .expect("negative control: no max_depth lowers");
    let d = refusal(&kernel(Vec::new()).with_max_depth(4));
    assert!(
        d.contains("`max_depth` 4") && d.contains("declined by name"),
        "{d}"
    );
}
