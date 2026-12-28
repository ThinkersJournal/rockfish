// SPDX-License-Identifier: MIT OR Apache-2.0
//! Value-level host run of the kernel layer's integer `Div`, `Shl`, `Shr`, `BitAnd`, `BitOr` and
//! `BitXor` against Unpopped's kernel oracle, on boundary vectors (zero divisor, signed
//! `MIN / -1`, shift counts at and past the width, negative counts).
//!
//! Each kernel is emitted by `Hip::lower_kernel`, compiled with host `clang++` against the shim
//! (the grid variables are plain globals, so `main` plays each thread by setting `threadIdx.x`)
//! and run; every output is compared with the oracle's. Seeded mutants of the emitted text must
//! be caught.
//!
//! **Shows:** the emitted integer operators give the oracle's results under a host C++ compiler,
//! both where the operand type is the kernel's compute type and in a float kernel.
//! **Does not show:** hipcc or a device. The shift-count mask is not observable on a host whose
//! shift instruction masks the count itself. The `MIN / -1` guard is observable only on x86, whose
//! divide traps there (AArch64 returns `MIN`, the ruled value, with no guard), so its mutant runs on
//! x86 only. Skips without `clang++`; `REQUIRE_CLANG=1` fails.

use std::path::{Path, PathBuf};
use std::process::Command;

use rockfish_hip_emit::Hip;
use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

mod common;

const OPS: [&str; 6] = ["div", "shl", "shr", "and", "or", "xor"];
const TYPES: [ElementKind; 4] = [
    ElementKind::I32,
    ElementKind::I64,
    ElementKind::U32,
    ElementKind::U64,
];

fn clang() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ROCKFISH_CLANG") {
        return (!p.is_empty()).then(|| PathBuf::from(p));
    }
    [
        PathBuf::from("clang++"),
        PathBuf::from("C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/Llvm/x64/bin/clang++.exe"),
    ]
    .into_iter()
    .find(|c| Command::new(c).arg("--version").output().is_ok_and(|o| o.status.success()))
}

fn width(ek: ElementKind) -> usize {
    match ek {
        ElementKind::I32 | ElementKind::U32 => 4,
        _ => 8,
    }
}

fn c_type(ek: ElementKind) -> &'static str {
    match ek {
        ElementKind::I32 => "int",
        ElementKind::I64 => "long long",
        ElementKind::U32 => "unsigned int",
        _ => "unsigned long long",
    }
}

/// Every ordered pair of the boundary bit patterns at `ek`, as `(a, b)` columns.
fn vectors(ek: ElementKind) -> (Vec<u64>, Vec<u64>) {
    let w = width(ek) * 8;
    let all = u64::MAX >> (64 - w);
    let top = 1u64 << (w - 1);
    let values = [
        0,
        1,
        2,
        7,
        31,
        32,
        33,
        63,
        64,
        65,
        all,     // -1 signed, MAX unsigned
        all - 1, // -2
        top,     // MIN signed
        top - 1, // MAX signed
        0x5a5a_5a5a_5a5a_5a5a & all,
    ];
    let mut a = Vec::new();
    let mut b = Vec::new();
    for x in values {
        for y in values {
            a.push(x);
            b.push(y);
        }
    }
    (a, b)
}

/// `out_<op>[i] = a[i] <op> b[i]` at `ek`, in a kernel whose compute type is `compute`.
fn kernel(ek: ElementKind, compute: ElementKind, n: u32) -> KernelFn {
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Local(0)],
    };
    let a = || Box::new(ScalarExpr::Local(1));
    let b = || Box::new(ScalarExpr::Local(2));
    let exprs = [
        ScalarExpr::Div(a(), b()),
        ScalarExpr::Binary(BinaryOp::Shl, a(), b()),
        ScalarExpr::Binary(BinaryOp::Shr, a(), b()),
        ScalarExpr::Binary(BinaryOp::BitAnd, a(), b()),
        ScalarExpr::Binary(BinaryOp::BitOr, a(), b()),
        ScalarExpr::Binary(BinaryOp::BitXor, a(), b()),
    ];
    let mut params = vec![
        Param::buffer("a", ek, BufferRole::Read, Some(1)),
        Param::buffer("b", ek, BufferRole::Read, Some(1)),
    ];
    let mut body = vec![
        Stmt::Let {
            local: 0,
            init: ScalarExpr::Exec(ExecId::ThreadIdx(0)),
        },
        Stmt::Load {
            local: 1,
            place: at(0),
        },
        Stmt::Load {
            local: 2,
            place: at(1),
        },
    ];
    for (i, (name, e)) in OPS.iter().zip(exprs).enumerate() {
        params.push(Param::buffer(*name, ek, BufferRole::Write, Some(1)));
        body.push(Stmt::Store {
            place: at(2 + i as u32),
            value: e,
        });
    }
    KernelFn::new(
        "intops",
        compute,
        params,
        vec![
            LocalDecl::scalar(ElementKind::U32),
            LocalDecl::scalar(ek),
            LocalDecl::scalar(ek),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([n, 1, 1], [1, 1, 1]))
}

fn arg(ek: ElementKind, values: &[u64]) -> KernelArg {
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes()[..width(ek)].to_vec())
        .collect();
    KernelArg::Buffer(TypedBuffer::new(
        ek,
        vec![values.len() as i64],
        vec![1],
        bytes,
    ))
}

/// The oracle's six output columns, as bit patterns.
fn oracle(k: &KernelFn, ek: ElementKind, a: &[u64], b: &[u64]) -> Vec<Vec<u64>> {
    let mut args = vec![arg(ek, a), arg(ek, b)];
    args.extend(OPS.iter().map(|_| arg(ek, &vec![0; a.len()])));
    run_launch(k, &mut args).expect("the oracle runs");
    args[2..]
        .iter()
        .map(|x| {
            let KernelArg::Buffer(buf) = x else {
                panic!("a buffer");
            };
            buf.bytes
                .chunks(width(ek))
                .map(|c| {
                    let mut w = [0u8; 8];
                    w[..c.len()].copy_from_slice(c);
                    u64::from_le_bytes(w)
                })
                .collect()
        })
        .collect()
}

/// Compile and run the emitted text; the six output columns, or why it failed.
fn host(
    cc: &Path,
    tag: &str,
    src: &str,
    ek: ElementKind,
    a: &[u64],
    b: &[u64],
) -> Result<Vec<Vec<u64>>, String> {
    let n = a.len();
    let t = c_type(ek);
    let u = if width(ek) == 4 {
        "unsigned int"
    } else {
        "unsigned long long"
    };
    let lits = |v: &[u64]| {
        v.iter()
            .map(|x| format!("({t}){x}ull"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let outs: String = OPS
        .iter()
        .map(|o| format!("  static {t} out_{o}[{n}];\n"))
        .collect();
    let call = OPS
        .iter()
        .map(|o| format!("out_{o}, 1"))
        .collect::<Vec<_>>()
        .join(", ");
    let prints: String = OPS
        .iter()
        .map(|o| {
            format!(
                "  for (unsigned i = 0; i < {n}; ++i) std::printf(\"%llu\\n\", (unsigned long long)({u})out_{o}[i]);\n"
            )
        })
        .collect();
    let main = format!(
        "{src}\n#include <cstdio>\nint main() {{\n  static {t} a[{n}] = {{{la}}};\n  static {t} b[{n}] = {{{lb}}};\n{outs}  for (unsigned i = 0; i < {n}; ++i) {{ threadIdx.x = i; rockfish_hip_k_intops(a, 1, b, 1, {call}); }}\n{prints}}}\n",
        la = lits(a),
        lb = lits(b),
    );
    let dir = std::env::temp_dir().join("rockfish-intops-run");
    std::fs::create_dir_all(&dir).unwrap();
    let cpp = dir.join(format!("{tag}.cpp"));
    let exe = dir.join(format!("{tag}.exe"));
    std::fs::write(&cpp, main).unwrap();
    let shim = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/shim");
    let out = Command::new(cc)
        .args([
            "-std=c++17",
            "-x",
            "c++",
            "-O0",
            "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
        ])
        .arg(format!("-I{}", shim.display()))
        .arg(&cpp)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("clang runs");
    if !out.status.success() {
        return Err(format!(
            "compile failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let run = Command::new(&exe).output().expect("exe runs");
    if !run.status.success() {
        return Err(format!("run crashed: {:?}", run.status));
    }
    let all: Vec<u64> = String::from_utf8_lossy(&run.stdout)
        .lines()
        .map(|l| l.trim().parse().expect("a number"))
        .collect();
    assert_eq!(all.len(), OPS.len() * n, "{tag}");
    Ok(all.chunks(n).map(<[u64]>::to_vec).collect())
}

/// The first differing element, named.
fn diff(got: &[Vec<u64>], want: &[Vec<u64>], a: &[u64], b: &[u64]) -> Option<String> {
    for (op, (g, w)) in OPS.iter().zip(got.iter().zip(want)) {
        if let Some(i) = (0..a.len()).find(|&i| g[i] != w[i]) {
            return Some(format!(
                "{op}({:#x}, {:#x}): got {:#x}, oracle {:#x}",
                a[i], b[i], g[i], w[i]
            ));
        }
    }
    None
}

#[test]
fn integer_operators_match_the_oracle_on_boundary_vectors() {
    let Some(cc) = clang() else {
        common::skip_or_fail("no clang++ found");
        return;
    };
    for ek in TYPES {
        // Both the operand type as compute type and a float kernel that computes on integers.
        for compute in [ek, ElementKind::F32] {
            let (a, b) = vectors(ek);
            let k = kernel(ek, compute, a.len() as u32);
            let src = Hip.lower_kernel(&k).expect("lowers").source;
            let tag = format!("{ek:?}_{compute:?}");
            let got =
                host(&cc, &tag, &src, ek, &a, &b).unwrap_or_else(|e| panic!("{tag}: {e}\n{src}"));
            let want = oracle(&k, ek, &a, &b);
            assert_eq!(diff(&got, &want, &a, &b), None, "{tag}\n{src}");
        }
    }
}

/// Negative control: each mutant of the emitted text must be caught (a wrong value or a crash).
#[test]
fn mutated_guards_are_caught() {
    let Some(cc) = clang() else {
        common::skip_or_fail("no clang++ found");
        return;
    };
    let ek = ElementKind::I32;
    let (a, b) = vectors(ek);
    let k = kernel(ek, ek, a.len() as u32);
    let src = Hip.lower_kernel(&k).expect("lowers").source;
    let want = oracle(&k, ek, &a, &b);
    let mutants = [
        ("no_zero_guard", "b == 0 ? a : (", "0 ? a : ("),
        ("no_min_guard", " && b == -1) ? a", " && b == 0) ? a"),
        (
            "logical_shr",
            "return a >> (",
            "return (int)((unsigned int)a >> (",
        ),
        ("or_for_and", "((l1) & (l2))", "((l1) | (l2))"),
    ];
    for (name, anchor, replacement) in mutants {
        if name == "no_min_guard" && !cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
            continue;
        }
        assert_eq!(src.matches(anchor).count(), 1, "{name}: anchor\n{src}");
        let mut m = src.replace(anchor, replacement);
        if name == "logical_shr" {
            // Close the added parenthesis at the end of that return statement.
            let start = m.find(replacement).expect("replaced");
            let end = start + m[start..].find(';').expect("a statement end");
            m.insert(end, ')');
        }
        match host(&cc, name, &m, ek, &a, &b) {
            Ok(got) => assert!(
                diff(&got, &want, &a, &b).is_some(),
                "{name}: not caught\n{m}"
            ),
            Err(e) => assert!(e.starts_with("run crashed"), "{name}: {e}"),
        }
    }
}
