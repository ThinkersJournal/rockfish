# Changelog

## Unreleased

- **docs:** ROADMAP R6-A1 marked done: `tools/check-package-files.py` reports 17 of 17 packages OK.
- **New crate `rockfish-hipblaslt`** (additive): safe layer over hipBLASLt, modelled on `rockfish-rocblas`: a `Handle` on a device or stream, `gemm` and `gemm_strided_batched` for `f32`, `f64` and (feature `half`) `f16`/`bf16`, column-major, with shape, buffer-length and device checks before the library is called. The handle owns the workspace and waits for its stream before replacing or freeing it. UNVERIFIED: no handle has been created and no GEMM has run on any machine.
- **New crate `rockfish-rocfft`** (additive): safe layer over rocFFT: a `Plan` on a device or stream for complex and real transforms of one to three dimensions, batched, `f32` and `f64`, default contiguous layout, with an optional scale factor; spec, buffer-length and device checks run before the library is called. The plan owns its work buffer and waits for its stream before freeing it. In-place real transforms are not offered. UNVERIFIED: no plan has been created or executed on any machine.
- **New crate `rockfish-rocrand`** (additive): safe layer over the rocRAND host API: a `Generator` on a device or stream that fills device buffers with raw bits (`u8` to `u64`), uniform, normal and log-normal values (`f32`, `f64`) or Poisson counts, with seed and offset. Pseudorandom generators only. UNVERIFIED: no generator has been created and no number generated on any machine.

## 0.11.1 - 2026-12-28 (allocated by pm-assist; additive, not breaking)

- `rockfish-hip-emit`, additive: `Hip::lower_kernel` and `lower_kernel_for` now lower integer `Div`, `Shl`, `Shr`, `BitAnd`, `BitOr` and `BitXor` at `I32`/`I64`/`U32`/`U64` (they were declined), with `Div` and the shifts following Unpopped's total rule through the guarded helpers the plan path already uses. Other integer widths stay declined, as does an `F16` `Div` in a tile fill. In a tile fill, `F16` `Max`/`Min` now propagate NaN and `F16` `Neg` keeps the sign of zero (they took the integer spelling). Host-run against the kernel oracle on boundary vectors with `clang++` (the shift-count mask is not observable on x86); not compiled by hipcc, not run on a device (UNMEASURED).

## 0.11.0 - 2026-12-25 (allocated by pm-assist; BREAKING: pre-1.0 minor bump)

- **Breaking (Unpopped 0.166.9).** Repin `unpopped`, `unpopped-vocab`, `unpopped-convert` 0.143.12 -> 0.166.9; `rockfish-hip-emit` and `rockfish-hip-parse` take that number. `Frontend::new` no longer names math calls (0.166): `rockfish-hip-parse` now supplies its own HIP unary/binary tables through `Frontend::with_intrinsics` (same spellings as before; `__expf`-style fast-math stays unlifted). `Stmt::Tcgen05Mma` gained `a_tmem` and `collector_a` (test updated); the published fixture set is 128 (was 121), all landing in existing refusal arms. `cargo build --workspace --all-targets` clean; `cargo test --workspace` passes. `thiserror` 2.0.21 -> 2.0.24, `syn` req 3 -> 3.0.10 (gen-bindings). `rust-version` stays 1.90. UNMEASURED on a device.

## 0.10.2 - 2026-12-21 (allocated by pm-assist; docs only, not breaking)

- Docs: ROADMAP row R7-D25 for the sched_barrier lowering.

## 0.10.1 - 2026-12-20 (allocated by pm-assist; additive, not breaking)

- `rockfish-hip-emit` spells the 22 libm members of `UnaryOp`/`BinaryOp` it previously declined (Erfinv, Erfcinv, Erfcx, Normcdf, Normcdfinv, Tgamma, Sinpi, Cospi, J0, J1, Y0, Y1, CylBesselI0/I1, RoundAway, Hypot, Rhypot, RemIeee, Fdim, Ldexp, Jn, Yn) as C calls; `Ldexp`/`Jn`/`Yn` cast their integer-valued operand to `int`. UNVERIFIED: text only, names taken from the C/CUDA names the IR cites; not compiled by hipcc, not run on a device.

## 0.10.0 - 2026-12-17 (allocated by pm-assist; **Breaking**: Unpopped repin to 0.58)

- **Breaking (Unpopped 0.143.12).** Repin `unpopped`, `unpopped-vocab`, `unpopped-convert` 0.66.0 -> 0.143.12; `rockfish-hip-emit` and `rockfish-hip-parse` take that number. `ConstInt` is `i128` upstream (an `i64`-typed `ConstInt` spelling was widened and range-checked); `TileLoad`/`TileStore` gain `transpose` (declined by name when true). New by-name declines with negative-control tests: `Stmt::LaunchGrid` and `KernelFn::max_depth`; `Tcgen05Alloc`, `Tcgen05Dealloc`, `Tcgen05RelinquishPermit` and `Tcgen05Ld` now say they are declined by board 615 (NVIDIA-only, no AMD analogue read). `tree-sitter` 0.27.1 -> 0.27.3; `rust-version` 1.88 -> 1.90 (the new dependency floor).
- Refusal text, source comments and tests now cite boards for each by-name decline; an obsolete notes file was removed.
- Docs: stale ROADMAP rows (R5-H, R6, R7-CI, R7-SUP-001, R-PUBLISH-NOTICES, R8) brought to the state at origin/main; hardware rows now say blocked on board 467 and the rig OS.

## 0.9.1 - 2026-12-17 (allocated by pm-assist)

- CI: the `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (no Docker Hub pull).

## 0.9.0 - 2026-11-28 (PM-allocated; the Unpopped 0.66.0 take; **Breaking** for `rockfish-hip-emit` and `rockfish-hip-parse`; written by pm-assist from the diff and the lane's READY)

- **Breaking (Unpopped 0.66.0).** Repin `unpopped`, `unpopped-vocab`, `unpopped-convert` 0.64.0 -> 0.66.0 (0.65.0: `cfamily::unary_f32`/`unary_f64`, 0.66.0: `cfamily::binary_f32`/`binary_f64` return `Result<String, SpellError>` (rockfish has 0 uses); 0.66.0 adds `Stmt::ScheduleHint`, a new variant of the exhaustive `Stmt`, and 22 CUDA libm members of `UnaryOp`/`BinaryOp`). `rockfish-hip-emit` and `rockfish-hip-parse` move to 0.66.0 (their number tracks the `unpopped` they take). `rockfish-hip-emit` IGNORES `ScheduleHint` (emits nothing; nothing lowers it) and DECLINES the 22 libm members by name (a test: `tests/schedule_hint_and_libm.rs`). The PR also carries docs: `docs/LAUNCH-AUDIT.md`, `docs/ASSUME-HINT-PROPOSAL.md`, a `docs/SAFE-API-AUDIT.md` update and a ROADMAP edit (the lane's; not re-read by me).

## 0.8.0 - 2026-11-28 (PM-allocated; the Unpopped 0.64.0 take; **Breaking** for `rockfish-hip-emit` and `rockfish-hip-parse`; written by the lane, number by pm-assist)

- **Breaking (Unpopped 0.64.0).** Repin `unpopped`, `unpopped-vocab`, `unpopped-convert` 0.63.3 -> 0.64.0 (adds `Stmt::Assume`; an exhaustive `match` over `Stmt` needs an arm). `rockfish-hip-emit` and `rockfish-hip-parse` move to 0.64.0 (their number tracks the `unpopped` they take). `rockfish-hip-emit` IGNORES `Assume` (emits nothing), as the 0.64.0 CHANGELOG permits; a `__builtin_assume` lowering is a later row, UNVERIFIED until the public clang builtin docs are read. Tests: `tests/assume_ignored.rs` (an `Assume` never changes the emitted text of the rest of the kernel; a mutant that emits a comment for it is caught as a text difference), fixture counts 50 -> 51 and S1-lowered 13 -> 14. Also: `reason` on a clippy allow in `tests/tile_lowering.rs`.
- **feat:** `Hip::lower_kernel_for` lowers `TileLoad`, `TileFill`, `TileMma` and `TileStore` over `Tile` allocations to three AMD matrix atoms as clang builtin calls over per-lane fragments: `__builtin_amdgcn_mfma_f32_16x16x4f32` (gfx908, gfx90a, gfx942), `__builtin_amdgcn_mfma_f64_16x16x4f64` (gfx90a, gfx942), `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` (gfx1100-1103, gfx1150-1153), with the lane maps of `docs/DESIGN-R7-MFMA.md` section 2a (the PM's calculator run). Declined by name: every other shape, type pair or target, a tile that is no `TileMma` operand, a tile in two roles, a `TileStore` of an operand tile, a launch that does not state the wavefront as its subgroup size, and `lower_kernel` with no target (as before). No transpose and no convert-then-accumulate fusion. `_Float16` is spelled only for tile kernels. Tests: `tests/tile_lowering.rs` (snapshots in `tests/fixtures/`, maps read back from the emitted text against the PM-run coordinates, a lane-swap mutant, the declines) and `tests/tile_syntax.rs` (clang-for-AMDGPU `-S`, skipped where clang lacks the target; clang 18 on WSL Ubuntu 24.04: all six atom/target pairs compile and select the instruction, gfx906 and gfx1030 are refused). **UNMEASURED on silicon**: no lowered kernel has run on any device (no MFMA/WMMA hardware here); the first device number is a ROADMAP row (R7-D15-H), not implied by this change. Board 519 B: CireSnave 2026-11-26.
- **docs:** `docs/SAFE-API-AUDIT.md` gains the `rockfish-hiprtc` row (read: no caller length reaches FFI; UNMEASURED, no `hiprtc.dll`).

## 0.7.2 - 2026-11-28 (PM-allocated; additive: no public item changed; written by pm-assist from the diff and the lane's READY)

- **`rockfish-hip-emit`:** tile / MFMA / WMMA lowering of `TileMma` (`tile.rs`; MFMA f32/f64, WMMA f16 fixtures and a shim): **UNMEASURED on silicon** (compile-level and syntax tests only, no AMD GPU run). Design: `docs/DESIGN-R7-MFMA.md`; calculator MIT notice (pin 94b1f16b) in `THIRD-PARTY-NOTICES.md`; ROADMAP row R7-D15-H. The new `TilePlan` is `pub(crate)`. `rockfish-hip-emit` keeps its Unpopped-tracking version (0.63.3).

## 0.7.1 - 2026-11-27 (PM-allocated; docs only: no behaviour change; written by pm-assist from the diff)

- **docs:** `docs/SAFE-API-AUDIT.md`: a read audit (not a harness run) of the safe slice/buffer/size functions of `rockfish-hip` and `rockfish-rocblas` at main 206a9e1: each names the check before the FFI call and its test; result: no safe function reaches an FFI call with an unchecked length; nothing changed. NOT measured (stated in the file): `gemm` and `gemm_strided_batched` have never run on a device; whether the per-buffer `need()` checks are exercised end to end; `rockfish-hiprtc` (no `hiprtc.dll` on the box), rocFFT, rocRAND, rocSOLVER, rocSPARSE and MIOpen (`-sys` crates only).

## 0.7.0 - 2026-11-27 (PM-allocated; **Breaking** for the public `Error::Api.code` of `rockfish-hip`, `rockfish-hiprtc` and `rockfish-rocblas`; written by pm-assist from the diff and the lane's READY)

- **Breaking:** `Error::Api { code }` changes type from `i32` to the generated enum alias (`hipError_t`, `hiprtcResult`, `rocblas_status_`): the pm-kernels enum-signedness ruling (bindings generated on Linux, typedef names, an exact CI regeneration diff); a consumer that matched or built `code` as `i32` must convert. The crates stay `publish = false`.
- **CI:** a bindgen regeneration job (the generated headers carry the layout target; the CI diff must be empty) and the ROADMAP R6-A2 row; the `*-sys` crates' generated bindings are regenerated accordingly (25 files, 262 insertions, 156 deletions).

## 0.6.6 - 2026-11-27 (PM-allocated; package files only: no behaviour change; written by pm-assist from the diff)

- **package files:** `LICENSE-APACHE` copies in the 9 remaining crate directories, byte-identical to the root `LICENSE-APACHE` (git blob d6456956 in all 9: checked by pm-assist); with 0.6.5 every crate directory carries one, so the first-publish package-files check passes for all 17 crates (they stay `publish = false`).

## 0.6.5 - 2026-11-27 (PM-allocated; package files only: no behaviour change; written by pm-assist from the diff)

- **package files:** `LICENSE-APACHE` copies in 8 crate directories, byte-identical to the root `LICENSE-APACHE` (git blob d6456956 in all 8: checked by pm-assist), so the first-publish package-files check can see them (the crates stay `publish = false`).

## 0.6.4 - 2026-11-27 (PM-allocated; docs only: no behaviour change; written by pm-assist from the diff)

- **docs:** `docs/R7-MFMA-LAYOUT-PROVENANCE.md` (R7-D15 layout provenance table): the lane ran the layout facts against the calculator and updated the "Verified by run" column (45 lines added, 26 removed); the source stays `ROCm/amd_matrix_instruction_calculator` at commit 94b1f16b (MIT, Copyright (c) 2022-2024 Advanced Micro Devices, Inc.); no ISA PDF was opened and nothing in it is ISA-derived (board 525 C).

## 0.6.3 - 2026-11-27 (PM-allocated; tests only: no behaviour change; written by pm-assist from the diff)

- **tests:** `crates/rockfish-hip-emit/tests/wide_int_refusal.rs` (+124 lines): a kernel carrying `I128`/`U128`/`I256`/`U256` (as a buffer element, a local or the compute type) must be refused BY NAME by `Hip::lower_kernel` as a typed `UnsupportedKernel`, never source and never a panic; control: the same shape over `I32` lowers. Wide-integer lowering stays held (the carry-flag emit hold).

## 0.6.2 - 2026-11-27 (PM-allocated; tests only: no behaviour change; written by pm-assist from the diff)

- **tests:** `crates/rockfish-hip-emit/tests/mfma_layout_reference.rs` (+304 lines): an MFMA layout reference test for the R7 design (no source change).

## 0.6.1 - 2026-11-27 (PM-allocated; package files and a CI check: no behaviour change; written by pm-assist from the diff)

- **Package files:** per-crate `LICENSE-MIT` and `LICENSE-APACHE` copies and a README for the crates that lacked them (30 new files, 4 modified), so the first-publish package-files check (`tools/check-package-files.py`) can pass for all 17 crates (they stay `publish = false`).
- **CI:** a `tools/check-synced-copies.sh` step that fails when a per-crate licence copy differs from the root file. **ROADMAP:** R-PUBLISH-NOTICES row.

## 0.6.0 - 2026-11-27 (PM-allocated; **Breaking** for rockfish-hip-emit and rockfish-hip-parse: Unpopped 0.63.3 take; written by pm-assist from the diff)

- **Breaking (Unpopped 0.63.3).** Repin `unpopped`, `unpopped-vocab`, `unpopped-convert` 0.62.0 -> 0.63.3 (0.63.0 adds a `spelling` field to the exhaustive `Numerics` struct; 0.63.1 to 0.63.3 are additive). `rockfish-hip-emit` and `rockfish-hip-parse` move 0.56.12 -> 0.63.3 (their number tracks the `unpopped` they take: cluster ruling 2026-11-28, pm-kernels; every other crate follows the workspace 0.6.0). No source change: rockfish builds no `Numerics { .. }` literal (the lane's grep; positive control: `KernelFn::new` is found). The public emitter and parser expose unpopped types, so a consumer must take unpopped 0.63.3 too.

## 0.5.1 - 2026-11-27 (PM-allocated; docs, one diagnostic string and a package-files tool: no behaviour change; written by pm-assist from the diff: the lane reads it)

- **docs:** `docs/DESIGN-R7-MFMA.md` and `docs/R7-MFMA-LAYOUT-PROVENANCE.md` (R7 MFMA layout design; the provenance table lists atom, fact, the calculator source line at 94b1f16 and verified-by-run NO: the calculator was not silent, no ISA PDF was opened and no ISA-derived file exists). ROADMAP updated. The work stops before any MFMA or WMMA statement.
- **`rockfish-hip-emit`:** the refusal text for the NVIDIA async-proxy fence now says it is decided 2026-11-27 (R7-D14): not lowered. A diagnostic string only; the refusal itself is unchanged.
- **tools:** NEW `tools/check-package-files.py` (the first-publish package-files check), copied from the AOCL lane's tool (same owner, same licence); only the default crate glob changed to `rockfish*`.
- **ROADMAP:** R6 audit rows (all 17 crates are `publish = false`; the package-files check reports BAD for all until #62; the layout asserts cover every non-opaque type, 34 + 29 opaque, generation target UNKNOWN) and R7-SUP-016 / GOV-010 flipped DONE (#55).

## 0.5.0 - 2026-11-27 (PM-allocated; **Breaking** for rockfish-hip-emit and rockfish-hip-parse: Unpopped 0.62.0 take)

- **Breaking (Unpopped 0.62.0).** Repin `unpopped`, `unpopped-vocab`, `unpopped-convert` 0.61.0 -> 0.62.0. `Stmt` gains `TileLoad`, `TileMma`, `TileFill`, `TileStore` and `MemorySpace` gains `Tile`; nothing stopped compiling (both lowerers end in a wildcard/`let-else` that names the refusal). They are declined by name, not lowered, and no MFMA/WMMA mapping is made (waits for a design). The `Tile` allocation is refused as ``allocation `t` in Tile``. `tests/fixture_refusal.rs`: 46 -> 50 fixtures (13 lowered, 13 declined as NVIDIA-only, 8 "no lowering", 13 unspelled incl. the four Tile fixtures, 3 module entries; 13+13+8+13+3 = 50). Board 519 B: CireSnave 2026-11-26. Single Windows machine, `cargo test --workspace`.

## 0.4.0 - 2026-11-27 (PM-allocated; **Breaking** for rockfish-hip-emit and rockfish-hip-parse: Unpopped 0.61.0 take)

- **Breaking (Unpopped 0.61.0).** Repin `unpopped`, `unpopped-vocab`, `unpopped-convert` 0.60.23 -> 0.61.0 (`UnaryOp` gains `Popc`, `Clz`, `Brev`). Both lowerers already ended their `UnaryOp` matches in a wildcard, so nothing stopped compiling; the three ops are declined by name: `Hip` (expression layer) as `UnsupportedOp`, the kernel layer as ``unary op `Popc` ``/`Clz`/`Brev`. Not lowered to `__popc`/`__clz`/`__brev`: the integer-width and `clz(0)` rules against the IR's oracle are undecided, and nothing is measured on a device.

## 0.3.1 - 2026-11-27 (allocated by pm-assist; unpopped 0.60.23 take, not breaking; tree-sitter held at 0.27.1 for the MSRV)

- Repin `unpopped`, `unpopped-vocab`, `unpopped-convert` 0.60.10 -> 0.60.23 (Unpopped notice 2026-11-27). `cargo test --workspace --locked` passes on one Windows machine with `REQUIRE_CLANG=1`; no source change needed. Version number is pm-assist's.

## 0.3.0 - 2026-11-27 (allocated by pm-assist; **Breaking** for rockfish-hip-emit and rockfish-hip-parse: Unpopped 0.60.10 take)

- **Breaking (Unpopped 0.60.10).** Repin `unpopped`, `unpopped-vocab`, `unpopped-convert` 0.58.0 -> 0.60.10. The seven KISS 0.24.0 `ElementKind` rows (`F128`, `I128`, `U128`, `I256`, `U256`, `F8E3M4`, `F8UE4M3`) are refused: `Hip::supports_dtype` says `Unsupported` (Hip's own answer, mutant-checked) and Unpopped's planner also refuses them. What HIP offers for them is unread.
- `tests/fixture_refusal.rs`: all 46 of Unpopped's published per-`Stmt` fixtures are checker-valid and each is lowered or refused by name (13 lowered, 13 declined as NVIDIA-only, 8 "no lowering", 9 unspelled, 3 module entries the checker sends to `check_module`; 13+13+8+9+3 = 46).
- **New: kernel-layer lowerer** (`src/kernel.rs`; board 506 plan). `Hip::lower_kernel` runs `check_kernel`, then lowers params, locals, `Let`/`Load`/`Assign`/`Store`/`If`/`For`/`While`/`Break`/`Continue`/`Return`, `MaskedLoad`/`MaskedStore`, plain `Barrier(Block, Full)` (`__syncthreads`), static `Shared` arrays, and `Const`/`ConstInt`/`Local`/`Exec`/`Add`/`Sub`/`Mul`/`Div`/`Cmp*`/`Neg`/`Max`/`Min`, float `Abs`/`Select`, and int<->float `Cast` (float to int: toward zero, clamped, NaN to 0) at f32, f64, i32, i64, u32, u64. Signed arithmetic wraps. Everything else is refused by name. The launch ABI (pointer plus per-axis `long long` strides) is a stated contract, not checked.
- **New: `Hip::lower_kernel_for(kernel, target)`** (CireSnave board 506 "A", 2026-11-26): subgroup-scope shuffles, votes (`Ballot` at wave 32 only), integer reductions and constant-lane broadcasts on RDNA1-4 (wave 32) and CDNA (wave 64) via HIP `__shfl`, `__shfl_xor`, `__all`, `__any`, `__ballot`, every source lane computed in range so the IR's edge rules are spelled, not inherited. The launch must state the subgroup size. Scans, block-scope collectives, `CollectiveTuple`, float reductions, GCN3, Vega, CDNA5 and unlisted targets stay declined by name (board 434 C). The gfx-id to generation list is ours, UNVERIFIED against an AMD page.
- **Tests:** a host-shim differential (`tests/differential.rs`, `tests/shim_threads`) compiles the lowered text for the host (a host thread per HIP thread, block and per-subgroup barriers, shuffles/votes as slot exchanges) and compares every buffer byte for byte with Unpopped's oracle on Max/Min, Cast, masked ops, all shuffle modes at the edge operands (wave 32 and 64), votes, integer reductions, broadcasts and shared memory; counted-anchor text mutants must be caught as value differences. `tests/kernel_cast_run.rs` host-runs the casts against Rust's saturating `as`. **UNMEASURED on a device**: the shim's subgroup behaviour is our model of AMD's (from the HIP docs); text parsed by host `clang++`, never `hipcc`.
- The 21 fixture declines are scheduled as ROADMAP rows R7-D01..R7-D21 (6.21).

## 0.2.0 - 2026-11-26 (allocated by pm-assist; **Breaking** for rockfish-hip-emit and rockfish-hip-parse (unpopped 0.58.0 take, folds 0.57); the rest of the workspace moves with it)

- **Breaking (Unpopped 0.57.0).** Repin `unpopped`, `unpopped-vocab` and `unpopped-convert` 0.56.12 -> 0.57.0 (pm-kernels TASK take-0.57). `cargo check` found no break; `cargo test --workspace` passes on one Windows machine. New by-name refusals in `Hip::lower_kernel`, (text says "no lowering"): `Stmt::ProxyFence`, `Stmt::Wgmma` and `Stmt::Tcgen05Mma` (their `a_layout`/`b_layout` fields included), `Stmt::WgmmaCommit`, `Stmt::Tcgen05Ld`, and `Place::Raw` / `Place::AllocRaw` in a load or store, at any nesting depth (`tests/kernel_refusal.rs`). `Stmt`, `Place` and `IntOp` are `non_exhaustive`, so the wildcards were checked by hand and stay.
- Closes the Unpopped #386 audit: the six `IntOp` variants (`Div`, `Shl`, `Shr`, `BitAnd`, `BitOr`, `BitXor`) are now named in `tests/int_op_audit.rs`, each pinned to the source it reaches at i32/i64/u32/u64. hip-emit never receives an `IntOp` (the `int_op` seam is unset; integers go through the `BinaryOp`/`ArithOp` seams). Text only; no HIP compiler ran.
- **Breaking (Unpopped 0.58.0).** Repin 0.57.0 -> 0.58.0 (pm-kernels TASK take-0.58; folds the 0.57.0 work above). New by-name refusals in `Hip::lower_kernel`: `Stmt::Tcgen05Alloc`, `Stmt::Tcgen05Dealloc`, `Stmt::Tcgen05RelinquishPermit` ("no lowering"), and `Stmt::CopyUnpack` (declined, as `CopyBulk`). The new `Tcgen05Mma` fields (`m`, `d_lane`, `b_ty`, `negate_a`, `negate_b`) and `Wgmma::a_regs` are covered by the existing refusals; `TmemMisuse` is a runtime trap the emitter never sees. Tests: struct-literal fixes, a `Wgmma` register-A fixture, and a checker-valid tensor-memory kernel (`check_kernel` accepts it) refused by name; a mutant disabling the `Tcgen05Alloc` and `CopyUnpack` arms fails four tests. Text only; no HIP compiler ran.

## 0.1.6 (allocated by pm-assist 2026-11-26; CI and lint attributes only, not breaking)

- CI: `cargo clippy`, `cargo test` and `cargo doc` run with `--locked` (CodeRipper SUP-001). The 16 hand-written `#[allow]` attributes now carry a `reason =` (GOV-010; the 103 in generated bindings stay for a generator pass). SUP-016 licence gate and R-PUBLISH-NOTICES added. No code change.

## 0.1.5 (allocated by pm-assist 2026-11-25; the Unpopped 0.56.12 repin is breaking only for rockfish-hip-emit and -hip-parse, whose numbers follow Unpopped; the project line takes a patch)

- CI: move the shared CodeRipper portfolio workflow to `467fd259d6d062cba4c5683d310f1a6f2b66e763` (CodeRipper 0.48.1, CODERIPPER_VERSION; pm-kernels TASK 2026-11-25). One separate commit; no config change.
- **Breaking (Unpopped 0.56.12).** Repin `unpopped`, `unpopped-vocab` and `unpopped-convert` 0.56.5 -> 0.56.12; `rockfish-hip-emit` and `rockfish-hip-parse` track 0.56.12. Every existing test passes unchanged (`cargo test --workspace` on one Windows machine, no failure), including the `scan_decline` decline test. Unpopped's notice (#386) that `IntOp` gained six non-exhaustive variants: no test fails, but no new spelling was added, so any new IntOp reaching hip-emit is whatever 0.56.12 plans; not separately audited by name.

## 0.1.4 (allocated by pm-assist 2026-11-24; R7-CI)

- CI honesty: the `rockfish-hip-emit` host-run tests (`gather`, `int_run`, `syntax`) printed a skip and passed when no `clang++` was found. `REQUIRE_CLANG=1` now makes that a failure (`tests/common`); `ci.yml` sets it on every OS and installs clang on ubuntu. Red-first shown on one machine (clang hidden, `REQUIRE_CLANG=1`: FAILED; unset: ok; real clang: ok). **UNVERIFIED until the first CI run:** that windows-latest and macos-latest find `clang++` on PATH.

## 0.1.3 (allocated by pm-assist 2026-11-23; rocsparse-sys, rocrand-sys, hip-emit gather, int host run, canonical LICENSE-APACHE)

- `rockfish-hip-emit` spells the **gather** (`ReadIndex::Indexed`) on the strided elementwise cell at f32/f64 and i32/i64/u32/u64, with an i32 or i64 index: the index operand's pointer takes the index type, `long long gext` (the data extent on the gathered axis) sits between `so_*` and the offsets, the name gains `_i32`/`_i64`, the load index is clamped into `[0, gext - 1]`, and Skip / ZeroFill / Clamp shape the store only. Same argument names and order as `baracuda-cuda-emit`. Scatter, views, and a gather at f16/bf16 stay typed refusals. New `tests/gather.rs`: ABI text checks and a **host run** (clang++ against the shim) of six dtype/policy cases with negative and past-the-end indices, all matching; a hand mutant (unclamped load index) is caught. **UNVERIFIED:** host C++ only, no hipcc, no device.
- `LICENSE-APACHE` replaced with the canonical Apache-2.0 text (byte-identical to sageant's; sha256 `cfc7749b`, 11358 bytes; ours was `eb6cb356`, 11282 bytes).
- New `crates/rockfish-hip-emit/tests/int_run.rs`: the emitted integer `Div`, `Shl` and `Shr` kernels (i32/i64/u32/u64) are compiled with host `clang++` against the shim and **run** on boundary vectors (b == 0, signed `MIN / -1`, counts at and past the width, every `a` against every `b`), compared with Rust's own wrapping integer ops (the ruled rule of Unpopped `docs/int-div-shift-semantics.md`): 12 kernels, all match. Two hand mutants (no `MIN / -1` guard; logical signed `Shr`) are caught. The count mask is not observable on an x86 host (hardware masks the count), so it stays read-only evidence. The shim gains `__forceinline__`, which no earlier syntax-check kernel used (the helpers are the first). **UNVERIFIED:** host C++ only; no hipcc, no device.
- New `rockfish-rocrand-sys`: 30 rocRAND host-API functions bound at runtime: generator creation (device, host, blocking host), seed/offset/ordering/stream/quasi-random dimensions, uniform/normal/log-normal (f32, f64), Poisson, raw integer generators, the discrete and Poisson distributions, and the Sobol direction-vector and scramble-constant tables. Only the host API is vendored: `rocrand.h`, `rocrand_discrete_types.h`, `rocrandapi.h` and the `rocrand_version.h.in` template from rocm-libraries 3a2a9bc (rocm-7.2.4), MIT, byte-identical to upstream (`tools/verify-vendor.sh --online`, fail=0); the HIP includes and `rocrand_version.h` are Rockfish-written stubs. The three half-precision generators are not bound. **UNVERIFIED:** no rocRAND library on the laptop, so library names and symbols are header-derived and no number was generated.

- New `rockfish-rocsparse-sys`: 84 rocSPARSE functions bound at runtime through `rockfish-core`'s `Library`: handle, stream and pointer-mode calls; matrix descriptors; format conversion (`csr2csc`, `csr2coo`, `coo2csr`, csr/dense); sparse level-1; `csrmv`, `csrmm`, `csrsv`, `csrilu0`, `csric0`, `csrgeam` at single and double precision; and the generic `spmv`, `spmm`, `spgemm`, `sddmm` API with its descriptors. 113 headers vendored from rocm-libraries 3a2a9bc (rocm-7.2.4), MIT, byte-identical to upstream (`tools/verify-vendor.sh --online`, fail=0); `rocsparse-export.h` and `rocsparse-version.h` are Rockfish-written stubs. `gen-bindings` gains a `rocsparse` target. **UNVERIFIED:** no rocSPARSE library on the laptop (Ollama's bundle has none), so library names and symbols are header-derived and no sparse kernel ran. Complex, BSR/ELL/HYB, `spsv`/`spsm` and debugging entry points are not bound.

## 0.1.2 (allocated by pm-assist 2026-11-22; rocsolver-sys, HIP emit offsets, syntax test)

- New `rockfish-rocsolver-sys`: 36 rocSOLVER functions (single and double precision `potrf`, `potrs`, `potri`, `getrf`, `getrs`, `getri`, `geqrf`, `gelqf`, `orgqr`, `ormqr`, `gesv`, `posv`, `gels`, `gesvd`, `syev`, `syevd`, `sygv`, `trtri`) bound at runtime through `rockfish-core`'s `Library`; the rocBLAS handle, status and enum types are reused from `rockfish-rocblas-sys`. Headers vendored from rocm-libraries 3a2a9bc (rocm-7.2.4), MIT, byte-identical to upstream (`tools/verify-vendor.sh --online`); `rocsolver-export.h` and `rocsolver-version.h` are Rockfish-written stubs. `gen-bindings` gains a `rocsolver` target and an `extra_includes` field. **UNVERIFIED:** no rocSOLVER library on the laptop (Ollama's bundle has none), so library names and symbols are unchecked and no factorisation ran. Complex, batched and strided-batched variants are not bound yet.
- `rockfish-hip-emit` spells **runtime base offsets** on the strided elementwise cell (f32/f64, the integer dtypes, f16/bf16): `long long off{i}` per `BaseOffset::Runtime` input (ascending) then `offo`, between `so_*` and `n`; the pointers are bumped at kernel entry (before a fully broadcast operand's hoisted load); the kernel name gains `_off1`/`_off1o`/`_offo` so the ABIs never share a symbol. Same names and order as `baracuda-cuda-emit`. Views, gather and scatter stay typed refusals; an offset on any other schedule is refused. New `tests/offsets.rs` (4 text tests). **UNVERIFIED:** text only, no HIP compiler has seen it.
- New `crates/rockfish-hip-emit/tests/syntax.rs` and a Rockfish-written shim `tests/shim/hip/hip_runtime.h`: 37 emitted kernels (scalar, strided, strided with offsets, vectorized, reduction, scan and window cells at f32/f64/i32/i64/u32/u64/f16/bf16) are run through `clang++ -fsyntax-only` and all parse and type-check as C++. This shows syntax only: no HIP compiler, no launch, no numerics (still UNVERIFIED on the rig). Skips with a printed message where no clang++ is found (`ROCKFISH_CLANG` names one).


## 0.1.1

- New `rockfish-rocfft-sys`: the rocFFT public C API (29 functions: plans, plan descriptions, bricks/fields, execution info, callbacks, cache serialisation) bound at runtime through `rockfish-core`'s `Library`. Header vendored from rocm-libraries 3a2a9bc (rocm-7.2.4), MIT, byte-identical to upstream (`tools/verify-vendor.sh --online`). Three exported names are not bound: `rocfft_execution_info_set_mode` and `rocfft_execution_info_get_events` sit under `#if 0` in the header, and the offline tuner needs a build macro. **UNVERIFIED: no rocFFT library on the laptop (Ollama's ROCm bundle has none), so library names and symbols are header-derived; no GPU call.** Workspace 0.1.1 (proposed; pm-assist allocates).

## 0.1.0

- **Breaking (Unpopped 0.56.5).** Repin `unpopped`, `unpopped-vocab` and `unpopped-convert` 0.56.2 -> 0.56.5 (atanh oracle fix; scan operand-layout checks are now typed `PlanError::InadmissibleOpInCell` declines instead of panics); `rockfish-hip-emit` and `rockfish-hip-parse` track 0.56.5. Every existing test passes unchanged. New test `tests/scan_decline.rs`: a scan over a transposed input is `Err(InadmissibleOpInCell)` at plan time (control: the dense layout plans and lowers), so rockfish has no strided scan to emit.
- `rockfish-hip-emit` spells the sliding-window pool's post-expression: any epilogue over the folded value (`Reduced(0)`, constants, runtime parameters), at f32/f64, the integer dtypes and f16/bf16 (the epilogue runs at the compute type, then one rounding on store; no parameter at a half dtype). An epilogue that reads an input operand stays refused (typed, with a control that lowers). **UNVERIFIED:** the oracle hands the epilogue the unrounded `f64` fold, this kernel the value narrowed to the compute type, so a float epilogue may differ in the last bit; no differential run. Tests: `tests/window.rs`. **Text only: UNVERIFIED against a HIP compiler or an executed run (rig row).** Workspace 0.1.0 (proposed; pm-assist allocates).

## 0.0.47

- `rockfish-hip-emit` spells the strided elementwise cell and the sliding-window pool at `f16`/`bf16`. Both follow the scalar half cell's rule: elements are stored as `unsigned short`, widened on load through Unpopped's software codec, computed at `float`, and rounded to nearest even once on store (no `__half`/`__hip_bfloat16`). The window folds in `double`, as Unpopped's `eval_window` does, and rounds once at the store; the strided cell keeps the f32 cell's launch ABI (element strides). A runtime parameter at a half dtype is still refused (its dtype is not settled). Still refused: a window post-expression; reductions and scans have no strided schedule (Unpopped 0.56.2's plan gate requires contiguous, unflipped inputs). Tests: `tests/strided.rs`, `tests/window.rs` (both half dtypes, the parameter refusal with a control that lowers). **Text only: UNVERIFIED against a HIP compiler or an executed run (rig row); `ldexpf`/`frexpf`/`floorf` on the device remain assumed. No host differential run.** Workspace 0.0.47 (proposed; pm-assist allocates).

## 0.0.46

- `rockfish-hip-emit` spells the sliding-window pool at `i32`/`i64`/`u32`/`u64` (`Sum`/`Prod`/`Max`/`Min`; the float-only refusal is lifted). The fold is in the dtype itself, as Unpopped's `eval_window` does: `Sum`/`Prod` wrap in the unsigned type of the same width (signed overflow is undefined in C++), `Max`/`Min` compare in the dtype (no NaN test, no `double`, so no rounding above 2^53). A window with no in-bounds tap is refused by the reader, so no empty-window value is spelled. Integer `Mean` never reaches the emitter (Unpopped's plan gate refuses it; the emitter's typed refusal is the backstop). Still refused: `f16`/`bf16` window, a window post-expression. Tests: `tests/window.rs` (every integer dtype and op; a float control that fails if the integer branch is not taken). **Text only: UNVERIFIED against a HIP compiler or an executed run (rig row); no host differential run.** Workspace 0.0.46 (proposed; the PM allocates).

## 0.0.45

- **Breaking (Unpopped 0.56.2).** Repin `unpopped`, `unpopped-vocab` and `unpopped-convert` from 0.47.0 straight to 0.56.2 (0.48 to 0.56.1 were not used: 0.56.2 was the latest published on 2026-11-17); `rockfish-hip-emit` and `rockfish-hip-parse` now track Unpopped 0.56.2. The workspace builds and every existing test passes unchanged. New: `Hip::lower_kernel` refuses every kernel-layer kernel with `UnsupportedKernel`, and by name (with its reason) any kernel containing `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `WgmmaWait`, `Tcgen05Commit`, `AsyncWait`, `CopyAsync`, `AsyncCommit`, `Collective` or `CollectiveTuple` (the last five per board 434 C: ), at any `If`/`For`/`While` depth; these are never lowered to hardware operations on AMD hardware (CireSnave, 2026-11-16). `tests/kernel_refusal.rs`: one by-name test per statement, nested cases, a plain-refusal control, and a mutation control. `Tcgen05Commit`'s basis wording is the PM's ( extension, not read against the claims). Workspace 0.0.45 (proposed; the PM allocates). **Emitted text still UNVERIFIED against a HIP compiler (rig row).**

## 0.0.44

- Docs and refusal control, no behaviour change. a notes file (since removed) recorded CireSnave's 2026-11-16 ruling: the mbarrier statements `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk` and `WgmmaWait` are DECLINED, never lowered to hardware operations for AMD. `README.md` no longer says "No code yet" and lists the declined set. New test `tests/kernel_refusal.rs`: a kernel-layer kernel is refused with `LowerError::UnsupportedKernel` (the by-name refusal waits for an Unpopped release that has the `Mbar*` statements; 0.47.0 has none). ROADMAP R7: a duplicated 0.0.40 entry removed. Workspace 0.0.44.

## 0.0.43

- CI: move the shared CodeRipper portfolio workflow to `c72a6e03479d914de8ea8a73609ba73e93a0de92` (CodeRipper 0.47.5) and migrate `.coderipper.toml` to numbered rule ids (`version-consistency` -> `WSP-010`). No code change. Workspace 0.0.43.

## 0.0.42

- **Breaking (Unpopped sk8, 0.47.0).** Repin `unpopped` and `unpopped-vocab` to ~0.47.0; `rockfish-hip-emit` and `rockfish-hip-parse` now track Unpopped 0.47.0 (version allocated by the PM). Unpopped moved its tree-sitter walkers (`lift_elementwise`, `lift_reduction`, `lift_scan`, `lift`, `Frontend`) out of `unpopped`'s `convert` feature into the new `unpopped-convert` 0.47.0 crate: `rockfish-hip-parse` now depends on `unpopped-convert` and imports `unpopped_convert::...`; the round-trip tests in `rockfish-hip-emit` do likewise. No emitter behaviour change; `Cargo.lock` regenerated (the `structure_key` calls in the tests compile and pass unchanged). Workspace and tests: build and `cargo test --workspace --all-features` pass on the Windows laptop. **Emitted text still UNVERIFIED against a HIP compiler (rig row).**

## 0.0.41

- Repin `unpopped` and `unpopped-vocab` to ^0.45.17 (includes U33) in `rockfish-hip-emit` and `rockfish-hip-parse`; both crates now track Unpopped 0.45.17. Unpopped 0.45.17's plan gate admits integer elementwise `Max`/`Min`, so `rockfish-hip-emit` now spells them at `i32`/`i64`/`u32`/`u64` as a plain compare (`((a) > (b) ? (a) : (b))`; integers have no NaN); test `integer_max_min_is_a_plain_compare_at_every_integer_dtype`. **UNVERIFIED against a HIP compiler or an executed run (rig row).** Workspace 0.0.41.

## 0.0.40

- `rockfish-hip-emit` spells the strided elementwise cell at `i32`/`i64`/`u32`/`u64` (the float-only refusal and the schedule gate for integers are lifted). The body goes through the existing integer seams (wrapping `Add`/`Sub`/`Mul`, total `Div`/shifts, comparisons, `Select`); addressing, unravel and the launch ABI are the float cell's, unchanged. Still refused: `Coord` at an integer dtype (Unpopped's plan gate refuses it: "int-literal coordinate spelling is a follow-up"), `f16`/`bf16` on this schedule, strided window, and strided reduction/scan (not built). Tests: `tests/strided.rs`, text only. **UNVERIFIED against a HIP compiler or an executed run (rig row); no host differential run.** Workspace 0.0.40; `rockfish-hip-emit` and `rockfish-hip-parse` keep tracking Unpopped 0.45.12.

## 0.0.39

- `rockfish-hip-emit` spells the strided elementwise cell (`Schedule::Strided`, `Access::Elementwise`) at `f32`/`f64`: a grid-stride loop over the `n` output elements, each unravelled row-major into `c0..c{rank-1}` against the iteration shape, every input and the output addressed by its own element strides (a transposed or sliced operand is read in place; a broadcast axis drops its term; an operand broadcast on every axis is loaded once before the loop). A `Coord(d)` leaf now lowers here (`((float)c{d})`); on the contiguous cells it is still a typed decline. Launch ABI (stated, not checked; element strides): `(in0.., out, shape0.., s{i}_{d}.., so_0.., n, params..)`, the argument names of `baracuda-cuda-emit`'s strided kernel. Still refused, typed: views, gather, scatter and base offsets (`check_plan_shape`), integers and `f16`/`bf16` on this schedule. Tests: `tests/strided.rs`, text only. **UNVERIFIED against a HIP compiler or an executed run (rig row); no host differential run this time.** Workspace 0.0.39; `rockfish-hip-emit` and `rockfish-hip-parse` keep tracking Unpopped 0.45.12.

## 0.0.38

- `rockfish-hip-emit` spells the sliding-window pool (`Schedule::Window`, the pooling family) at `f32`/`f64`: `Sum`, `Mean`, `Prod`, `Max`, `Min`, over any pooled axis. One thread per output cell (grid-stride), an independent fixed-order fold over taps `p = o*stride - pad_lo + kk*dilation` (skipped outside `[0, k_in)`), `double` accumulator narrowed once at the store, as Unpopped's `eval_window` folds in `f64` (0.45.12). `Mean` divides by `size` (`count_include_pad`) or the valid-tap count (`0` when none); `Max`/`Min` keep the oracle's NaN rule and answer the monoid identity when no tap was valid. The pre-map is lowered over each tap by the existing seams. Launch ABI (stated, not checked): `(in0.., out, outer, k_in, k_out, inner, params..)` with the tensor split `(outer, k, inner)` around the pooled axis; the caller owes the oracle's every-window-has-a-real-tap precondition. Refused, typed: integer dtypes, `f16`/`bf16`, a fused post-expression, a non-dense (broadcast, flipped, dequantised) input. Strided and block-parallel schedules are unchanged (not built; block-parallel is a ruling). Tests: `tests/window.rs`, text only. **UNVERIFIED against a HIP compiler or an executed run (rig row); no host differential run this time.** Workspace 0.0.38; `rockfish-hip-emit` and `rockfish-hip-parse` keep tracking Unpopped 0.45.12.

## 0.0.37

- `rockfish-hip-emit` spells the serial prefix scan at `i32`/`i64`/`u32`/`u64`: `Sum`, `Prod`, `Max`, `Min`, forward or reverse, inclusive or exclusive (the plan already admitted them; the emitter refused any integer scan). `Sum`/`Prod` accumulate in the unsigned type of the same width, so signed overflow is never undefined. `Max`/`Min` compare in the dtype with a `have` flag; an exclusive `Max`/`Min` scan writes the dtype extreme (`Max` the minimum, `Min` the maximum) before the first element is folded, as the oracle (`eval_scan` / `scan_identity`, Unpopped 0.45.12) does. Integer `Mean` and the bitwise folds emit nothing (the plan gate and the oracle refuse them). A non-identity `post` is still refused, as for floats. Tests: `tests/int_scan.rs`, text only. UNVERIFIED against a HIP compiler or an executed run (rig row); no host differential run this time. Workspace 0.0.37; `rockfish-hip-emit` and `rockfish-hip-parse` keep tracking Unpopped 0.45.12.

## 0.0.36

- `rockfish-hip-emit` spells the sequential last-axis reduction at `i32`/`i64`/`u32`/`u64`: `Sum`, `Prod`, `Max`, `Min` (the plan already admitted them; the emitter refused any integer off the scalar cell). `Sum`/`Prod` accumulate in the unsigned type of the same width (wrapping is defined, and wrapping at the end equals wrapping at every step, which is Unpopped's oracle rule), stored as `(T)acc`. `Max`/`Min` compare in the dtype (no NaN rule) and an empty axis answers `0`, as the oracle does. The body goes through the integer seams (a total `Div`, `Select` or comparison inside works) and its helpers are emitted ahead of the kernel. Refused, typed: integer `Mean`, `And`/`Or`/`Xor`, and an integer scan. Still refused by Unpopped's own plan gate, not here: integer elementwise `Max`/`Min`. Tests: `tests/int_fold.rs`. **Text only: no HIP compiler has seen it (rig row).** One-off host check, not in CI: the emitted kernels for all 16 dtype/op cells, through a shim `hip_runtime.h`, compiled with host clang++ at `-O0` and `-O2` and run over boundary-heavy random inputs at `k` in {0,1,2,3,5,17,64} against a `__int128` reference with wrap at every step: 420,000 cases per cell and level, 0 mismatches in all 32 runs. A seeded mutant (i32 `Max` without the `have` guard) was caught: 32,004 mismatches.

## 0.0.35

- `rockfish-hip-emit` spells `f16` and `bf16` on a `rocm:` target (`Hip::supports_dtype` answers `Supported`), on the scalar and the 2/4-wide vectorized elementwise cells. Buffers are `unsigned short` (`ushort2`/`ushort4` for a vector cell); the body is computed at `float` (Unpopped's `Compute` rule): each element is widened on load and the result narrowed once on store, round to nearest even. The conversion is Unpopped's plain-C codec `unpopped::cfamily::half_helpers` (checked by `unpopped-cpu-c` against an independent codec), unchanged except `static` becomes `static __device__` and `INFINITY`/`NAN` become `__builtin_inff()`/`__builtin_nanf("")`. **No `__half` or `__hip_bfloat16` and no AMD header beyond `hip_runtime.h`.** Refused, typed: a reduction, scan or any other schedule at a half; a runtime parameter at a half (its dtype is not settled). Tests: `tests/narrow.rs`. **Text only: no HIP compiler has seen it (rig row);** `ldexpf`/`frexpf`/`floorf` on the device are assumed from `hip_runtime.h`. One-off host check, not in CI: the emitted `a * b + a` kernel for f16 and bf16, scalar and vectorized (odd length, so the scalar tail runs), through a shim `hip_runtime.h`, compiled with host clang++ at `-O0` and `-O2` with `-ffp-contract=off`, over every `a` (65,536) against 4,673 operand patterns per `a` (all of 0..2047 and 63489..65535 plus every 97th between, plus one padding element, so subnormals, infinities and NaNs are included), against an independent integer-bit reference codec: 306,249,728 cases per run, 0 mismatches in all eight runs (NaNs compared as a class). A seeded mutant (ties round up in the f16 encoder) was caught: 35,762 mismatches.
## 0.0.34

- `rockfish-hip-emit` and `rockfish-hip-parse` move to Unpopped 0.45.12 and take its version, 0.45.12 (`unpopped` / `unpopped-vocab` `0.45.12`). No source change was needed; every test unchanged and green. The four NVIDIA-only statements (`AsyncWait`/`CopyAsync`/`AsyncCommit`/`Collective`) are not lowered: the emitter handles `KernelPlan`s only. **Text only: no HIP compiler has seen it (rig row).**
## 0.0.33

- Docs only: a notes file (since removed) recorded the NVIDIA async-scheduling and barrier-aggregation (`Collective`) declines (CireSnave 2026-11-13); exposure: none today (the emitter lowers `KernelPlan`s, never `Stmt`).
## 0.0.32

- `rockfish-hip-emit` and `rockfish-hip-parse` move to Unpopped 0.43.2 (the newest on crates.io; Unpopped's own main is ahead at 0.45.x, unpublished) and take its version, 0.43.2. `ReduceOp` is now `#[non_exhaustive]` and gained `And`/`Or`/`Xor`/`MaxNum`/`MinNum`/arg-reductions; the emitter spells only `Sum`/`Mean`/`Prod`/`Max`/`Min`, so `check_fold_op` now returns a typed `shape` refusal ("not spelled by this emitter") for any other op instead of failing to compile. Test: `unspelled_reduce_ops_are_refused_not_panicked` (2 of the 5 probed ops reach the emitter; the plan gate refuses the others). The refusal was not mutation-checked. All other tests unchanged and green. **Text only: no HIP compiler has seen it (rig row).**

## 0.0.31

- `rockfish-hip-emit` and `rockfish-hip-parse` move to Unpopped 0.40.11 and take its version, 0.40.11 (`unpopped` / `unpopped-vocab` `0.40.11`). Under `Backend::total_integer_ops` the plan gate now admits an integer `Select` and the six comparisons, and `Hip` spells them at `i32`/`i64`/`u32`/`u64`: a comparison is `((a OP b) ? (T)1 : (T)0)`, `Select` is `((c) != 0 ? (T)(a) : (T)(b))`, one arm evaluated. Integer `Rem` has no native op; it is `Select(b == 0, 0, a - (a / b) * b)` over the total `Div` (`b == 0` gives 0, `MIN % -1` gives 0), and now lowers. Still refused: integer `Max`/`Min`/`Fma`/unary ops (gate or typed decline). Tests: `tests/int_ops.rs` (comparison text for all six ops at four dtypes, Rem text per dtype). **Text only: no HIP compiler has seen it (rig row).** One-off host check, not in CI: the emitted `Rem` kernel text for all four dtypes, through a shim `hip_runtime.h`, was compiled with host clang++ at `-O0` and `-O2` and run over the full cross product of boundary values (0, 1, 2, 3, 7, MAX, MAX-1, MIN, MIN+1, MAX/2, MAX/2+1, signed -1, -2, -3, -7, MIN/2, and 2^53-1/2^53/2^53+1 at 64 bits) against an independent reference (`b == 0` gives 0, `MIN % -1` gives 0, else `%`): 0 mismatches in all eight runs (256/361/121/196 cases per dtype). A seeded mutant (zero-divisor arm gives `a`) was caught (15 mismatches at i32).

## 0.0.30

- `rockfish-hip-emit` and `rockfish-hip-parse` move to Unpopped 0.40.7 and take its version, 0.40.7 (the crates that track Unpopped; dependency `unpopped` / `unpopped-vocab` `0.40.7`). 0.40.7 adds `Backend::total_integer_ops`; `Hip` opts in and now lowers integer compute at `i32`, `i64`, `u32`, `u64` on the scalar elementwise cell. By the total rule of Unpopped's `docs/int-div-shift-semantics.md`: `Div` is a small `__device__` helper (`b == 0 ? a : ...`, signed `MIN / -1` gives `MIN`, the division only in the arm that runs when the guards pass); `Shl`/`Shr` mask the count (`& 31u` / `& 63ull`) and `Shl` goes through the unsigned type; `Add`/`Sub`/`Mul` wrap through the unsigned type when signed; `BitAnd`/`BitOr`/`BitXor` are the C operators; `ConstInt` is an exact literal of the kernel's type (`7LL`, `7u`, `7ull`, the signed minimum as `(-MAX - 1)`), declined when out of range or of another type. Only the helpers a kernel uses are emitted. Refused, typed: an integer vectorized, reduction or scan schedule; every float-only node at an integer dtype. Not spelled: integer `Rem` (the plan gate does not admit the `Select` it needs at an integer dtype). `Hip::supports_dtype` now answers `Supported` for the four integer dtypes. Tests: `tests/int_ops.rs` (text, each guard, refusals). **Text only: no HIP compiler has seen it (rig row).** One-off host check, not in CI: the emitted helper bodies for all four dtypes were compiled with host clang++ at `-O0` and `-O2` and matched an independent reference on the boundary vectors (divisors `0, 1, -1, MIN, MAX`-class, counts `0, 1, N-1, N, N+1, 255, -1`); a mutant without the zero guard crashed on the host's trapping divide. A mutant with the wrong mask width was NOT caught on the host (x86 masks shift counts in hardware), so the mask is pinned by the text test only.

## 0.0.29

- `rockfish-hip-emit` (stays 0.40.0, tracking Unpopped): the `Hip` backend now lowers `f64` as well as `f32` on a `rocm:` target, across all four shapes (scalar, vectorized, reduction, scan). At `f64` operands and outputs are `double` (`double2` / `double4` vectors), math calls drop the `f` suffix (`sqrt`, `fma`, `fmax`), a constant is printed as the unsuffixed `f64` (non-finite still refused), `Select` tests against `0.0`, and the kernel is named `rockfish_hip_<op>_f64`. The `f32` text is unchanged. Not done, deliberately: total integer `Div`/`Shl`/`Shr`. Unpopped 0.40 rejects an integer `Div` at the plan gate and admits integer dtypes only with `const_int`/`int_op` seams, so those spellings are a separate integer-dtype row, not a change to this float path. **Text only: no HIP compiler has seen it (rig row).**
## 0.0.28

- `rockfish-hip-emit` (stays 0.40.0, tracking Unpopped): the `Hip` backend spells three more `f32` nodes it used to refuse. `Max`/`Min` are the NaN-propagating compare-select with A on ties (`a != a ? a : (b != b ? b : (a >= b ? a : b))`), never `fmaxf`/`fminf` (those are `FmaxIeee`/`FminIeee`). `Fma` is `fmaf(a, b, c)`, one rounding. `Select` tests the condition against `0.0f` in f32 and picks an arm without computing on it. `rockfish-hip-parse` lifts neither `fmaf` nor a C cast, so Fma and Select are pinned by a text test; Max/Min lift to their compare-select expansion (test with a `>=` to `>` control). **Text only: no HIP compiler has seen it (rig row).**

## 0.0.27

- `rockfish-hip-emit` and `rockfish-hip-parse` move to Unpopped 0.40.0 (Breaking, pre-1.0: the second number) and take its version, 0.40.0, as the crates that track Unpopped. The dependency is `unpopped` / `unpopped-vocab` `0.40`. **No source change was needed:** 0.40.0's one addition, `Stmt::AtomicRmw` (relaxed, global integer buffer element), is in the kernel statement layer, and Rockfish lowers `KernelPlan`s only; nothing here matches on `Stmt`, so there is no arm to add and no atomic is emitted (a kernel-layer HIP emitter would spell `atomicAdd` / `atomicMax` / `atomicMin` on `int`; that row does not exist yet). Unpopped 0.39 oracle changes (a window with no in-bounds tap panics; `Shl`/`Shr` counts are taken modulo the width) do not touch the text emitter. Re-verified: workspace clippy `-D warnings` clean and every test green with `--all-features`.

## 0.0.26

- `rockfish-hip-emit` (stays 0.38.4, tracking Unpopped): the `Hip` backend now lowers a body that reads runtime scalar parameters (`Param(i)`), where it used to refuse it. Every kernel (scalar, vectorized, reduction, scan) takes the params it reads as trailing `float p<i>` arguments after its last fixed argument, ascending by index, distinct, unread indices omitted; the body spells the leaf `p<i>`. In a vectorized kernel a param stays a scalar `float` used by every lane. The argument order is a stated launch contract. Params are `f32` only, as Unpopped's plan gate already requires. Tests: 3 new in `emit.rs`, 1 in `fold.rs` (the old "a param is refused" test is replaced). **Text only: no HIP compiler has seen it (rig row).** Also: the vectorized emitter's string literals are written with `\n` escapes instead of raw line breaks (same text).

## 0.0.25

- Docs only: `ROADMAP.md` status cells match what merged. R5 reads merged with R5-H as its own open item (needs a second AMD machine, board 329); R6c (`rockfish-miopen-sys`, #15) and R6-L (#17) no longer say "in PR"; R7 lists R7c, R7d and the `Vectorized` schedule as merged. No code change.

## 0.0.24

- `rockfish-hip-emit` (stays 0.38.4, tracking Unpopped): the `Hip` backend lowers `Schedule::Vectorized` for the `f32` elementwise cell on a `rocm:` target, widths 2 and 4 (`float2` / `float4` loads and stores, each lane the scalar body over that lane's components, a scalar tail for `n % width`). Other widths are a typed `UnsupportedPlanShape`. Operand alignment is a stated contract of the cell key, not checked. 4 new tests. **Text only: no HIP compiler has seen it (rig row).**

## 0.0.23

- Test only: `rockfish-core/tests/no_text_file_contains_a_nul_byte.rs`, a port of Unpopped's guard. It scans `git ls-files` for a 0 byte in any text-extension file, with a population control and a matcher control, and was seen red on an injected NUL. Clean at `origin/main` (0 offenders). No library change.

## 0.0.22

- `rockfish-hip-emit` (new feature `hiprtc`, off by default; runtime-loaded, no ROCm needed to build): `HipRtcCompiler`, an `unpopped::Compiler` over `rockfish-hiprtc` that compiles HIP source to an AMD GPU code object with `--offload-arch=<gfx>` and reports `ArtifactKind::HipCodeObject` (Unpopped 0.38.0+). `HipRtcCompiler::new` declines, as a typed `HipRtcTargetError`, a target outside `rocm:` or whose capability set is not `gfx<lowercase hex>`; a compile failure returns hipRTC's log in the error string; `max_compile_ms` is not enforced (hipRTC has no deadline API). Tests: 4 (target grammar with both decline arms, artifact kind, and a compile that passes both ways, printing which). **hipRTC compile UNVERIFIED: this laptop has no `hiprtc.dll` (measured: the compile test took the absent-library path), so the option spelling and the produced bytes have never run; rig row.**


## 0.0.21

- `rockfish-hip-emit`: the `Hip` backend now also lowers the sequential last-axis reduction (`Sum`, `Mean`, `Prod`, `Max`, `Min`) and the serial prefix scan (`Sum`, `Prod`, `Max`, `Min`; `reverse`, `exclusive`), `f32` on a `rocm:` target, as one-thread-per-row kernels with a `double` accumulator (the oracle's width) and the launch ABI `(in0.., out, rows, k)`. Outer/middle/multi-axis reductions, fused post-expressions, the cooperative block scan, `RowReduce`, `Window`, `Contraction` and `RowSort` stay typed `LowerError`s. No wavefront width is used or assumed (the emitter owns the width; `KernelPlan` carries none). Tests: 11 new (goldens, per-op text with a pairwise-different control, flag effects, each refusal paired with a lowering control, a no-warp-assumption check). One-off host check (VS `clang++` with a HIP built-in shim, not in CI): 21 kernels match a reference transcription of the oracle loops. **Still no HIP compiler has seen any emitted text, and nothing ran on a GPU (compilation UNVERIFIED; rig row).**

## 0.0.20

- New crate `rockfish-hip-emit` (unpublished; version tracks Unpopped, 0.38.4 = the `unpopped` built and tested against): the `Hip` `unpopped::backend::Backend` (`name` "hip", `provider` "rockfish"), so Unpopped can lower a plan to HIP C++ source. Scope is one cell: the scalar contiguous elementwise schedule, one output, `f32`, on a `rocm:` target; everything else (vectorized/strided schedules, runtime parameters, other dtypes, other namespaces, `Fma`, `Select`, comparisons, `Max`/`Min` and the ops listed in `docs/DESIGN-R7.md` section 5a) is a typed `LowerError`. Spellings are stated in the emitter, not inherited from CUDA output, and are the inverse of what `rockfish-hip-parse` lifts; constants are rounded to `f32` as the IR defines and refused if they overflow, underflow or are non-finite; the kernel body turns floating-point contraction off. Tests: golden text, round trip through the HIP frontend with a one-operator-change control, and each refusal paired with a lowering control. **Emits text only: no HIP compiler has seen it and nothing ran on a GPU (compilation UNVERIFIED; rig row).** `KernelPlan` carries no wavefront size (recorded for R7c).
- `Cargo.lock`: `unpopped` and `unpopped-vocab` 0.38.0 -> 0.38.4; `rockfish-hip-parse`'s 14 tests pass against 0.38.4 (its own version stays 0.38.0 until the PM allocates).

## 0.0.19

- New crate `rockfish-hip-parse` (unpublished; version tracks Unpopped, 0.38.0 = the `unpopped` built against): `parse_hip`, `HIP_RESIDUE` and the `HIP` `unpopped::convert::Frontend`, so HIP C++ elementwise, reduction and scan kernels lift to Unpopped's IR. Grammar is `tree-sitter-cuda` 0.21 (no HIP grammar is on crates.io); 11 hand-written HIP idioms (HIP index macros, `__launch_bounds__`, `__restrict__`, `extern "C"`, `__device__` helpers, `<<<>>>`, `hipLaunchKernelGGL`, `__half`) parse with no error node. Residue (shared memory, atomics, barriers, wave/lane intrinsics, AMDGCN builtins, BLAS/MIOpen calls, host launches, asm) refuses as `Inexpressible`; fast-math spellings (`__expf`) refuse rather than lift as the accurate op. Text-level only: no HIP code was compiled or run, and only these idioms are tested.

## 0.0.18

- Docs only: new `docs/DESIGN-R7.md` (HIP C++ parser and emitter on Unpopped's `Frontend`/`Backend`/`Compiler`; `rockfish-hip-parse` and `rockfish-hip-emit` track Unpopped's version; nothing compiled or run on a GPU) and a ROADMAP pointer. No code change.

## 0.0.17

- Docs only: `docs/DESIGN-R5.md` records the decision that `hip()` is a process-wide lazily loaded table (as Baracuda's `driver()`), and corrects the section 3 and 5 text that described the superseded `Arc<Hip>` handle and fake-table test. No code change.

## 0.0.16

- `rockfish-core` (Windows): a library candidate given as an absolute path (`ROCKFISH_<NAME>_PATH`, or a found install) is now loaded with `LOAD_WITH_ALTERED_SEARCH_PATH`, with forward slashes rewritten to backslashes, so DLLs it depends on are found beside it. Measured on one Windows laptop, same DLL, directory not on `PATH`: Ollama's ROCm 7.1 `rocblas.dll` failed to load before (`LoadLibraryExW failed`) and loads after (56 symbols resolve, version `5.1.1.787bb67272-dirty`), also when the path is written `C:\Users\...\Local/Programs/...`. Bare names keep the default search. Unchanged on Linux. The sibling-dependency case is measured by hand only; the tests cover the forward-slash path and a missing path.

## 0.0.15

- New crate `rockfish-rocblas` (unpublished): safe rocBLAS layer on `rockfish-hip`. `rocblas()` process-wide table, `version()`, `Handle` (on a device's default stream, or `Handle::on_stream(&Stream)` whose lifetime ties it to the stream; host-pointer-mode scalars; `synchronize`), and `Handle::gemm` / `gemm_strided_batched` over `DeviceBuffer`s for `f32`, `f64` and, with feature `half`, `half::f16` / `bf16` (accumulating in `f32`) via `rocblas_gemm_ex`. Shapes, leading dimensions, buffer lengths, strides and device mismatches are checked before any call and reported as `Error::Misuse`; `Error::Api` names the status from `rocblas_status_to_string`, else a built-in table. Measured on one Windows laptop: `version()` returns `5.1.1.787bb67272-dirty` from Ollama's ROCm 7.1 bundle (on `PATH`), and the absent-library and missing-symbol paths give error values. NOT run on a GPU: no handle has been created against a real rocBLAS and no GEMM has run (that bundle has no gfx1036 kernels and uses `amdhip64_7.dll`, not System32's `_6`); the GEMM correctness test skips, printing why, when no rocBLAS loads. GEMM on a real device is a rig row.

## 0.0.14

- New crate `rockfish-miopen-sys` (unpublished): runtime-loaded bindings for the MIOpen HIP backend, 42 functions: handle and stream, tensor descriptors and tensor ops, convolution descriptors, workspace size, find, forward / backward data / backward weights / bias, and activation. This is the part Fuel's cuDNN-backed Conv1D/Conv2D maps onto. `hipStream_t` is the `rockfish-hip-sys` type. UNVERIFIED end to end: no MIOpen library exists on the one machine used, so neither the library names (`MIOpen.dll`, `libMIOpen.so.1`: guesses) nor the exported symbols were checked; the symbol test passes through its not-found arm and says so. The other 224 functions in `miopen.h` (pooling, batchnorm, RNN, fusion, solution API, ...) are not bound.
- `vendor/miopen`: `miopen/miopen.h` (MIOpen 3.5.1) at `ROCm/rocm-libraries` tag `rocm-7.2.4`, byte-identical to the upstream blob, with licence and manifest; `tools/verify-vendor.sh` checks it with the other sets. `miopen.h` is C++-valid but not C-valid, so `tools/gen-bindings miopen` parses it as C++.

## 0.0.13

- New crate `rockfish-hipblaslt-sys` (unpublished): runtime-loaded bindings for the whole hipBLASLt C API in `hipblaslt.h`, 24 functions (handle, matrix layout, matmul descriptor and preference, algorithm heuristic, `hipblasLtMatmul`, matrix transform). `hipStream_t` is the `rockfish-hip-sys` type. Measured on one Windows laptop against Ollama's ROCm 7.1 `libhipblaslt.dll`: it exports exactly these 24 and all resolve (headers are hipBLASLt 1.2.2). NOT run on a GPU: no handle has been created. Linux sonames UNVERIFIED. The C++ extension API (`hipblaslt-ext.hpp`) is not bound.
- `vendor/hipblaslt`: 4 hipBLASLt headers and `hipblas-common.h` (from `projects/hipblas-common`) at `ROCm/rocm-libraries` tag `rocm-7.2.4`; `vendor/hip` gains `hip/library_types.h` (`hipDataType`) from `rocm-systems` at the pinned commit. All byte-identical to upstream blobs; `tools/verify-vendor.sh` checks all three sets.
- `tools/gen-bindings` takes a `hipblaslt` target (header parsed as C++, HIP and hipBLAS-side stand-ins for headers that are not vendored).

## 0.0.12

- New crate `rockfish-rocblas-sys` (unpublished): runtime-loaded rocBLAS bindings, 56 functions (handle, stream, pointer/atomics/math mode, version, vector/matrix copies, level 1 `s`/`d` scal axpy dot nrm2 asum copy swap iamax iamin, gemv, geam, and the GEMM family: `h`/`s`/`d` gemm with batched and strided-batched forms, `gemm_ex` and its batched forms). `hipStream_t` is the `rockfish-hip-sys` type. Measured on one Windows laptop against Ollama's ROCm 7.1 `rocblas.dll` (rocBLAS 5.1.1, headers are 5.2.0): all 56 symbols resolve and `rocblas_get_version_string` answers. NOT run on a GPU: no call that touches a device has been made, and that bundle ships no gfx1036 kernels (this laptop's iGPU). Linux sonames UNVERIFIED.
- `vendor/rocblas`: the 10 rocBLAS headers at `ROCm/rocm-libraries` tag `rocm-7.2.4`, byte-identical to the upstream blobs with licence and manifest; `tools/verify-vendor.sh` now checks both vendored sets (`--online` also compares against the forge).
- `tools/gen-bindings` takes a `rocblas` target (own include dir, stubs for CMake-generated headers, force-included HIP header, types reused from another `-sys` crate). Every generated table gains `unresolved()`, the bound names the loaded library does not export; the HIP and hipRTC output changed only by that addition.

## 0.0.11

- `rockfish-hip`: `PinnedBuffer<T>` (`hipHostMalloc`, derefs to `[T]`, freed on drop) and asynchronous copies `DeviceBuffer::copy_from_pinned_async` / `copy_to_pinned_async` (`hipMemcpyAsync`). Each returns a `PendingCopy` guard that borrows the buffers and the stream until `wait()` or drop synchronises; `mem::forget` on the guard is a documented hole. Measured on the Radeon 610M: a 4096-element round trip through pinned memory, including drop-as-wait, plus a refused cross-device stream; one device only, so cross-device behaviour is UNVERIFIED.

## 0.0.10

- New crate `rockfish-hiprtc` (unpublished): optional safe hipRTC wrapper. `hiprtc()` process-wide table, `Program` (new, name expressions, compile with options, log, code object, lowered names; destroyed on drop), `version()`, `Error` with a `Compile { log }` variant. UNVERIFIED end to end: the laptop has no hipRTC (`hiprtc.dll` not found, measured), so the compile path has never run; tested are the absent-library error, a missing entry point, NUL-byte refusal and log handling.

## 0.0.9

- `rockfish-hip`: `Module::from_code_object` (`hipModuleLoadData`), `Function` (borrows its module), `LaunchConfig`, `KernelArgs` (values and device buffers, borrowed until the call returns) and `unsafe Function::launch` (`hipModuleLaunchKernel`). Measured on the Radeon 610M: a garbage image is rejected with a named error. NOT measured: a successful kernel launch, because no GPU compiler is available on the laptop; that test runs when `ROCKFISH_TEST_CODE_OBJECT` names a code object and otherwise says it did not run.

## 0.0.8

- `rockfish-hip`: `Stream`, `Event` (record, synchronize, poll, elapsed), `DeviceBuffer<T: DeviceRepr>` (alloc, host/device copies, `fill_zero`, freed on drop), `DeviceRepr` for the primitive ints and floats. Optional feature `half` implements `DeviceRepr` for `half::f16`/`bf16` (`half` 2.7.1, as Fuel resolves). Synchronous copies only; async copies come later. `hip()` now warms the runtime up under a lock (see its docs for the measured hang it prevents). GPU assertions UNVERIFIED in CI; measured locally on the Radeon 610M.

## 0.0.7

- New crate `rockfish-hip` (unpublished), first slice: `Error` (load / API-with-name / misuse), process-wide `hip()` table like Baracuda's `driver()`, `runtime_version`, `device_count`, `Device` (name, memory, set current). GPU assertions are UNVERIFIED in CI; run locally on the Radeon 610M.
- `rockfish-hip-sys` now exports `ERROR_NAMES` (status code to name), emitted by `tools/gen-bindings`; fixed `rockfish-hip-sys` test imports that failed to compile on macOS.

## 0.0.6

- `docs/DESIGN-R5.md`: design of the safe `rockfish-hip` layer (error type, ownership, launch, tests). No code.

## 0.0.5

- New crates `rockfish-hip-sys` and `rockfish-hiprtc-sys` (unpublished): runtime-loaded HIP and hipRTC bindings generated by `tools/gen-bindings` from the vendored headers; a missing library or entry point is an error value. Measured on a Windows laptop: loads the driver-bundled `amdhip64_6.dll` and reports the Radeon 610M.

## 0.0.4

- Vendored the HIP public headers needed to generate bindings (`vendor/hip/`, from ROCm/rocm-systems rocm-7.2.4), each verified byte-for-byte against its upstream git blob; `THIRD-PARTY-NOTICES.md`, `tools/verify-vendor.sh`, CI job `vendor`.

## 0.0.3

- New crate `rockfish-core` (unpublished): `LibrarySpec` per-OS names, search order (`ROCKFISH_<NAME>_PATH`, `HIP_PATH`, `ROCM_PATH`, loader), `Library::open` and `Library::symbol` returning `LoadError` instead of panicking.

## 0.0.2

- Docs: `docs/DESIGN.md` (R3) and `docs/SPIKE-R3b-versions.md` (HIP binding differences across releases).

## 0.0.1

- Docs: `docs/SURVEY.md` (R2), the survey of existing ROCm/HIP crates with a Windows HIP runtime measurement. Skeleton crates stay unpublished (`publish = false`).
