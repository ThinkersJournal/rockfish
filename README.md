# rockfish

Rust interface to AMD ROCm/HIP. The crate names `rockfish` and `rockfish-sys` are reserved on crates.io at 0.0.0 (no release yet). The workspace has a HIP runtime loader and safe layer, hipRTC, rocBLAS/hipBLASLt/MIOpen/rocFFT/rocSOLVER bindings, and a HIP C++ parser and emitter on Unpopped's contract. What was measured, on one Windows laptop, and what is UNVERIFIED (kernel launch, hipRTC compile, Linux, GPU GEMM) is in `ROADMAP.md`.

## Declined by name

The emitter never lowers NVIDIA-specific statements to hardware operations on AMD hardware: `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk` on an mbarrier, and `WgmmaWait`, a wait on a count of pending matrix-multiply operations; CireSnave's rulings of 2026-11-16. `Tcgen05Commit` is on the same list (CireSnave's mbarrier ruling, extended to it by the PM). Also declined by name (board 434 C; CireSnave, 2026-11-13): `AsyncWait`, `CopyAsync`, `AsyncCommit` and `Collective`, `CollectiveTuple`. These are not lowered to a hardware operation. Every kernel-layer kernel is refused with a typed `UnsupportedKernel` error, and a kernel containing one of these statements is refused by name.

Licensed under MIT or Apache-2.0, at your option.
