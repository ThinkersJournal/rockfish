# Rockfish lane HANDOFF (rewritten 2026-12-17; current state only)

You own **Rockfish**: ROCm/HIP Rust interface, Baracuda's caliber. Repo ThinkersJournal/rockfish. Primary checkout `C:\Projects\rockfish` stays on `main`, ff to `origin/main`; branches in `C:\Projects\rockfish-wt-<topic>`.
CireSnave, verbatim: *"We need a lane for building our own ROCm crate of the same caliber as Baracuda is for CUDA."*; *"HIP C++ should be owned by Rockfish and Rockfish should write the parser and emitter for that."*

## TASKS held
- pm-kernels [TASK] rockfish-audit-rows (2026-12-17): rows 1-5 done on branch `lane/audit-rows` (worktree `../rockfish-wt-audit`); row 6 cleanup done. Next: PR, then `[READY]` to pm-assist cc pm-kernels (one PR a day). Stay out of 2026-12-18 11:00Z-12:30Z.
- Blocked, named: device rows (R5-H, R6-A3, R7-D15-H, R7-D22 device half, R8) on board 467 (AntSpawn runner registration) and which OS the rig is booted into; R7-D01..D13 on boards 434 C/453/506 A/519 B rulings; first release on the PM publish decision.
- Later rows: `__builtin_assume` and `__builtin_amdgcn_sched_barrier` lowering (sched_barrier needs the patents lane's read first), HIP spellings of the 22 libm members.
- Ask held by pm-kernels: require the `regen` and `portfolio` checks in protection (done by the PM: 10 contexts).

## State
- Everything lowered is UNMEASURED on a device. Measured only: Windows laptop, amdhip64_6.dll (HIP 6.4.50501), gfx1036.
- Patent numbers and readings live only in `C:/Projects/patent-records/rockfish/` (originals in `orig/`); never in the repo.
- Rule: at every unpopped take set rockfish-hip-emit and -hip-parse versions to the unpopped version taken; other crates stay on the workspace number (pm-assist stamps). `## Unreleased` CHANGELOG entry in each PR.
- Rule: hand-written code names generated enum typedefs, never c_int/c_uint; generated.rs regenerated on Linux (WSL `wsl -d Ubuntu-24.04`).
- WALL RULE: Synapse/PRs/ROADMAP/HANDOFF carry DECISIONS only; ISA facts only in docs/AMD-ISA-DERIVED-LAYOUTS.md.
- Board 519 B: Tile* text carries "lifted by CireSnave 2026-11-26 (board 519 B) as his risk call; not a clearance; no attorney; the Intel/NVIDIA tile-instruction method and medium claims remain NEEDS MORE as read".
- Stray non-git dirs `../rockfish-wt-mech`, `../rockfish-wt-design-r7`: ask before deleting.

## Rules that bite
Never `gh auth switch`. Pin `--model sonnet`. bindgen needs `LIBCLANG_PATH=/c/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/Llvm/x64/bin`; `REQUIRE_CLANG=1`. Builds via `python C:/Projects/tools/build-slot.py -- cargo ...`. `cargo fmt --all` before commit. Never `git checkout <file>` to undo a mutant with uncommitted work. Synapse: `send` takes `to`,`body`; ack every id. Commit trailers: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`, `Claude-Session: <url>`; PR bodies end `— lane: rockfish`, Claude Code line, session URL.
