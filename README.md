# drivers

Driver crates for **reemplazo** (from-scratch Rust OS, 2007 MacBook2,1): one crate per driver,
`no_std`, `x86_64-unknown-none`-clean, workspace-shared.

- **x86-64-v1 baseline (AGENTS.md ISA rule):** Core2 Duo T7400, SSSE3 ceiling, no SSE4+/POPCNT/AVX.
  **Never `-C target-cpu=native`** — pinned `-C target-cpu=x86-64` for the kernel target.
- **`unsafe` needs a concrete `// SAFETY:` comment** (invariant named); fail-closed refusals only.
- Gates: `cargo test` green · `cargo fmt --check` clean · kernel consumption per `reemplazo#24`.
