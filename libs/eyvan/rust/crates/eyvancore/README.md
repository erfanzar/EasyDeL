# eyvancore

Optional native Rust accelerator (`abi3-py311`, PyO3 + maturin) for Eyvan's pure domain scheduler
(`eyvan.domain.scheduler.Scheduler` and `eyvan.domain.tpu_chips`).

The core `eyvan` wheel stays 100% pure-Python. When `eyvancore` is installed,
`eyvan.domain._fast_scheduler.FastScheduler` (used by `CoreSchedulingService`) transparently dispatches
scheduling snapshots across FFI once per scheduling pass with the GIL released (`py.detach`) and falls back
to pure-Python `Scheduler` whenever `eyvancore` is absent or a caller configures a non-default rounding mode.

## Build

```bash
cd libs/eyvan/rust/crates/eyvancore
maturin build --release        # wheel containing eyvancore/_native.abi3.so
# or build from the unified Cargo workspace root:
cd libs/eyvan/rust
cargo build --locked --release -p eyvancore --features extension-module
```

## Test

```bash
cd libs/eyvan/rust
cargo fmt --all --check
cargo clippy --locked -p eyvancore --no-default-features --all-targets -- -D warnings
cargo test --locked -p eyvancore --no-default-features

# With Python bindings linked:
export PYO3_PYTHON=$(which python)
cargo clippy --locked -p eyvancore --all-targets -- -D warnings
cargo test --locked -p eyvancore
```
