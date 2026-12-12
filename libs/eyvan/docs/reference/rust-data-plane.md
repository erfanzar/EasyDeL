# Rust data-plane architecture and deployment

Eyvan keeps its policy, authentication, workflow, tenancy, cloud-driver, and SDK
control plane in Python (see [control-plane-architecture.md](control-plane-architecture.md))
while extracting latency-, streaming-, and footprint-sensitive data-plane paths
into standalone Rust binaries inside `libs/eyvan/rust/` (plus an optional PyO3
scheduler accelerator).

This split preserves:

- the self-contained `libs/eyvan` subtree layout;
- a pure-Python core `eyvan` wheel (`uv_build`) that installs and runs cleanly
  without a Rust toolchain;
- monorepo import-layering boundaries (`lint-imports`); and
- transparent Python fallbacks for every Rust component when binaries are absent.

## Rust workspace layout

All Rust crates live in one Cargo workspace under `libs/eyvan/rust/`:

```text
libs/eyvan/rust/
  Cargo.toml                  # workspace resolver = "2", edition = "2021"
  Cargo.lock                  # pinned dependency graph (`--locked` in CI & Docker)
  crates/
    eyvan-gateway/            # managed-inference HTTP/SSE reverse proxy binary
    eyvan-tracker/            # experiment tracking SQLite-WAL + segment server binary
    eyvan-native-worker/      # static Linux host execution daemon binary
    eyvancore/                # optional PyO3 (abi3-py311) Scheduler accelerator crate
```

Release binaries use `rustls` TLS (no host OpenSSL linkage), LTO, single codegen
unit, and symbol stripping. No new environment-variable knobs are introduced:
runtime switches flow through explicit CLI flags, Helm values, or configuration
objects while honoring existing documented variables such as
`EYVAN_TRACKER_TOKEN` and `EYVAN_CELL_STAGE_SOURCES`.

## Wire contracts

Each Rust binary implements the exact HTTP and on-disk contract of its Python
counterpart so callers, proxies, and control-plane controllers require no
protocol fork.

### 1. `eyvan-gateway` (managed inference data plane)

- **External data-plane routes (12 endpoints):**
  - `GET /inference/v1/models` and `GET /inference/{deployment_ref}/v1/models`
  - `POST /inference/v1/{chat/completions,completions,responses,messages,messages/count_tokens}`
  - `POST /inference/{deployment_ref}/v1/{chat/completions,completions,responses,messages,messages/count_tokens}`
  - Operational endpoints: `GET /healthz`, `GET /metrics` (Prometheus exposition)
- **Internal control-plane contract (constant-time bearer auth):**
  - `GET /api/v1/internal/gateway/snapshot?since_revision=N` — routable
    deployments, key verifiers, `RouterPolicy`, and replica telemetry snapshots.
  - `POST /api/v1/internal/gateway/deployments/{id}/wake` — scale-from-zero
    activation hold.
  - `POST /api/v1/internal/gateway/activity` — batched activity and EWMA
    telemetry flush (removing per-request write transactions from the hot path).
- **Routing and safety parity:** exact canonical prefix extraction (OpenAI and
  Anthropic schemas), chained 64-bit BLAKE2b chunk hashing (`MAX_PREFIX_CHUNKS = 512`),
  bounded LRU+TTL `PrefixLocalityIndex` with immediate eviction on draining or
  terminated replicas and deployment deletion, deterministic `rank_replicas`
  scoring, anti-SSRF pinned-IP upstream dialing, and pre-first-token SSE failover.

### 2. `eyvan-tracker` (experiment tracking daemon)

- **HTTP surface (15 endpoints under `/api/v1/tracking/*`):**
  `health`, `runs`, `runs/{run_id}`, `series`, `histograms`, `episodes`,
  `episodes/curve`, `episodes/breakdown`, `rollouts`, `rollouts/{id}`,
  `completions`, `completions/stats`, `completions/{id}`, `tables`, `media`,
  and `blobs/{sha256}`.
- **Auth and response headers:** constant-time bearer auth via
  `EYVAN_TRACKER_TOKEN`, gzip response compression, credential-free error
  redaction, and exact `X-Eyvan-Run-Visibility`, `X-Eyvan-Run-Owner`, and
  `X-Eyvan-Workload-Id` middleware headers.
- **Storage and CLI parity:** reads identical gzipped JSONL segments
  (`<org>/<project>/<run>/<stream>/<attempt>-<rank>-<writer>-<seq>.jsonl.gz`)
  with bounded decompression limits, indexes into a disposable SQLite WAL
  database with pooled read-only connections, and accepts the same CLI flags
  (`--store`, `--db`, `--host`, `--port`, `--scan-interval`) and local
  `~/.eyvan/tracker/record.json` supervision contract as `eyvan.track.tracker`.

### 3. `eyvan-native-worker` (static Linux host daemon)

- **HTTP surface (15 endpoints matching [worker-runtime.md](worker-runtime.md)):**
  - `GET /healthz`, `GET /api/v1/health`, `GET /api/v1/build`
  - `POST /api/v1/cells/{cell_id}/stage-actions`
  - `POST /api/v1/workloads`, `GET /api/v1/workloads/{remote_id}`
  - `POST /api/v1/workloads/{remote_id}/{stop,retire,checkpoint,reclaim-notice,exec}`
  - `GET /api/v1/workloads/{remote_id}/{checkpoint-uri,logs,log-page,process-status}`
- **Security and execution invariants:** constant-time bearer auth, stale-mutation
  `409` fencing, `EYVAN_CELL_STAGE_SOURCES` default-empty refuse-all allowlist,
  disk read-back size + SHA-256 verification with quarantine on mismatch,
  `LocalProcessExecutor` (process-group teardown with zero orphans),
  `SystemdTransientServiceExecutor` (`systemd-run`, `systemctl`, `journalctl -o json`
  resumable cursors), GCP metadata-server preemption watcher requiring
  `Metadata-Flavor: Google`, and a minimal stdlib-only Python shim invoked
  solely for `cloudpickle` callable workloads.

### 4. `eyvancore` (optional PyO3 scheduler accelerator)

- **Contract:** optional `abi3-py311` native extension accelerating the pure
  domain `Scheduler` core with exact fixed-point decimal accounting, atomic
  gang preemption, elastic packing, deterministic sort keys, and GIL release.
- **Pure-Rust buildability:** compiles and tests cleanly with
  `cargo test --locked -p eyvancore --no-default-features` without linking
  `libpython`.

## Fallback guarantees and health checks

Every Rust component has an explicit, tested pure-Python fallback so source
checkouts, pure-Python wheel installs, and unsupported host architectures keep
working without degradation in correctness:

| Component | Native Rust runtime | Pure-Python fallback | Fallback trigger |
|---|---|---|---|
| `eyvan-gateway` | `eyvan-gateway` binary | `InferenceRouterRuntime` inside `eyvan-server` | Binary absent on PATH / local target dir |
| `eyvan-tracker` | `eyvan-tracker` binary | `python -m eyvan.track.tracker` | Binary absent or `tracker.runtime=python` in Helm |
| `eyvan-native-worker` | static `eyvan-native-worker` binary | Python `eyvan-native-worker` console entrypoint | Binary absent or wheel-staging bootstrap mode |
| `eyvancore` | PyO3 `eyvancore` extension | `eyvan.domain.scheduler.Scheduler` | Extension wheel not installed |

Run `eyvan doctor` (or `eyvan doctor --json`) to inspect all four components
before starting or debugging a plane:

```bash
eyvan doctor
eyvan doctor --json
```

The four binary checks (`binary-eyvan-gateway`, `binary-eyvan-tracker`,
`binary-eyvan-native-worker`, and `accelerator-eyvancore`) run locally before
control-plane reachability checks and verify:

1. **Availability and binary format:** distinguishes compiled ELF/Mach-O/PE Rust
   binaries from `#!` Python console-script wrappers sharing the same name.
2. **Executable permissions:** warns with an exact `chmod +x` remedy if a native
   binary is staged on disk without execute permissions.
3. **CLI health and build identity:** executes `--version` (failing on broken or
   wrong-architecture binaries) and supports comparing live `/api/v1/build`
   metadata against the local binary to surface version skew.
4. **Fallback mode reporting:** reports `pass` with explicit `fallback:` detail
   when pure-Python fallback is active, and fails loudly only when an installed
   binary or `eyvancore` extension is broken.

## Deployment and container packaging

### Multi-stage Rust + Python Docker builds

[Dockerfile.rust-dataplane](../../Dockerfile.rust-dataplane) uses `libs/eyvan`
as its build context and compiles all three binaries in a locked
`rust:1.93-slim-bookworm` builder stage (`cargo build --release --locked`,
matching the Debian bookworm glibc baseline of the runtime stages) before
copying them into four hardened non-root (`USER 65532:65532`) runtime targets:

```bash
# Minimal standalone Rust data-plane images:
docker buildx build -f Dockerfile.rust-dataplane --target gateway .
docker buildx build -f Dockerfile.rust-dataplane --target tracker .
docker buildx build -f Dockerfile.rust-dataplane --target native-worker .

# Combined Python control-plane + React dashboard + bundled Rust binaries:
docker buildx build -f Dockerfile.rust-dataplane --target control-plane-dataplane .
```

### OCI release-lock promotion workflow

The immutable OCI release gate in [oci/README.md](../../oci/README.md) pins
`Dockerfile`, `Dockerfile.agent`, and `Dockerfile.worker` against
`oci/release-lock.json` via `scripts/verify_eyvan_oci_release.py validate-policy`.
Until the Rust base image is promoted into the canonical lock, those three
locked Dockerfiles remain unchanged and `Dockerfile.rust-dataplane` carries the
multi-stage Rust build.

To promote the Rust builder stage into the immutable OCI release lane:

1. Resolve the exact multi-platform index digest and `linux/amd64` leaf manifest
   digest for the pinned `rust:1.93-slim-bookworm` base image from a trusted
   registry and record both in `oci/release-lock.json` under `baseImages`
   (canonical sorted compact JSON with one trailing newline).
2. Add the locked Rust base-image build argument to the target roles in
   `oci/release-lock.json` and extend `scripts/verify_eyvan_oci_release.py` to
   require it in `_validate_release_lock` and `_validate_dockerfile`.
3. Update `Dockerfile` (and `Dockerfile.worker` / `Dockerfile.agent` as needed)
   to reference the locked base-image build argument via
   `FROM --platform=$TARGETPLATFORM ${...}` with no default value.
4. Re-run `python3 scripts/verify_eyvan_oci_release.py validate-policy --lock oci/release-lock.json --allowlist oci/high-critical-allowlist.json --repository-root .`
   and the full `test_oci_release.py` and `test_docker_build_context.py` suites
   before running the reviewer-gated OCI release workflow.

### Helm chart deployment

The [Eyvan Helm chart](../../deploy/helm/eyvan/README.md) keeps `gateway.enabled`
and `tracker.enabled` disabled by default so existing control-plane-only
releases keep an identical manifest set.

- **Inference gateway (`gateway.enabled=true`):** deploys `eyvan-gateway`
  (`Deployment`, `Service`, optional `PodDisruptionBudget`, optional
  `autoscaling/v2` `HorizontalPodAutoscaler`, and optional `networking.k8s.io/v1`
  `Ingress` routing `/inference` with `pathType: Prefix`). Pods run non-root
  with a read-only root filesystem, carry the configured
  `networkPolicy.apiClientLabel` label to call `/api/v1/internal/gateway/*` on
  `eyvan-control-plane`, and mount their shared auth secret read-only at
  `/var/run/eyvan/gateway/internal-auth`.
- **Experiment tracker (`tracker.enabled=true`):** deploys `eyvan-tracker` with
  a disposable `emptyDir` SQLite WAL volume at `/var/lib/eyvan/tracker` and
  requires a non-empty `tracker.storeUri`. Set `tracker.runtime=rust` (default,
  entrypoint from `tracker.binary`) or `tracker.runtime=python` (fallback to
  `python -m eyvan.track.tracker`).

### CI and cross-platform release artifacts

- **Workspace CI (`.github/workflows/workspace-ci.yaml`, job `eyvan-rust`):**
  triggered on `libs/eyvan/rust/**`; runs `cargo fmt --all --check`,
  `cargo clippy --locked --workspace --all-targets -- -D warnings`,
  `cargo clippy --locked -p eyvancore --no-default-features --all-targets -- -D warnings`,
  `cargo test --locked --workspace`,
  `cargo test --locked -p eyvancore --no-default-features`, builds the release
  binaries, and executes the Python-vs-Rust differential parity suites.
- **Release publishing (`.github/workflows/publish.yaml`):** on `eyvan-v*` tags,
  builds cross-platform archives in `eyvan-rust-binaries`:
  - `aarch64-apple-darwin`: `eyvan-gateway`, `eyvan-tracker`
  - `x86_64-unknown-linux-musl`: static `eyvan-gateway`, `eyvan-tracker`, `eyvan-native-worker`
  - `aarch64-unknown-linux-musl`: static `eyvan-gateway`, `eyvan-tracker`, `eyvan-native-worker`
  Then `eyvan-rust-release` verifies static musl linkage, merges and checks
  `SHA256SUMS.txt` plus `eyvan-rust-binaries-manifest.json`, attests build
  provenance, and attaches the verified bundle to the GitHub Release.

## Benchmark receipts and target budgets

Before/after performance targets from the incremental Rust extraction roadmap
and their verification status (see [scheduler-benchmarks.md](scheduler-benchmarks.md)
and [proofs.md](../proofs.md) for evidence rules — unmeasured rows remain
explicitly marked until integration and hardware runs record raw artifacts):

| Component / workload | Baseline (pre-extraction) | Target budget | Verification harness | Measured receipt |
|---|---|---|---|---|
| Local `eyvan-server` control plane (SQLite WAL + SQL filters) | ~1.15 GB RSS under local load; >1,000 ms p99 JSON commit | <250 MB RSS; <15 ms p99 commit; 0 DB writes/inference req | `scripts/benchmark_control_plane_memory.py` | Pending merged Phase 1+6 integration run |
| `eyvan-gateway` (1,000 concurrent mock SSE streams) | Python FastAPI proxy + 3 DB tx/req | <35 MB RSS; <2 ms p99 proxy overhead; 0% control-plane impact | `scripts/benchmark_inference_proxy.py` + `tests/test_rust_gateway_parity.py` | Pending merged Phase 2+6 integration run |
| `eyvan-tracker` (50 runs / 10M scalar segments) | Python tracker + per-request `sqlite3.connect()` | <40 MB RSS; >=10x ingest speedup; >=5x query p99 reduction | `scripts/benchmark_tracker.py` + `tests/test_rust_tracker_parity.py` | Pending merged Phase 3+6 integration run |
| `eyvan-native-worker` (static Linux VM host daemon) | ~200 MB Python/FastAPI daemon + wheel staging | <20 MB RSS; <50 ms cold start; single static binary bootstrap | `tests/test_rust_native_worker_parity.py` + hardware proof | Pending merged Phase 4+6 and GCP hardware proof |
| `eyvancore` (10k-cell `Scheduler.schedule` PyO3 gate) | 750–900 ms p99 pure-Python schedule | <25 ms p99 schedule with exact Hypothesis parity | `scripts/benchmark_reconcile_split.py` + `tests/test_eyvancore_scheduler_parity.py` | Pending merged Phase 5+6 integration run |

See [../roadmap.md](../roadmap.md) for overall qualification status across
control-plane, data-plane, release integrity, and hardware proof milestones.
