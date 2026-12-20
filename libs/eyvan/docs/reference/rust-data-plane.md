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
- **Internal control-plane contract (constant-time bearer auth; mounted by
  `create_app(..., gateway_internal_token=...)` or
  `EyvanSettings(gateway_internal_token=...)`):**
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

- **HTTP surface (17 endpoints under `/api/v1/tracking/*`):**
  `health`, `runs`, `runs/{run_id}`, `series`, `samples`, `histograms`, `episodes`,
  `episodes/curve`, `episodes/breakdown`, `rollouts`, `rollouts/{id}`,
  `completions`, `completions/stats`, `completions/{id}`, `tables`, `media`,
  and `blobs/{sha256}`.
- **Scalar reads:** `series` is for charts. For [raw metric pages](mcp.md#read-raw-metric-samples),
  `runs/{run_id}/samples` returns up to 100 rows for one key, in segment and line order.
  Check the segment revision before joining pages. Raw rows preserve rank, attempt and duplicate steps.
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
  binaries plus the optional `eyvancore` extension (`--features extension-module`),
  and executes all four Python-vs-Rust differential parity suites.
- **Release publishing (`.github/workflows/publish.yaml`):** on `eyvan-v*` tags,
  builds cross-platform archives in `eyvan-rust-binaries`:
  - `aarch64-apple-darwin`: `eyvan-gateway`, `eyvan-tracker`
  - `x86_64-unknown-linux-musl`: static `eyvan-gateway`, `eyvan-tracker`, `eyvan-native-worker`
  - `aarch64-unknown-linux-musl`: static `eyvan-gateway`, `eyvan-tracker`, `eyvan-native-worker`
  Then `eyvan-rust-release` verifies static musl linkage, merges and checks
  `SHA256SUMS.txt` plus `eyvan-rust-binaries-manifest.json`, attests build
  provenance, and attaches the verified bundle to the GitHub Release.

## Benchmark receipts and target budgets

Measured before/after receipts collected on `macOS arm64` (`Python 3.13.5`,
`rustc 1.93.0`, `cargo 1.93.0`) against the incremental Rust extraction targets
(see [scheduler-benchmarks.md](scheduler-benchmarks.md) and
[proofs.md](../proofs.md) for evidence rules — Linux/GCP VM hardware proofs and
24-hour production soak runs remain explicitly marked where pending):

| Component / workload | Baseline (pre-extraction) | Target budget | Verification harness | Measured receipt (`macOS arm64`, `Python 3.13.5`, `rustc 1.93.0`) |
|---|---|---|---|---|
| Local `eyvan-server` control plane (SQLite WAL + SQL filters + deferred OpenAPI) | `LocalJsonRepository`: `283.08 MiB` RSS (500w) / `546.91 MiB` (2,000w); commit p99 `237.00 ms` (500w) / `868.33 ms` (2,000w) | `<250 MB` RSS; `<15 ms` p99 commit; `0` DB writes/inference req | `scripts/benchmark_control_plane_memory.py` + `tests/test_phase1_storage_and_memory.py` | **500w:** RSS `158.34 MiB` (`-124.74 MiB`), `tracemalloc` peak `18.33 -> 1.36 MiB` (`13.5x`), commit p50 `2.46 ms` (`80.8x`) / p99 `6.16 ms` (`38.5x`). **2,000w:** RSS `169.14 MiB` (`-377.77 MiB`, `-69.1%`), `tracemalloc` peak `71.79 -> 1.36 MiB` (`52.8x`), commit p50 `2.44 ms` (`308.1x`) / p99 `5.46 ms` (`159.1x`); 5-phase tick p50 flat `9.91 -> 9.97 ms`; steady proxy `0` snapshot DB reads / `0` key opens / `0` DB writes; deferred OpenAPI saves `21.48 MiB` (`179.4 -> 214.8 MiB`) |
| `eyvan-gateway` (SSE proxy, `4096`-char prompts, `2.0 ms` stream hold, `2,000` reqs/level) | Python FastAPI proxy + 3 DB tx/req | `<35 MB` RSS (steady); low TTFT overhead; `0%` control-plane hot-path impact | `scripts/benchmark_inference_proxy.py` + `tests/test_rust_gateway_parity.py` | Stripped release binary `4.4 MB`; idle RSS `4.08 MB`. **`c=50`:** `2000/2000` ok (`0` err), `16,768.2 RPS`, TTFT p50 `0.510 ms` (`+0.309 ms` vs direct `0.201 ms`), p99 `3.249 ms` (`+2.065 ms`), peak RSS `9.34 MB`. **`c=250`:** `2000/2000` ok, `26,706.4 RPS`, TTFT p50 `4.622 ms` (`+1.962 ms` vs direct `2.660 ms`), p99 `10.408 ms` (`+4.942 ms`), peak RSS `24.41 MB`. **`c=1000`:** `2000/2000` ok, `24,155.3 RPS`, TTFT p50 `26.399 ms`, p99 `49.561 ms`, peak RSS `77.16 MB` (single-host loopback) |
| `eyvan-tracker` (50 runs / 1,070 segments / 10,000,000 scalars, 50 queries/endpoint) | Python tracker: `113.99 s` ingest (`87.7k scalars/s`); `list_runs` p99 `506.34 ms`; `series` p99 `1,501.17 ms`; `66.73 MiB` RSS | `<40 MB` RSS; `>=10x` ingest speedup; `>=5x` query p99 reduction | `scripts/benchmark_tracker.py` + `tests/test_rust_tracker_parity.py` | Stripped release binary `6.4 MB`; steady RSS `15.16 MiB`. Cold ingest `8.74 s` (`1,143.7k scalars/s`, `122.38 seg/s`, **`13.04x`**). **`list_runs`** p50/p99 `5.00 / 7.31 ms` (**`69.29x` p99**); **`run_detail`** `2.07 / 2.74 ms` (**`8.66x` p99**); **`series`** `2.25 / 3.42 ms` (**`438.42x` p99**); **`histograms`/`episodes`/`tables`/`media`** p99 `0.88 / 0.90 / 1.18 / 0.79 ms` (vs Python `3.12 / 3.20 / 2.00 / 1.89 ms`) |
| `eyvan-native-worker` (host execution daemon, 5-run cold-start + 100 health + 10 workload cycles) | ~200 MB Python/FastAPI daemon + wheel staging | `<20 MB` RSS; `<50 ms` cold start; single static binary bootstrap | `tests/test_rust_native_worker_parity.py` + GCP hardware proof | Stripped release binary `4.4 MB` (`4.19 MB` pre-hardening); cold start (spawn -> HTTP 200 `/healthz`) `22.39 ms` median (`19.49–93.54 ms`); idle RSS `3.64 MB` median (`3.62–3.66 MB`); post-load RSS `4.41 MB`. Static-musl Linux GCP VM hardware proof still pending |
| `eyvancore` (1k & 10k-cell `Scheduler.schedule` PyO3 accelerator + SQLite WAL reconcile split, 10 iters) | Pure-Python `Scheduler`: `10.75 ms` p99 (1k ord) / `131.81 ms` p99 (10k ord) / `145.81 ms` p99 (10k elastic 32w) | `<25 ms` p99 10k-cell schedule with exact Hypothesis parity | `scripts/benchmark_reconcile_split.py` + `tests/test_eyvancore_scheduler_parity.py` | Exact `==` parity verified every iteration. **1k pure domain:** ord `0.71 / 0.76 ms` p50/p99 (**`15.09x`**), elastic `0.73 / 0.75 ms` (**`15.19x`**). **10k pure domain:** ord `7.64 / 8.21 ms` (**`15.13x`**), elastic `8.19 / 8.41 ms` (**`14.13x`**). **SQLite WAL reconcile split (p50):** 1k Python sched `15.22 ms` (`23.62%` of `64.42 ms`) vs `eyvancore` `1.15 ms` (p99 `1.44 ms`, **`13.26x`**); 10k DB snapshot `578.08 ms`, conversion `148.04 ms`, Python sched `155.85 ms` (p99 `172.06 ms`, `18.17%` of `857.63 ms`) vs `eyvancore` `11.03 ms` (p99 `12.47 ms`, `1.58%` of `697.66 ms`, **`14.13x`**), commit `4.69 ms` |

> [!NOTE]
> The receipts above were captured locally on `macOS arm64` (`Python 3.13.5`,
> `rustc 1.93.0`) under synthetic loopback workloads. Static-musl Linux GCP VM
> bootstrap qualification for `eyvan-native-worker` and 24-hour flat-RSS soak
> verification remain tracked in [../roadmap.md](../roadmap.md).

See [../roadmap.md](../roadmap.md) for overall qualification status across
control-plane, data-plane, release integrity, and hardware proof milestones.
