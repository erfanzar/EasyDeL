# Writing an Eyvan capacity provider

A provider is one driver, one capability entry, and a transport - with no edit
to the scheduler, the planner, or the durable model. If you find yourself
reaching into `eyvan.server` or copying a driver to make your provider work,
that is a bug in this contract: open an issue rather than forking.

`aws-ec2` is the worked example to read, because it was written after this
contract existed: one driver, one capability entry, one transport, and two
real ownership bugs in it were found by the conformance suite rather than its
own tests.

## 1. The shape

```text
eyvan_acme_provider/
├── __init__.py        # driver + capability entry + transport registration
└── pyproject.toml     # entry point registering the package with eyvan
```

The driver implements the provider interface the capacity layer calls
(request capacity, describe, delete, reconcile); the capability entry tells
the core what your backend can do; the transport is how your cloud is
reached. Nothing else. The core never learns your cloud's name.

## 2. Turning it on

Install the package into the environment that creates the capacity driver.
Publish a named entry point in the `eyvan.capacity_providers` group, then
explicitly allow its entry-point name in `EYVAN_CAPACITY_PROVIDER_PLUGINS`
(comma-separated). Discovery is **off by default**: installing a distribution
or selecting a backend alone does not authorize importing its plugin code.
`*` trusts every advertised plugin and should not be used where dependencies
are not equally trusted. Plugin code runs inside the host process, not a sandbox.

Select an advertised backend with `EYVAN_CAPACITY_BACKEND` or the fleet's
capacity-backend configuration. Pools appear in `eyvan capacity list` once
quota/fleet state says they exist. Import failures, missing allowed plugins,
invalid contracts and backend-name collisions are reported; plugins cannot
silently replace built-in backends.

## 3. The version contract

The extension ABI is **1.0**, declared by
`CAPACITY_PROVIDER_ABI_VERSION` in `eyvan/capacity/drivers/registry.py`.
The entry point resolves to an object satisfying `CapacityProviderPlugin`
(in `eyvan/capacity/drivers/base.py`), which may simply be a module with:

- `abi_version`: a `"MAJOR.MINOR"` string;
- `backend_names`: the backend names the plugin serves;
- `create(name, *, state, settings)`: a factory returning a `CapacityDriver`.

No base-class inheritance is required. Keep the ABI declaration importable
without importing Eyvan; import driver dependencies inside `create` where
necessary. A different major version or a newer minor version is refused,
not silently adapted. An older minor within the same major is accepted.
`validate_provider_plugin` in the registry exposes the same contract gate
used by discovery. Changes that withdraw guarantees or change signatures
require a major ABI change; additive guarantees require a minor change.

The ABI version is **not** the provider distribution's release version, and
this interface does not guarantee automatic persistence of a provider package
version on every cell or workload. Record package/build identity explicitly
in qualification receipts: a proof run against provider X vN says nothing
about vN+1. Discovery/version-policy regressions live in
`tests/test_provider_abi.py`; behavioral qualification lives in
`tests/test_provider_abi_conformance.py` and the per-provider ABI suites.
Keep these checks green per release; they do not replace real-provider
ownership, fencing and cleanup validation.

## 4. What Eyvan guarantees to you

- The scheduler, the capacity planner, and the durable model will not name
  your provider or special-case it - enforced by
  `tests/test_provider_boundary.py`.
- Your driver decides machine-level truth (exists? booting? gone?) and the
  core trusts your answers, including "unavailable/inconclusive" - ambiguity
  is surfaced, never converted into a prettier verdict.
- Planning uses the in-tree backend capability table. ABI 1.0 plugins cannot
  register capability declarations; an unknown backend is limited to
  single-machine cells.

## 5. What you guarantee back

- Every machine you create is trackable to a cell: if you created it, the
  plane can name and reap it. Ownership bugs are the worst kind - the
  conformance suite exists to catch them.
- Refusals carry their reason. The renderer prints your diagnostic verbatim
  under `blocked … the plane is retrying`; a bare failure code helps nobody.
- Deletion is best-effort-and-reported: an uncertain delete result is
  retryable state, never success (see [artifact-safety](artifact-safety.md)
  for the same rule on the object side).

## Capability entries

`BackendCapabilities` and `_BACKEND_CAPABILITIES` live in
`eyvan/capacity/drivers/base.py`. The in-tree table defines planning limits,
including whether one cell may span several machines and its worker ceiling.
ABI 1.0 exposes no plugin capability field. Multi-worker atomic planning needs
an in-tree capability entry and a pool factory that supports the shape;
a plugin declaration alone cannot enable it.

## Slurm: opt-in site adapter (offline only)

`eyvan.capacity.drivers.slurm` provides a single-node allocation state machine,
**not a qualified Slurm integration**. It ships no transport, site credentials,
bootstrap script, default registration or new settings. A trusted site must
provide `SlurmSite` and an exact `SlurmProfile` in operator-controlled code.
For example, with an approved `site_adapter`, `state` and `settings`:

```python
from eyvan.capacity.drivers.registry import CapacityBackendRegistry
from eyvan.capacity.drivers.slurm import SlurmPlugin, SlurmProfile

profile = SlurmProfile(
    site="lab", profile="worker-v1", cluster="test", account="research",
    partition="gpu", qos="normal", node_count=1, gpu_count=8,
    accelerator_type="a3-highgpu-8g", time_limit_minutes=60,
)
plugin = SlurmPlugin(profile, site_adapter)
registry = CapacityBackendRegistry()
registry.register("slurm", plugin.create)
driver = registry.create("slurm", state=state, settings=settings)
```

This example registers only in that registry. Alternatively the site's
allowlisted ABI 1.0 entry point can resolve to the configured plugin instance.
Use `provider` and `capacity_backend` **slurm**, executor **eyvan-native**,
capacity class **on-demand**, and top-level `accelerator_type`. Supply the
other nine profile fields together in `provider_options` (or `provider_config`,
not both). The example shape is a catalog description, not a claim about a
site's inventory. One worker, one node and the exact positive GPU count for
that shape are required. The site must validate the mapping to physical GPUs,
authorize account/partition/QoS and enforce the approved positive wall time.
No caller scripts, arbitrary scheduler flags, multi-node jobs, arrays, automatic
requeue, checkpointing or workload execution transport are provided.

### Site contract and recovery

- Use one durable, shared, fenced fleet store across restarts. A fresh request
  records a unique ownership ID, cell, provider generation and immutable profile
  **before** the only submit attempt. The site must durably bind this identity
  to at most one allocation and return its stable opaque job ID. Never derive
  ownership from the numeric ID, a name or an untrusted label.
- Bound every call, including lookups. Report ambiguity as `None` or
  `TimeoutError`; return only independently verified `SlurmJob` evidence matching
  the entire request, including the actual allocation. `lookup` must resolve
  by ownership even without a returned job ID, reject duplicates, and cover
  terminal history. A lost submit reply, crash before dispatch, empty queue
  or expired accounting record does **not** authorize a second submit or prove
  cleanup. Unresolvable intents require site investigation, not a blind retry.
- Map scheduling to `SCHEDULED`, allocation to `RUNNING`, and irreversible
  completion, cancellation, failure, time limit and preemption to their respective
  terminal states. A running allocation alone does not establish health. Only
  set `verified_worker_endpoint` after verifying the native worker's identity,
  readiness, allocation binding and trusted network destination on each report
  (HTTP(S) host and explicit port, no credentials or paths). No endpoint is
  recovered from a previous observation.
- Drain suppresses readiness without cancelling. Release records `DELETING`
  before lookup. After fresh evidence and a lease/record check, `cancel` must
  atomically condition on **both** the request ownership and job ID, be safe to
  repeat, and distinguish acknowledgement from terminal confirmation. If the
  site cannot enforce that condition, do not enable this adapter. Retry release
  or reconcile under the current fence after restart; only matching terminal
  evidence permits removal. Finish release before applying a newer generation.

### Qualification still required

`tests/test_slurm_driver.py` exercises deterministic fakes only. Before claiming
support, obtain site approval and a bounded disposable allocation budget. Run
the provider conformance suite and record the exact driver, adapter, profile
and site versions. Verify queue/accounting visibility, isolation and actual GPU
and time limits; prove worker authentication and reachability. Exercise lost
replies, restarts, stale fences, ID reuse, preemption, timeout and cancellation
races. Independently confirm terminal accounting and zero residual allocations
or workers, and retain redacted evidence with the candidate receipt.

## Qualification

Host and disposable-PostgreSQL suites exercise the core with fake providers;
your provider qualifies through the conformance suite plus a recorded spend
on real infrastructure. A provider claim without an immutable
exact-candidate receipt is not a claim - see [proofs](proofs.md).
