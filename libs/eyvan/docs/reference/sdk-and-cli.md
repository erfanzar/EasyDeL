# Eyvan SDK & CLI Reference - Partial Working Draft

> **Status: partial working draft.** This page is intentionally incomplete and
> does not claim exhaustive symbol, option, default, or behavior coverage. Use
> the installed package/source and the relevant implementation and tests under
> `eyvan/sdk/`, `eyvan/__init__.py`, and `eyvan/config.py` as the source of
> truth. The notes below are a concise, source-backed orientation rather than a
> complete SDK or CLI specification.

## Table of Contents

1. [Public API (`import eyvan`)](#1-public-api-import-eyvan)
2. [Configuration objects: `TpuConfig`, `GpuConfig`, `CpuConfig`](#2-configuration-objects)
3. [`execute` / `init` contracts](#3-execute--init-contracts)
4. [`EyvanJob` handle lifecycle](#4-eyvanjob-handle-lifecycle)
5. [Error taxonomy](#5-error-taxonomy)
6. [Client architecture (`eyvan.sdk.client`)](#6-client-architecture-eyvansdkclient)
   - [Endpoint resolution](#61-endpoint-resolution)
   - [Transport](#62-transport)
   - [Retry policy](#63-retry-policy)
   - [Idempotency](#64-idempotency)
   - [Requests & types](#65-requests--types)
   - [Identity](#66-identity)
   - [Sync & async clients](#67-sync--async-clients)
   - [Jobs & callable submission](#68-jobs--callable-submission)
7. [Supporting SDK modules](#7-supporting-sdk-modules)
8. [CLI reference (`eyvan ...`)](#8-cli-reference)
9. [Appendix: shared CLI helpers](#9-appendix-shared-cli-helpers)
10. [Cross-cutting HTTP behavior](#10-cross-cutting-http-behavior)
   - [Authentication](#101-authentication)
   - [Errors and retries](#102-errors-and-retries)
   - [Idempotency](#103-idempotency)
   - [SSE helpers](#104-sse-helpers)
   - [Compatibility](#105-compatibility)

---

## 1. Public API (`import eyvan`)

_(partial; consult `eyvan/__init__.py` and its tests for the currently exported
surface.)_

## 2. Configuration objects

_(partial; configuration class fields and defaults are defined by source, not
this page.)_

## 3. `execute` / `init` contracts

To run a script in an existing team project, use a context without a default
fleet. `--dry-run` checks capacity and estimated cost only. It doesn't upload a
workspace, validate the script, submit work or reserve hardware.

```bash
eyvan run --tpu v6e-8 --zone us-east5-a --spot --dry-run -- python train.py
eyvan run --tpu v6e-8 --zone us-east5-a --spot --workspace . --no-wait -- python train.py
```

Use `--workspace .` only from a reviewed, credential-free directory. Omit it
if the worker already has the script. `--duration-s` sets the estimate (default
3,600 seconds); it is not a deadline. The second command rechecks capacity,
prints a receipt and returns without waiting. Keep the workload ID. To constrain
the search to a declared fleet, use `research/v6e-8` instead of `--tpu v6e-8`.
An active CLI fleet requires an explicit fleet selection for `--spot`.

For Python use a callable-enabled project, the same Python minor version as the
worker, and an account with the necessary resource allowances. Serialization
and workspace handling stay in the SDK.

```python
import eyvan

eyvan.init()

@eyvan.execute(tpu="v6e-8", zone="us-east5-a", spot=True)
def train():
    return "running on the requested TPU"

job = train.submit()
print(job.id)
```

Equivalent forms: `@eyvan.execute("v6e-8", zone="us-east5-a", capacity_class="spot")`
or `@eyvan.execute(eyvan.TpuConfig(type="v6e-8", zone="us-east5-a", capacity_class=eyvan.CapacityClass.SPOT))`.
With an exact zone the class must be explicit. A named fleet constrains lookup;
it never authorizes adding a pool. No exact zone? Existing selection rules apply.

REST clients can `POST /api/v1/capacity/resolve` with `org_id`, `project_id`
and `capacity` (e.g. `{"accelerator_type":"v6e-8","zone":"us-east5-a","capacity_class":"spot"}`).
For `reuse` or `would_create`, pass the original `capacity` and the response's
`fingerprint` as `capacity_fingerprint` on the existing submission route, with
an `Idempotency-Key`. Don't use the resolved fleet as a new input to the
original intent. `blocked` includes reasons, not a reservation. On conflict,
check for an earlier submission before reviewing a fresh preview. See the
[operator prerequisites](../operate.md#automatic-spot-tpu-capacity).

## 4. `EyvanJob` handle lifecycle

_(partial.)

## 5. Error taxonomy

_(partial; the transport behavior below is the most stable cross-cutting part.)

## 6. Client architecture (`eyvan.sdk.client`)

_(partial; module and class details remain source-defined.)_

### 6.1 Endpoint resolution

`ControlPlaneEndpoint` accepts an absolute `http` or `https` URL, removes a
trailing slash, and rejects credentials, queries, fragments, and invalid ports.
The default control-plane URL is `http://127.0.0.1:8080`.

### 6.2 Transport

The sync and async transports use HTTPX. They attach the SDK client-version
header and resolved identity headers, expose checked requests that raise on
failure, and translate transport-level HTTPX failures into
`EyvanUnavailableError`. Explicitly injected HTTPX clients are not owned by the
transport.

### 6.3 Retry policy

Mutation retries are bounded by `RetryPolicy` (default `max_attempts=3`). The
retryable statuses are 429, 502, 503, and 504; a 503 without `Retry-After` is
not retried by the default policy. Retry delays honor numeric or HTTP-date
`Retry-After` values (capped by policy) and otherwise use capped exponential
backoff. Callers should still avoid retrying non-idempotent operations without a
stable key.

### 6.4 Idempotency

`IdempotencyKeyFactory` preserves a caller-supplied non-empty key. Otherwise it
creates a fresh key in the form `<prefix>[-<operation>]-<uuid>`. Transport
mutation retries reuse the same generated or supplied `Idempotency-Key` on
all attempts; this is what prevents a transient retry from becoming a second
mutation where the server supports idempotency.

### 6.5 Requests & types

_(partial; request and response types are defined in
`eyvan/sdk/client/requests.py` and `types.py`.)_

### 6.6 Identity

`ClientIdentity` emits either `Authorization: Bearer <token>` (which takes
precedence) or development headers: `X-Eyvan-User`, `X-Eyvan-Roles`, and
optional `X-Eyvan-Org`/`X-Eyvan-Project`. Loopback resolution can synthesize a
local subject and load the owner-only credential from
`~/.eyvan/local-development-credential`, sending it as
`X-Eyvan-Local-Credential`.

### 6.7 Sync & async clients

_(partial; see `sync.py` and `async_client.py` for constructors and lifecycle.)_

### 6.8 Jobs & callable submission

_(partial; see `jobs.py`, `callables.py`, and the workload command modules.)_

## 7. Supporting SDK modules

_(partial.)

## 8. CLI reference

### Connect an MCP client

On a team plane, sign in with `eyvan login` first. Check the CLI identity and
preview the redacted entry before writing client configuration:

```bash
eyvan mcp doctor
eyvan mcp config --client codex
eyvan mcp install --client codex --expires-in-days 30
```

Choose `xerxes`, `claude-code`, `codex` or `cursor`. Quit Claude Code before
installing because it rewrites its config. If the scope is ambiguous, put
`--org ORG --project PROJECT` before `mcp` on each command. Doctor checks
`initialize`, `tools/list` and `get_context`, not an installed agent's token.

Install creates a personal token on team planes (default 90 days; development
auth needs no team token). Protect the config like a password. Replacing an
entry with `--yes` does not revoke the previous token. Use `eyvan tokens list`
and `eyvan tokens revoke TOKEN_ID` to retire it. See the [MCP guide](mcp.md)
for the first checks to run from the client.

### Run an evaluation

Use your signed-in CLI identity and select both organization and project.
No MCP client installation is needed. List canonical task IDs, then preview
without submitting:

```bash
eyvan --org acme --project lab evaluations benchmarks --search aime --limit 5 --json
eyvan --org acme --project lab evaluations preview --file eval.json --json
```

`--file` takes the **spec itself**, a UTF-8 JSON object, or `-` for stdin.
For example, `{"inference_workflow_id":"wf_example","benchmarks":["aime25"]}`
selects a saved serving workflow. Use `--cursor` with the same catalog filters
to continue a page. An optional `--precision-file` supplies a separate JSON
profile to preview only. Review eligibility, hardware, setup and estimated USD
cost including retries. This is a snapshot, not a reservation; null cost means
unknown. Pin the returned integer `inference_version` in the same spec before
starting. For [approved live targets](mcp.md), use `live_endpoint` instead of
both workflow fields. Protect the file and use mount references, not credentials.

After approval, save a fresh non-secret key for this request, then run:

```bash
eyvan --org acme --project lab evaluations start --file eval.json --confirm \
  --idempotency-key "$REQUEST_KEY" --json
eyvan --org acme --project lab evaluations get "$WORKLOAD_ID" --json
```

Use the receipt's exact `workload_id`. After a lost reply, check state and retry
only with the same identity, scope, key and unchanged spec. Do not refresh the
version during recovery. Output is a summary, not the raw response. `get` reports
numeric metrics when visible; missing scores are not zero. Exit 0 means the call
succeeded, not that the job finished. Exit 1 indicates an API/response failure,
2 invalid CLI input, and 3 a failed or cancelled workload on `get`.

### Review a temporary local grant

`eyvan users local-grants list` shows your own grants, including revocations.
Fleet admins can add `--subject USER` to inspect another person's grants.
**`issue` and `revoke` prepare a human review, not a write.** Exit 0 means the
CLI verified a fresh preview or list. With `--json`, the handoff reports
`status: "dashboard_review_required"`, `changed: false`, the action, scope and
steps. It is not a receipt. No dashboard link, credential or draft is passed
to the browser.

For a different user, choose timezone-qualified ISO 8601 timestamps. Start
within seven days and set a future expiry at most seven days after the start.
Keep the reason free of secrets: it is visible to the recipient and admins.

```bash
eyvan --org acme --project lab users local-grants issue bob \
  --fleet west --shape v6e-8 --tpu-quota-delta 8 --reason "Deadline" \
  --starts-at "$START" --expires-at "$END" --json
```

Use `preview` with the same arguments to see the projected limits and vetoes.
You can set `--priority-ceiling` (0–1000) instead of or alongside a positive
TPU quota delta. `issue` previews again and stops on a veto or mismatched target.

To prepare a revocation, use the exact ID and revision from the current list:

```bash
eyvan users local-grants list --subject bob --json
eyvan --org acme --project lab users local-grants revoke "$GRANT_ID" \
  --subject bob --revision "$REVISION" --json
```

`revoke` reads the list again and checks recipient, scope, ID, revision,
expiry and revocation. If anything changed, list again and review from scratch.

In a fleet admin session on the same plane, open **Settings → Team & tokens**
(Users page) **→ Temporary local grants** and select the same **Grant subject**.
For issue, re-enter the scope, limits, UTC window and reason, then choose
**Review grant**. Check the preview and signed-in admin before **Issue grant**.
For revoke, match the scope, ID and revision, choose **Revoke** for that ID,
then check the details before **Confirm revoke**. Only the dashboard's
confirmation establishes a write. If the result is unclear, list again before
retrying. Never copy session cookies; bearer tokens and MCP cannot write grants.

### Preview a handoff and recover a receipt

```bash
eyvan users capacity --json
eyvan users reclaim-plan 8 --accelerator v5p-8 --json
```

Only after reviewing a preview that offers `request_reclaim`, save a fresh
key and the returned preview ID. Use the same filters as the preview:

```bash
eyvan users reclaim 8 --accelerator v5p-8 --preview-id "$PREVIEW_ID" \
  --reason "Return my guaranteed share" --idempotency-key "$REQUEST_KEY" --json
```

After a timeout, retry with **identical** arguments and the saved key. The
receipt confirms the request, not that the borrower has stopped. A changed
plan requires a fresh review. Administrative `reclaim-workload` is different:
it can interrupt work without a checkpoint.

### Review and change queue priority

Use the exact ID of a pending, unreserved workload. Priority edits change queue
order only, not the submitted execution. J02 requires project management permission.
Choose an integer `--intra-band-priority` from 0 to 1000 within the project ceiling.
An edit does not preempt running jobs or reserve capacity.
Set `EXPIRES_AT` to a future ISO 8601 timestamp with a timezone and use the same
value for preview and confirmation. The server checks the limits again at write time.

| Band | Maximum submitted runtime estimate for the edit | Expiry from now |
| --- | --- | --- |
| `debug` | 15 minutes | Required, up to 15 minutes |
| `short` | 30 minutes | Required, up to 30 minutes |
| `interactive` | 1 hour | Required, up to 1 hour |
| `production` (also requires fleet management permission) | No additional limit | Required, up to 7 days |
| `batch` | No additional limit | Optional, up to 7 days |

Preview without changing the workload:

```bash
eyvan workload priority-preview "$WORKLOAD_ID" --band interactive \
  --expires-at "$EXPIRES_AT" \
  --intra-band-priority 100 --reason 'Release deadline'
```

Compare `current` with `proposed`. Only if you approve, copy `generation` and
`revision` from that preview and choose a new key for this edit:

```bash
eyvan workload reprioritize "$WORKLOAD_ID" --band interactive \
  --expires-at "$EXPIRES_AT" \
  --intra-band-priority 100 --reason 'Release deadline' \
  --expected-generation "$GENERATION" --expected-revision "$REVISION" \
  --idempotency-key "$EDIT_KEY" --confirm
```

The receipt shows the
applied band, priority, revision and `replayed`. After a lost reply, retry the
exact write with the original key and versions. On a stale version, preview
again and review before confirming a new edit with a fresh key.

### Read the reservation calendar (J03)

```bash
eyvan team calendar --org acme --project research --offset 0 --limit 25 --json
```

This read-only command uses the selected scope unless overridden. It sends one
`GET /api/v1/team/reservations` with `org_id`, `project_id` (nonblank, up to 128
characters each), `offset` (0–1,000,000, default 0) and `limit` (1–100, default 25).
Project `READ` permission is required. `--json` preserves the public page,
including `as_of`, `enabled`, `items` and `next_offset`, without private reasons.
Pass the returned offset to `--offset` until null; a size cap can shorten pages.

In team mode, `reservations_enabled` defaults to false. To allow **new bookings**,
set `EYVAN_RESERVATIONS_ENABLED=true` in the server environment before startup,
for example `EYVAN_RESERVATIONS_ENABLED=true eyvan-server --team`. The server
accepts `1`, `true`, `yes` or `on` (case-insensitive). Restart with the variable
unset or set to `false` to stop new bookings. Calendar reads, previews and
enforcement of existing reservations continue either way. A human
team identity with `MANAGE_FLEET` can check a proposal via
`POST /api/v1/team/reservations/preview` with `org_id`, `project_id` and the
[preview fields](mcp.md#inspect-whole-cell-reservations-j03). A preview does
not reserve anything. See [dashboard review](dashboard.md#reservation-calendar-j03)
for interactive writes. There is no CLI booking or cancellation command.

* Reserve the complete atomic group of 1–64 distinct, compatible, exclusive
  whole cells in one current pool template for the exact pending generation.
  Occupied cells are rejected. No substitution occurs if a cell becomes unavailable.
* Use UTC times with `starts_at < deadline <= ends_at`. Without a committed
  lease in `[starts_at, min(deadline, starts_at + grace_seconds))`, status becomes
  `no_show` **at** the cutoff. The cells become available to others, but that
  generation cannot launch late. Cancel the missed reservation before rebooking.
  `ready` is not admission. An `active` reservation expires at `ends_at` without
  stopping a live lease.
* `hold_from = starts_at - cold_start_seconds` must not be in the past. A
  positive cold lead must cover startup latency and requires `best_effort: true`;
  registering cells need that explicit lead. Spot, flex-start and a later window
  sharing cells with an outstanding earlier window also require best effort.
  Even a `local_hold` guarantees neither provider supply nor placement or timing.
* Scheduling and lease commit both check the calendar. Ordinary admission and
  quota checks still apply. Before `hold_from`, backfill requires trusted proof
  that startup, enforced runtime or bounded forced reclaim, and cleanup fit by
  the hold. Estimates, lease expiry and checkpoint requests are not proof.

### Follow a workload after disconnecting

```bash
eyvan workload watch "$WORKLOAD_ID" --idempotency-key "$WATCH_KEY"
eyvan workload alerts "$WATCH_ID" --limit 20
eyvan workload ack-alert "$ALERT_ID"
eyvan workload alerts "$WATCH_ID" --cursor "$CURSOR"
eyvan workload unwatch "$WATCH_ID"
```

Save `watch_id` from the first command. Pass `next_cursor` to drain a page,
then `resume_cursor` to poll after reconnect. Acknowledgment only marks your
copy. See [inbox filters and history gaps](mcp.md#follow-a-workload-across-sessions).

`eyvan workload watches` recovers your active watches and lists approved
destinations. For [optional offline forwarding](mcp.md#optional-offline-delivery),
use a fresh key, then control delivery using the new watch ID:

```bash
eyvan workload watch "$WORKLOAD_ID" --destination-id "$RECEIVER_ID" --idempotency-key "$RELAY_KEY"
eyvan workload watches --workload-id "$WORKLOAD_ID"
eyvan workload delivery "$RELAY_WATCH_ID" mute
eyvan workload delivery "$RELAY_WATCH_ID" unmute
```

Use `eyvan workload delivery "$RELAY_WATCH_ID" retry` only after resolving a
delivery failure. None of these commands pauses or retries the workload itself.

_(partial; this page is not a complete option reference.
Run `eyvan <command> --help` against
the installed version for authoritative options and defaults.)_

## 9. Appendix: shared CLI helpers

_(partial.)

## 10. Cross-cutting HTTP behavior

The following behavior is shared by the SDK's HTTP boundary and is documented
here because it affects every command or client that uses that boundary.

### 10.1 Authentication

Use an OIDC/bootstrap bearer token through the client's token identity, or use
explicit development identity only for a development-authenticated plane. Do
not treat loopback location as authorization: when a local credential exists,
the SDK loads and sends it, and the server requires it. Roles and scope are
server-issued/validated authorization data, not a substitute for a bearer
credential on a production plane.

### 10.2 Errors and retries

`EyvanHTTPError` retains the response status and extracted structured `detail`.
JSON errors with a string `detail` preserve that string; non-string details are
compact JSON. `EyvanUnavailableError` indicates that the configured endpoint
could not be reached. A 422 response containing `extra_forbidden` is annotated
by the SDK as likely client/control-plane version skew; this is diagnostic, not
a replacement for inspecting the server's response.

### 10.3 Idempotency

For mutation calls, the SDK puts a stable `Idempotency-Key` into the request
headers and reuses it through retries. A supplied key must be non-empty. The
server may identify a replay with `Idempotent-Replay: true`; behavior remains
route-specific, so read the REST route schema before assuming a mutation is
replayable.

### 10.4 SSE helpers

The control plane provides audit and workload-log endpoints as
`text/event-stream`, supports `Last-Event-ID` cursors, and emits keep-alive
comments; see the REST reference for the wire-level framing. The current
`WorkloadFollower` in `eyvan/sdk/follow.py` is a CLI-oriented polling follower
that reads ordinary resumable log pages, rather than a generic SSE client. Do
not assume it provides SSE parsing or reconnection semantics. Callers that need
SSE should use an HTTP client against the documented stream routes and treat
exact helper availability as source-defined.

### 10.5 Compatibility

SDK requests include `X-Eyvan-Client-Version`. A server configured with a
minimum version can reject an older parseable SDK at the boundary with `426`
and `code: "client_too_old"`; upgrade the client or align the control plane.
The REST server also accepts `/v1/` as an alias for `/api/v1/`. These are
compatibility mechanisms, not a guarantee that arbitrary SDK/server versions
are interchangeable. The server's OpenAPI document and the version-skew
response are authoritative.
