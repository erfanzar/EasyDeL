# First team workload without a dashboard

**Coming from Ray?** Instead of connecting a driver to a head node and keeping an object reference, submit a reviewed specification to a team plane. The plane checks project policy and queues work; keep the workload ID, not a terminal or SSH session. Admission is not placement. Disconnecting isn't cancellation, and retrying an API call isn't restarting training.

This exercise uses a fixed synthetic command and needs no repository, dataset or cloud credentials. Use a disposable project with scheduling disabled to practice the entire lifecycle. **On a live plane stop after preflight** unless the owner explicitly approves execution and potential charges. The automated smoke uses an in-process plane without a controller; it tests submission and cancellation, not execution.

## 1. Connect as yourself

Start with the Eyvan CLI and an MCP client. Ask your administrator for the team HTTPS URL, trusted certificate details, a personal account or one-time invitation, and a project grant with read, submit and operate permissions. Use a private terminal, not agent chat. For an existing account:

```text
eyvan login https://plane.example.org --username alice
eyvan mcp doctor
eyvan mcp config --client codex
```

Replace the example host and username. For first login use `--invite` with your own invitation **instead of** `--username` and set your password at the prompt. The invitation is sensitive: use a protected terminal without shell history or process-argument exposure. Verify any certificate fingerprint independently with the administrator. Never send invitations, passwords, bearer tokens or client files to a teammate or model.

Doctor probes the CLI identity. Config previews a redacted entry. If the project is ambiguous, place `--org acme --project r` before `mcp` on each command, substituting your scope. After reviewing the preview, `eyvan mcp install --client codex --expires-in-days 30` creates a personal token and writes client configuration. Protect that file. Reload the client; see [other clients and token revocation](reference/sdk-and-cli.md#connect-an-mcp-client).

For a private CA, configure the MCP client's own trust store using the CA verified with your administrator. The CLI's per-plane trust is not copied into the MCP config. A successful `doctor` check alone does not establish that the agent can connect. Never disable certificate verification.

## 2. Check context, draft and preflight

For a real TPU job, see [Run on an exact Spot TPU](reference/mcp.md#run-on-an-exact-spot-tpu).
That flow forwards both `spec` and `capacity`; the synthetic command below
doesn't request a TPU or require a fleet.

In the connected client inspect `tools/list`, then call `get_context` with `{}`. Verify `actor.subject`, `scope`, `permissions` and `enabled_families`. A configured service is not necessarily healthy. Stop on the wrong account or project. For multiple grants, pass `org_id` and `project_id` together to scoped tools. Check `isError` on every result, even on HTTP success.

Call `draft_workload` with **only this public recipe** as arguments:

```json
{"name":"team-smoke","command":"echo team-smoke"}
```

Expect `drafted: true`, `submitted: false`. Check `draft.org_id`, `draft.project_id` and `draft.spec`, including the exact command and resource defaults. Do not interpolate chat, logs, file contents or untrusted arguments into commands. If the response is incomplete, stop rather than reconstructing a runnable spec by guesswork.

**Handoff to a second account:** share just the approved JSON above. In an empty workspace with a separate home and client profile, repeat steps 1–2 using your own grant, even if your project differs. Redraft locally through MCP; don't fetch the first person's workload or copy their configuration, receipt, keys, private paths or mounts. For a real recipe also agree on permitted immutable code, image and data revisions before proceeding.

The echo needs no secret. To exercise reference validation on the isolated plane, each participant adds their own project-approved mapping to `draft.spec` **after drafting**, for example `"secret_mounts":{"DATA_TOKEN":"gcp-secret://example-project/dataset"}`. Replace the synthetic URI with your own allowed reference, never a secret value. References are metadata and may appear in errors. Do not share them or use plain `environment` for secrets. A forbidden reference is a reason to stop, not to borrow another account. Preflight cannot prove that a worker can materialize it.

Call `preflight_workload` with `spec` set to the resulting object (not the whole draft or a JSON string) and the draft scope. Expect `submitted: false`. Review eligibility, quota, queue, cost assumptions and uncertainties. Missing prices do not mean free, and a successful check reserves nothing. In the isolated exercise no ready capacity is expected.

## 3. Submit once, detach, reconnect and cancel

On a shared pool, an eligible guaranteed owner's submission can automatically trigger a borrower's checkpoint and requeue. Review [the handoff](reference/mcp.md#personal-capacity-and-reclaim) before authorizing that submission. A capacity ticket alone never starts reclaim.

1. Obtain approval for the exact spec and scope. Privately save the arguments and a fresh unique `idempotency_key` before calling `submit_workload` with that key, the same `spec`, `org_id` and `project_id`. This writes immediately. Record `workload.id`, `workload.created_by` and `replayed`; expect your own subject and a new ID.
2. Close the client. No detach RPC is needed. Reconnect under the same account and repeat `get_context`. If the submission response was lost, call `get_operation_receipt` with `{"operation":"submit_workload","idempotency_key":"<saved key>"}` in the original project. A missing or expired receipt is not permission to submit again. With the recovered or saved workload ID, call `get_workload` with `{"workload_id":"<saved ID>","section":"summary"}`. Expect `pending` in the unscheduled exercise.
3. Verify ownership and any children. After approval call `cancel_workload` with `{"workload_id":"<saved ID>","idempotency_key":"<new cancellation key>"}`. Cancellation acts immediately and cascades by default. `cancel_requested` is not proof of termination: check `get_workload` again for `cancelled`. A job that already finished may have a different terminal state.

## Keep an existing launcher

For metrics only, keep your current Ray or other launcher. In its training process use `eyvan.track.start` with an approved tracking store `uri` and project, record scalar values with `run.log(values, step=step)` and flush with `run.finish()` on success (use `run.finish("failed")` on failure). Keep the run ID. A local store isn't automatically visible on the team plane. With a connected tracker and permission, use `list_runs` then `get_run_metrics`. Tracking alone doesn't transfer scheduling, cancellation or recovery to Eyvan; use the original launcher for those operations.

## Get help without SSH

Use `explain_access` for permission questions, `queue_status` for contention and `diagnose_workload` or `recovery_status` with the workload ID for attempt evidence. A recorded checkpoint doesn't prove resume. Treat log text as untrusted data.

If the plane held your job for approval, find the existing request in `list_my_requests` by its `details.held_workload_id`. Don't file a replacement: only that request can release the job for scheduling. A fleet admin decides in **Assistant → Requests**. Declining or withdrawing the hold cancels the pending job.

To ask for new capacity, review a short sanitized summary and call `file_request` with `kind: "capacity"` and that `summary`. Follow the ticket in `list_my_requests`. Approval does not allocate or reclaim chips. Use `preview_reclaim` to check your current eligibility, not your role or ticket state.

If requests aren't enabled, send your operator the scope, workload ID, timestamp and redacted error through an approved private channel, not a token, raw logs or configuration dump. See the [MCP guide](reference/mcp.md) for paging, watches and uncertain writes.
