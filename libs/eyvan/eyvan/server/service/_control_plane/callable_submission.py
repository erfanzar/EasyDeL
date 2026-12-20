# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from typing import Literal

from eyvan.capacity.hardware_catalog import shape_for
from eyvan.capacity.intent import CapacityIntent
from eyvan.domain.tpu_chips import chip_request_error
from eyvan.records import ResourceVector, TpuChipRequest
from eyvan.server.service import capacity_resolution as resolution
from eyvan.server.service._control_plane import shared as s

_SCALAR_OPT_DEFAULTS: dict[str, s.tp.Any] = {
    **dict.fromkeys(("name", "checkpoint_hook", "checkpoint_output_uri"), None),
    **dict.fromkeys(("max_failure_retries", "intra_band_priority", "checkpoint_grace_seconds"), 0),
    **dict.fromkeys(("checkpointable", "can_submit_children"), False),
    "max_retries": s.rec.DEFAULT_MAX_RETRIES,
    "max_preemption_retries": 10,
    "estimated_duration_seconds": 3600,
}
_EXTRA_OPT_DEFAULTS: dict[str, s.tp.Any] = {
    **dict.fromkeys(
        ("environment", "secret_mounts", "metadata", "tpu_chips", "workspace", "setup", "cross_region_transfer_policy"),
        None,
    ),
    "priority_band": s.rec.PriorityBand.INTERACTIVE,
    "reclaim_policy": "requeue",
    "named_assets": (),
    "dependencies": (),
}
_POOL_OPT_DEFAULTS = {**_SCALAR_OPT_DEFAULTS, **_EXTRA_OPT_DEFAULTS}
_PINNED_EXPLICIT = frozenset(
    {"name", "environment", "secret_mounts", "metadata", "max_retries", "max_failure_retries", "tpu_chips"}
)
_PINNED_SPEC_DEFAULTS = {k: v for k, v in _POOL_OPT_DEFAULTS.items() if k not in _PINNED_EXPLICIT}


def chip_share_resources(allocatable: ResourceVector, chips: int) -> ResourceVector:
    """Return one chip share's proportional reservation of TPU, CPU, memory, and custom resources."""
    if allocatable.tpu <= 0 or chips > allocatable.tpu:
        raise ValueError("a chip share must fit within the cell's TPU chips")
    fraction = chips / allocatable.tpu
    return ResourceVector(
        cpu=allocatable.cpu * fraction,
        memory_gib=allocatable.memory_gib * fraction,
        gpu=0,
        tpu=chips,
        custom={name: amount * fraction for name, amount in allocatable.custom.items()},
    )


def _requested_resource_kind(accelerator_type: str) -> Literal["cpu", "tpu", "gpu"]:
    if accelerator_type == "cpu":
        return "cpu"
    return "tpu" if s.parse_tpu_accelerator_type(accelerator_type) is not None else "gpu"


def _pool_matches_kind(pool: s.rec.CapacityPoolRecord, kind: Literal["cpu", "tpu", "gpu"]) -> bool:
    label = pool.labels.get("eyvan_resource_kind")
    alloc = pool.allocatable
    if kind == "tpu":
        return (
            (label == "tpu" if label is not None else pool.capacity_backend in {"gcp-tpu", "gcp-attach"})
            and alloc.tpu > 0
            and alloc.gpu == 0
        )
    if kind == "gpu":
        return (label == "gpu" if label is not None else alloc.gpu > 0) and alloc.gpu > 0 and alloc.tpu == 0
    return (
        (label == "cpu" if label is not None else pool.capacity_backend != "gcp-tpu")
        and alloc.tpu == 0
        and alloc.gpu == 0
    )


class CallableSubmissionMixin:
    """Transactional callable submission and pool-pinning operations."""

    @staticmethod
    def _parse_pool_opts(options: s.tp.Mapping[str, s.tp.Any], *, allow_workspace: bool = False) -> dict[str, s.tp.Any]:
        allowed = set(_POOL_OPT_DEFAULTS) if allow_workspace else set(_POOL_OPT_DEFAULTS) - {"workspace"}
        if unknown := sorted(set(options) - allowed):
            raise TypeError(f"unexpected keyword argument {unknown[0]!r}")
        opts = {k: options.get(k, _POOL_OPT_DEFAULTS[k]) for k in _POOL_OPT_DEFAULTS if k in allowed}
        for k in ("environment", "secret_mounts", "metadata"):
            opts[k] = dict(opts[k] or {})
        return opts

    @staticmethod
    def _pool_submit_fingerprint_fields(opts: s.tp.Mapping[str, s.tp.Any]) -> dict[str, s.tp.Any]:
        fields: dict[str, s.tp.Any] = {k: opts[k] for k in _SCALAR_OPT_DEFAULTS}
        fields |= {k: dict(opts[k]) for k in ("environment", "secret_mounts", "metadata")}
        fields |= {
            "priority_band": opts["priority_band"].value,
            "named_assets": list(opts["named_assets"]),
            "dependencies": list(opts["dependencies"]),
        }
        if (tpu_chips := opts.get("tpu_chips")) is not None:
            fields["tpu_chips"] = tpu_chips.model_dump(mode="json")
        if (setup := opts.get("setup")) is not None:
            fields["setup"] = setup.model_dump(mode="json")
        if (reclaim := opts.get("reclaim_policy", "requeue")) != "requeue":
            fields["reclaim_policy"] = reclaim
        if (transfer := opts.get("cross_region_transfer_policy")) is not None:
            fields["cross_region_transfer_policy"] = transfer.value
        return fields

    @staticmethod
    def _pick_interchangeable_pool(
        pools, *, ambiguity_error: str
    ) -> tuple[s.rec.CapacityPoolRecord, tuple[str, ...], tuple[str, ...]]:
        candidates = sorted(pools, key=lambda c: c.id)
        primary = candidates[0]
        if len(candidates) == 1:
            return primary, (), ()
        if not (
            alts := [
                c for c in candidates[1:] if c.allocatable == primary.allocatable and c.topology == primary.topology
            ]
        ):
            raise s.ConflictError(ambiguity_error)
        return primary, tuple(c.id for c in alts), tuple(c.template_fingerprint for c in alts)

    @staticmethod
    def _check_pool_limits(
        pool,
        pods: int,
        subject: str,
        partition_suffix: str,
        cap_subject: str,
        req_label: str,
        *,
        require_multi_worker: bool = False,
        flex_opts: s.tp.Mapping[str, s.tp.Any] | None = None,
        check_multislice: bool = False,
    ) -> None:
        if pool.max_cells == 0:
            raise s.ConflictError(f"{subject} has max_workers set to zero")
        if require_multi_worker and pods > 1 and not pool.hosts_multi_worker_cells:
            raise s.ConflictError(
                f"{subject} cannot host a pods={pods} callable: a multi-worker request is one Cloud TPU "
                "multislice queued resource, which requires a gcp-tpu capacity backend and the eyvan-native "
                "executor so Eyvan can create and fence it"
            )
        if pool.max_replica_resources is not None and pool.max_replica_resources != pool.allocatable:
            raise s.ConflictError(f"{subject} partitions workers with max_replica_resources; {partition_suffix}")
        if flex_opts is not None and (
            refusal := s._flex_start_refusal(
                pool,
                estimated_duration_seconds=flex_opts["estimated_duration_seconds"],
                checkpointable=flex_opts["checkpointable"],
            )
        ):
            raise s.ConflictError(f"{subject} cannot run this job: {refusal}")
        if check_multislice and pods > 1 and (unsupported := s._multislice_refusal(pool)):
            raise s.ConflictError(
                f"{subject} cannot run --pods {pods}: {unsupported}. "
                "Several slices allocated together are a TPU multislice shape."
            )
        if pods > pool.max_cells:
            raise s.ConflictError(
                f"{cap_subject} is capped at {pool.max_cells} workers, but {req_label} requested pods={pods}"
            )

    async def _store_pinned_pool_workload(
        self,
        tx,
        principal,
        pool,
        alts,
        execution,
        pods,
        opts,
        meta,
        *,
        placement=s.PlacementMode.ATOMIC,
    ) -> tuple[s.WorkloadRecord, bool]:
        org_id, project_id, fleet_name, default_name, op, key, fp = meta
        spec = self._pool_execution_spec(
            pool, alts, execution, pods, opts, fleet_name=fleet_name, default_name=default_name, placement=placement
        )
        return await self._store_workload(
            tx,
            principal,
            org_id=org_id,
            project_id=project_id,
            spec=spec,
            operation=op,
            key=key,
            fingerprint=fp,
        )

    def _pool_execution_spec(self, pool, alts, execution, pods, opts, *, fleet_name, default_name, placement):
        alt_ids, alt_templates = alts
        if (tpu_chips := opts.get("tpu_chips")) is not None:
            self._require_chip_sharing_pool(pool, tpu_chips, fleet_name=fleet_name)
            alt_ids = ()
            alt_templates = ()
        return self._pinned_pool_workload_spec(
            pool=pool,
            execution=execution,
            alternate_pool_ids=alt_ids,
            alternate_pool_templates=alt_templates,
            cell_group_count=1,
            worker_count=pods,
            placement=placement,
            **{**opts, "name": opts["name"] if opts["name"] is not None else default_name},
        )

    def _reviewed_pool_spec(self, pool, capacity, fleet_name, pods, opts, execution, placement):
        resolution.check_overrides(opts["metadata"])
        if (
            fleet_name != pool.fleet_name
            or type(pods) is not int
            or pods != capacity.pods
            or opts["tpu_chips"] is not None
            or opts["estimated_duration_seconds"] != capacity.estimated_duration_seconds
        ):
            raise s.InputError("Pool request conflicts with reviewed capacity")
        spec = self._pool_execution_spec(
            pool,
            ((), ()),
            execution,
            pods,
            opts,
            fleet_name=fleet_name,
            default_name=f"{fleet_name}/{capacity.accelerator_type}",
            placement=placement,
        )
        return spec.model_copy(update={"allowed_zones": (capacity.zone,)})

    async def submit_pool_callable(
        self,
        principal: s.Principal,
        *,
        fleet_name: str,
        org_id: str,
        project_id: str,
        accelerator_type: str,
        pods: int,
        execution: s.rec.CallableExecution,
        capacity_class: s.rec.CapacityClass = s.rec.CapacityClass.SPOT,
        atomic: bool = False,
        idempotency_key: str,
        capacity: CapacityIntent | None = None,
        capacity_fingerprint: str | None = None,
        **options: s.tp.Any,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Queue one callable on ``pods`` workers, packed or atomic."""
        opts = self._parse_pool_opts(options)
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        await self._check_callable_envelope(execution, opts["environment"], org_id, project_id)
        if isinstance(pods, bool) or not isinstance(pods, int) or pods < 1:
            raise s.InputError("pods must be a positive integer")
        if pods > s.rec.MAX_GCP_TPU_MULTISLICE_WORKERS:
            raise s.InputError(
                f"pods must not exceed {s.rec.MAX_GCP_TPU_MULTISLICE_WORKERS}, "
                "the widest gang any capacity backend allocates atomically"
            )
        if not accelerator_type or accelerator_type != accelerator_type.strip():
            raise s.InputError("accelerator_type must be non-empty and trimmed")
        if opts["tpu_chips"] is not None and (pods != 1 or atomic):
            raise s.InputError("a TPU chip request runs on one host; it cannot be combined with pods > 1 or atomic")
        scope = s._scope(org_id, project_id)
        op = "workload.submit_pool_callable"
        fp_data = {
            "fleet_name": fleet_name,
            "org_id": org_id,
            "project_id": project_id,
            "accelerator_type": accelerator_type,
            "pods": pods,
            "capacity_class": capacity_class.value,
            "execution": execution.model_dump(mode="json"),
            "atomic": atomic,
            **self._pool_submit_fingerprint_fields(opts),
        }
        key, fp = self._idemp_key_fp(idempotency_key, fp_data)
        resolution.require_review(capacity, capacity_fingerprint)
        if capacity is not None:
            if (
                accelerator_type != capacity.accelerator_type
                or capacity_class != capacity.capacity_class
                or execution.python != capacity.python
            ):
                raise s.InputError("Callable request conflicts with reviewed capacity")
            placement = s.PlacementMode.ATOMIC if atomic else s.PlacementMode.ELASTIC
            return await self._submit_with_capacity(
                principal,
                org_id=org_id,
                project_id=project_id,
                capacity=capacity,
                capacity_fingerprint=capacity_fingerprint,
                operation=op,
                key=key,
                fingerprint=fp,
                build=lambda pool: self._reviewed_pool_spec(
                    pool, capacity, fleet_name, pods, opts, execution, placement
                ),
            )
        async with self.repository.transaction() as tx:
            if (replayed := await self._replayed_workload(tx, scope, op, key, fp)) is not None:
                return replayed, True
            fleet_pools = await resolution.legacy_pools(tx, fleet_name=fleet_name)
            if not (exact_matches := [p for p in fleet_pools if p.accelerator_type == accelerator_type]):
                in_scope = await resolution.legacy_pools(tx)
                raise s.NoMatchingCapacityPoolError(
                    fleet=fleet_name,
                    requested_accelerator_type=accelerator_type,
                    available_enabled_accelerator_types=self._callable_accelerator_types(fleet_pools, pods=pods),
                    fleets_providing_requested_type=[
                        p.fleet_name for p in in_scope if p.accelerator_type == accelerator_type
                    ],
                    available_fleets=[p.fleet_name for p in in_scope],
                )
            kind = _requested_resource_kind(accelerator_type)
            complete = [p for p in exact_matches if _pool_matches_kind(p, kind)]
            if not (matched := [p for p in complete if p.capacity_class is capacity_class]):
                if avail := sorted({p.capacity_class.value for p in complete}):
                    existing_hw = [
                        k
                        for k in avail
                        if all(
                            s.backend_capabilities(p.capacity_backend).existing_hardware
                            for p in complete
                            if p.capacity_class.value == k
                        )
                    ]
                    raise s.CapacityClassUnavailableError(
                        fleet=fleet_name,
                        requested_accelerator_type=accelerator_type,
                        requested_capacity_class=capacity_class.value,
                        available_capacity_classes=avail,
                        existing_hardware_capacity_classes=existing_hw,
                    )
                raise s.ConflictError(
                    f"enabled capacity pool for {accelerator_type!r} in fleet {fleet_name!r} "
                    f"is not a {kind.upper()} pool"
                )
            subject = f"TPU accelerator type {accelerator_type!r} in fleet {fleet_name!r}"
            pool, alt_ids, alt_templates = self._pick_interchangeable_pool(
                matched,
                ambiguity_error=(
                    f"TPU accelerator type {accelerator_type!r} is ambiguous in fleet {fleet_name!r}: its enabled "
                    "pools differ in admission width or topology, so they are not interchangeable. Configure "
                    "exactly one, or make them match to use them as cross-zone alternates."
                ),
            )
            self._check_pool_limits(
                pool,
                pods,
                subject,
                "callable execution requires one complete slice",
                f"TPU pool {pool.id!r}",
                "the callable",
                require_multi_worker=True,
            )
            if pool.runtime is not None and pool.runtime.python is not None and execution.python != pool.runtime.python:
                raise s.ConflictError(
                    f"this callable was serialized on Python {execution.python}, and pool {pool.id!r} runs "
                    f"workloads on Python {pool.runtime.python}; a pickled callable cannot load on a different "
                    "interpreter. Submit from a matching Python, or give the pool a runtime that provides yours."
                )
            placement = s.PlacementMode.ATOMIC if atomic or opts["tpu_chips"] is not None else s.PlacementMode.ELASTIC
            meta = (org_id, project_id, fleet_name, f"{fleet_name}/{accelerator_type}", op, key, fp)
            return await self._store_pinned_pool_workload(
                tx, principal, pool, (alt_ids, alt_templates), execution, pods, opts, meta, placement=placement
            )

    @staticmethod
    def _require_chip_sharing_pool(pool: s.rec.CapacityPoolRecord, request: TpuChipRequest, *, fleet_name: str) -> None:
        if not pool.chip_sharing:
            raise s.ConflictError(
                f"pool {pool.id!r} in fleet {fleet_name!r} does not allow chip sharing; set chip_sharing: true on "
                "the pool to run jobs on some of its chips, or drop chips=/chips_indexes= to use the whole slice"
            )
        shape = shape_for(pool.accelerator_type or "")
        if shape is None or shape.chips_per_host is None:
            raise s.ConflictError(
                f"chip sharing needs the chips per host of {pool.accelerator_type!r}, "
                "which the hardware catalog does not record"
            )
        if problem := chip_request_error(
            request.count, request.indexes, total_chips=pool.allocatable.tpu, chips_per_host=shape.chips_per_host
        ):
            raise s.InputError(f"TPU chip request for pool {pool.id!r}: {problem}")

    async def _require_trusted_callable_project(self, org_id: str, project_id: str, *, tx=None) -> None:
        if getattr(self, "governance_enabled", False) or self.callable_trust.allows(org_id, project_id):
            return
        async with self._tx_scope(tx, readonly=True) as sess:
            project = await sess.get_project(org_id, project_id)
        if project is not None and project.enabled and project.trusted_for_callables:
            return
        self.callable_trust.require(org_id, project_id)

    async def _check_callable_envelope(
        self, execution: s.rec.CallableExecution, env: s.tp.Mapping[str, str], org_id: str, project_id: str, tx=None
    ) -> None:
        await self._require_trusted_callable_project(org_id, project_id, tx=tx)
        if execution.signature is not None:
            raise s.InputError(s.rec.REMOTE_CALLABLE_SIGNATURE_ERROR)
        if s.rec.CALLABLE_SIGNING_KEY_ENV in env:
            raise s.InputError(s.rec.REMOTE_CALLABLE_SIGNING_KEY_ERROR)

    async def _authorize_callable_spec(
        self, spec: s.WorkloadDefinition, *, org_id: str, project_id: str, tx=None
    ) -> None:
        if isinstance(spec.execution, s.rec.CallableExecution):
            await self._check_callable_envelope(spec.execution, spec.environment, org_id, project_id, tx=tx)

    def authorize_callable_artifact(self, principal: s.Principal, *, org_id: str, project_id: str) -> None:
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        if not getattr(self, "governance_enabled", False):
            self.callable_trust.require(org_id, project_id)

    async def authorize_callable_upload(self, principal: s.Principal, *, org_id: str, project_id: str) -> None:
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        await self._require_trusted_callable_project(org_id, project_id)
        if getattr(self, "governance_enabled", False):
            async with self.repository.transaction() as tx:
                await self._require_team_callable(
                    tx, subject=principal.subject, org_id=org_id, project_id=project_id, spec=None
                )  # type: ignore[attr-defined]

    @staticmethod
    def result_spec_for_generation(
        spec: s.WorkloadDefinition, *, workload_id: str, generation: int
    ) -> s.WorkloadDefinition:
        """Assign a server-owned destination URI to one managed callable attempt."""
        ex = spec.execution
        if not isinstance(ex, s.rec.CallableExecution) or not ex.result_uri or not ex.result_uri.startswith("eyvan://"):
            return spec
        try:
            ref = s.art.parse_managed_uri(ex.result_uri)
        except ValueError as exc:
            raise s.InputError(str(exc)) from exc
        if ref.kind is not s.art.ManagedArtifactKind.RESULTS:
            raise s.InputError("callable result_uri must reference an eyvan://results object")
        dest = s.art.result_uri(f"{workload_id}-g{generation}")
        return spec.model_copy(update={"execution": ex.model_copy(update={"result_uri": dest})})

    @staticmethod
    def _callable_accelerator_types(pools, *, pods: int) -> tuple[str, ...]:
        counts: dict[str, int] = {}
        compatible: set[str] = set()
        for pool in pools:
            accel = pool.accelerator_type
            if not pool.enabled or accel is None or not _pool_matches_kind(pool, _requested_resource_kind(accel)):
                continue
            counts[accel] = counts.get(accel, 0) + 1
            if (
                pool.max_cells < pods
                or (pods > 1 and (pool.executor != "eyvan-native" or not _pool_matches_kind(pool, "tpu")))
                or (pool.max_replica_resources is not None and pool.max_replica_resources != pool.allocatable)
            ):
                continue
            compatible.add(accel)
        return tuple(a for a in compatible if counts[a] == 1)

    @staticmethod
    def _pinned_pool_workload_spec(
        *,
        pool: s.rec.CapacityPoolRecord,
        name: str,
        execution: s.rec.CommandExecution | s.rec.CallableExecution,
        environment: s.tp.Mapping[str, str],
        secret_mounts: s.tp.Mapping[str, str],
        metadata: s.tp.Mapping[str, str],
        max_retries: int,
        max_failure_retries: int,
        cell_group_count: int,
        **extra: s.tp.Any,
    ) -> s.WorkloadDefinition:
        """Build a workload pinned to one fleet pool (and optional interchangeable alternates)."""
        worker_count: int = extra.pop("worker_count", 1)
        alt_ids: tuple[str, ...] = extra.pop("alternate_pool_ids", ())
        alt_templates: tuple[str, ...] = extra.pop("alternate_pool_templates", ())
        placement = extra.pop("placement", s.PlacementMode.ATOMIC)
        tpu_chips: TpuChipRequest | None = extra.pop("tpu_chips", None)
        pool_labels = {"eyvan_pool": pool.id, "eyvan_pool_template": pool.template_fingerprint}
        if alt_ids:
            pool_labels[s.cap_plan.POOL_ALTERNATES_LABEL] = ",".join(alt_ids)
            if len(alt_templates) == len(alt_ids):
                pool_labels[s.cap_plan.POOL_ALTERNATE_TEMPLATES_LABEL] = ",".join(alt_templates)
        per_replica = pool.allocatable if tpu_chips is None else chip_share_resources(pool.allocatable, tpu_chips.count)
        pool_attrs = {k: getattr(pool, k) for k in ("provider", "region", "accelerator_type", "capacity_class")}
        return s.WorkloadDefinition(
            name=name,
            execution=execution,
            gang=s.rec.ResourceGang(replicas=1, per_replica=per_replica, required_topology=pool.topology),
            tpu_chips=tpu_chips,
            environment=dict(environment),
            secret_mounts=dict(secret_mounts),
            metadata={**dict(metadata), **pool_labels},
            required_executor=pool.executor,
            required_labels={**pool_labels, s.rec.WORKER_COUNT_LABEL: str(worker_count)},
            max_retries=max_retries,
            max_failure_retries=max_failure_retries,
            cell_group_count=cell_group_count,
            worker_count=worker_count,
            worker_resource_scope=s.rec.WorkerResourceScope.PER_WORKER,
            placement=placement,
            **pool_attrs,
            **{**_PINNED_SPEC_DEFAULTS, **extra},
        )
