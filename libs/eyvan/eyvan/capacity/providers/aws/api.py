# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""EC2 Query API transport over httpx with conclusive vs inconclusive error classification."""

from __future__ import annotations

import hashlib
import typing as tp
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import urlencode

import httpx

from eyvan.capacity.drivers.base import CapacityProviderError, CapacityProviderFailureCode
from eyvan.capacity.providers._common import classify_http_error
from eyvan.capacity.providers.aws.signing import AwsCredentials, authorization_header

API_VERSION = "2016-11-15"
DEFAULT_TIMEOUT_S = 20.0
CONCLUSIVE_ERROR_CODES = frozenset(
    {
        "AuthFailure",
        "Blocked",
        "DryRunOperation",
        "InvalidAMIID.Malformed",
        "InvalidAMIID.NotFound",
        "InvalidInstanceType",
        "InvalidKeyPair.NotFound",
        "InvalidParameterCombination",
        "InvalidParameterValue",
        "InvalidSecurityGroupID.NotFound",
        "InvalidSubnetID.NotFound",
        "MissingParameter",
        "OptInRequired",
        "UnauthorizedOperation",
        "VPCIdNotSpecified",
    }
)
THROTTLING_ERROR_CODES = frozenset({"RequestLimitExceeded", "Throttling", "SlowDown"})
CAPACITY_ERROR_CODES = frozenset(
    {"InsufficientHostCapacity", "InsufficientInstanceCapacity", "InsufficientReservedInstanceCapacity", "Unsupported"}
)


@dataclass(frozen=True, slots=True)
class Ec2Instance:
    instance_id: str
    state: str
    tags: dict[str, str] = field(default_factory=dict)
    private_ip: str | None = None
    public_ip: str | None = None
    instance_type: str | None = None
    availability_zone: str | None = None
    spot_interruption: str | None = None


class Ec2Api(tp.Protocol):
    def run_instances(self, params: tp.Mapping[str, str]) -> list[Ec2Instance]: ...
    def describe_instances(self, filters: tp.Mapping[str, str]) -> list[Ec2Instance]: ...
    def terminate_instances(self, instance_ids: tp.Sequence[str]) -> None: ...
    def create_tags(self, instance_ids: tp.Sequence[str], tags: tp.Mapping[str, str]) -> None: ...
    def describe_spot_instance_requests(self, instance_ids: tp.Sequence[str]) -> dict[str, str]: ...


def _text(node: ElementTree.Element | None) -> str | None:
    return None if node is None or node.text is None else node.text.strip()


def _tag(node: ElementTree.Element) -> str:
    return node.tag.rsplit("}", 1)[-1]


def _child_text(parent: ElementTree.Element, name: str) -> str | None:
    return next((_text(p) for p in parent if _tag(p) == name), None)


def _iter_items(doc: str, set_tag: str) -> tp.Iterator[ElementTree.Element]:
    for node in ElementTree.fromstring(doc).iter():
        if _tag(node) == set_tag:
            yield from (i for i in node if _tag(i) == "item")


def parse_spot_instance_requests(document: str) -> dict[str, str]:
    statuses: dict[str, str] = {}
    for item in _iter_items(document, "spotInstanceRequestSet"):
        iid = _child_text(item, "instanceId")
        status_el = next((c for c in item if _tag(c) == "status"), None)
        code = _child_text(status_el, "code") if status_el is not None else None
        if iid is not None and code is not None:
            statuses[iid] = code
    return statuses


def parse_instances(document: str) -> list[Ec2Instance]:
    instances: list[Ec2Instance] = []
    for item in _iter_items(document, "instancesSet"):
        by_tag = {_tag(c): c for c in item}
        if not (iid := _text(by_tag.get("instanceId"))):
            continue
        tags = (
            {k: _child_text(t, "value") or "" for t in by_tag["tagSet"] if (k := _child_text(t, "key")) is not None}
            if "tagSet" in by_tag
            else {}
        )
        instances.append(
            Ec2Instance(
                instance_id=iid,
                state=(_child_text(by_tag["instanceState"], "name") if "instanceState" in by_tag else None) or "unknown",
                tags=tags,
                private_ip=_text(by_tag.get("privateIpAddress")),
                public_ip=_text(by_tag.get("ipAddress")),
                instance_type=_text(by_tag.get("instanceType")),
                availability_zone=_child_text(by_tag["placement"], "availabilityZone")
                if "placement" in by_tag
                else None,
            )
        )
    return instances


def parse_error(document: str) -> tuple[str, str]:
    try:
        root = ElementTree.fromstring(document)
    except ElementTree.ParseError:
        return "", document[:200]
    code = next((_text(n) or "" for n in root.iter() if _tag(n) == "Code"), "")
    msg = next((_text(n) or "" for n in root.iter() if _tag(n) == "Message"), "")
    return code, msg or document[:200]


def failure_for(code: str, message: str) -> CapacityProviderError:
    return classify_http_error(
        "EC2",
        code=code,
        message=message,
        capacity_codes=CAPACITY_ERROR_CODES,
        throttling_codes=THROTTLING_ERROR_CODES,
        conclusive_codes=CONCLUSIVE_ERROR_CODES,
    )


@dataclass
class HttpEc2Api:
    region: str
    credentials: AwsCredentials
    endpoint: str | None = None
    timeout_s: float = DEFAULT_TIMEOUT_S
    client: httpx.Client | None = None

    @property
    def host(self) -> str:
        return self.endpoint or f"ec2.{self.region}.amazonaws.com"

    def _call(self, action: str, params: tp.Mapping[str, str]) -> str:
        body = urlencode(sorted({**params, "Action": action, "Version": API_VERSION}.items()))
        headers = authorization_header(
            self.credentials,
            method="POST",
            path="/",
            params={},
            headers={"host": self.host, "content-type": "application/x-www-form-urlencoded; charset=utf-8"},
            region=self.region,
            service="ec2",
            moment=datetime.now(UTC),
            payload_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
        )
        client = self.client or httpx.Client(timeout=self.timeout_s)
        try:
            resp = client.post(f"https://{self.host}/", content=body, headers=headers)
        except httpx.HTTPError as err:
            raise CapacityProviderError(
                f"EC2 {action} did not complete: {err}", code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
            ) from err
        finally:
            if self.client is None:
                client.close()
        if resp.status_code >= 400:
            raise failure_for(*parse_error(resp.text))
        return resp.text

    def run_instances(self, params: tp.Mapping[str, str]) -> list[Ec2Instance]:
        return parse_instances(self._call("RunInstances", params))

    def describe_instances(self, filters: tp.Mapping[str, str]) -> list[Ec2Instance]:
        params = {
            k: v
            for i, (n, val) in enumerate(sorted(filters.items()), 1)
            for k, v in ((f"Filter.{i}.Name", n), (f"Filter.{i}.Value.1", val))
        }
        return parse_instances(self._call("DescribeInstances", params))

    def terminate_instances(self, instance_ids: tp.Sequence[str]) -> None:
        self._call("TerminateInstances", {f"InstanceId.{i}": v for i, v in enumerate(instance_ids, 1)})

    def create_tags(self, instance_ids: tp.Sequence[str], tags: tp.Mapping[str, str]) -> None:
        params = {f"ResourceId.{i}": v for i, v in enumerate(instance_ids, 1)}
        for i, (k, v) in enumerate(sorted(tags.items()), 1):
            params[f"Tag.{i}.Key"] = k
            params[f"Tag.{i}.Value"] = v
        self._call("CreateTags", params)

    def describe_spot_instance_requests(self, instance_ids: tp.Sequence[str]) -> dict[str, str]:
        params = {
            k: v
            for i, iid in enumerate(instance_ids, 1)
            for k, v in ((f"Filter.{i}.Name", "instance-id"), (f"Filter.{i}.Value.1", iid))
        }
        return parse_spot_instance_requests(self._call("DescribeSpotInstanceRequests", params))


__all__ = (
    "API_VERSION",
    "CAPACITY_ERROR_CODES",
    "CONCLUSIVE_ERROR_CODES",
    "THROTTLING_ERROR_CODES",
    "Ec2Api",
    "Ec2Instance",
    "HttpEc2Api",
    "failure_for",
    "parse_error",
    "parse_instances",
)
