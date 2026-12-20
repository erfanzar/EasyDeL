// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { EasyDeLCatalogResponse, EasyDeLValidationIssue } from "../../types";
import { asMap } from "../ui";
import { getAtPath } from "./yamlSync";

// Only offer storage formats with a weight loader. KV writes require an array,
// not the packed tuple that ordinary weight quantization returns.
const WEIGHTS = "nf4 int8 affine mxfp4 mxfp8 nvfp4 nvfp8 channelwise w4a16 w8a16 w4a8 w4a4 w8a8".split(" ");
const KV = ["int8", "nf4", "affine"];
const TRAINING =
  "int8 int4 nf4 w4a16 w8a16 nf4a16 fp8 fp8_e4m3 fp8_e4m3b11 fp8_e5m2 fp4 fp4_e2m1 mxfp4 deepseek_fp8".split(" ");

type Obj = Record<string, unknown>;

export function quantizationControls(config: Obj, catalog: EasyDeLCatalogResponse) {
  const wrapper = ["config", "elarge_model", "elm"].find((key) => key in config);
  const root = wrapper ? asMap(config[wrapper]) : config;
  const path = wrapper ? [wrapper, "quantization"] : ["quantization"];
  const q = asMap(root.quantization);
  const base = asMap(getAtPath(root, ["base_config", "values"]));
  const schema = catalog.elarge_schema?.sections?.quantization;
  const tensorFields = asMap(schema?.model_quantization_fields);
  const choices = asMap(tensorFields.dtype).choices;
  const offered = (list: string[]) => list.filter((item) => !Array.isArray(choices) || choices.includes(item));
  const issues: EasyDeLValidationIssue[] = [];
  const issue = (field: string, message: string, code = "invalid_value") =>
    issues.push({ path: [...path, field].filter(Boolean).join("."), code, message });
  const invalidRoot = "quantization" in root && root.quantization !== q;
  if (invalidRoot) issue("", "Quantization must be a mapping. Review the YAML.", "invalid_type");
  for (const [prefix, block, fields] of [
    ["", q, schema?.fields ?? {}],
    ["model.", asMap(q.model), tensorFields],
    ["kv_cache.", asMap(q.kv_cache), tensorFields],
  ] as const) {
    for (const key of Object.keys(block)) {
      if (key === "quant_type" || (Object.keys(fields).length && !Object.hasOwn(fields, key)))
        issue(
          prefix + key,
          "Unknown quantization field. Review the YAML; no automatic conversion was made.",
          "unknown_key",
        );
    }
  }
  if ((q.model != null || q.method != null) && (q.apply_quantization ?? q.method != null) !== true)
    issue("apply_quantization", "Set apply_quantization: true or remove the weight request in YAML.");
  if (q.apply_quantization !== undefined && typeof q.apply_quantization !== "boolean")
    issue("apply_quantization", "Expected a boolean, not a quoted value.", "invalid_type");
  for (const key of ["model", "kv_cache"]) {
    const raw = q[key];
    if (raw == null) continue;
    const tensor = asMap(raw);
    if (tensor !== raw) {
      issue(key, "Expected a quantization mapping.", "invalid_type");
      continue;
    }
    if (key === "model" && q.method != null && !("dtype" in tensor)) continue;
    const { dtype } = tensor;
    if (typeof dtype !== "string" || !offered(WEIGHTS).includes(dtype) || (key === "kv_cache" && dtype.startsWith("w")))
      issue(`${key}.dtype`, "Specify a supported dtype in YAML.", "invalid_choice");
  }
  if (q.training !== undefined && typeof q.training !== "string")
    issue("training", "Use a training preset string in YAML, not an enabled flag.", "invalid_type");
  if (typeof q.training === "string" && q.training !== "intmp" && !TRAINING.includes(q.training.toLowerCase()))
    issue("training", "Unknown training preset. Review the YAML.");
  if (q.kv_cache != null && asMap(q.kv_cache).simulate !== true)
    issue("kv_cache.simulate", "Only explicit KV simulation is supported. Review the YAML.");

  const actions = Array.isArray(config.actions) ? config.actions : [config.actions];
  const serving = actions.some((action) =>
    (typeof action === "string" ? [action] : Object.keys(asMap(action))).some((key) =>
      /^serve(r|[_-]replica)?$/i.test(key),
    ),
  );
  const incompatibleCache = serving || Boolean(base.use_sharded_kv_caching);
  if (incompatibleCache && q.kv_cache != null)
    issue("kv_cache", "KV simulation requires a compatible non-paged cache.");
  const controls = [
    {
      key: "model",
      label: "Model weight quantization",
      options: offered(WEIGHTS),
      manual:
        q.method != null ||
        "quantization_config" in base ||
        q.apply_quantization !== (q.model == null ? undefined : true) ||
        ["group_size", "linear_group_size", "linear_pattern"].some((key) => q[key] != null),
    },
    {
      key: "kv_cache",
      label: "KV cache quantization",
      options: offered(KV),
      manual: "kv_cache_quantization_config" in base || (q.kv_cache != null && asMap(q.kv_cache).simulate !== true),
      unavailable: incompatibleCache,
    },
    {
      key: "training",
      label: "Quantized training preset",
      options: TRAINING,
      manual: Object.keys(q).some((key) => key.startsWith("training_")),
    },
  ].map(({ key, label, options, manual, unavailable }) => {
    const raw = q[key];
    const tensor = asMap(raw);
    const value = key === "training" ? raw : tensor.dtype;
    const extra = Object.keys(tensor).some((k) => k !== "dtype" && !(key === "kv_cache" && k === "simulate"));
    const custom =
      invalidRoot || manual || extra || (raw != null && (typeof value !== "string" || !options.includes(value)));
    return { key, label, options, custom, unavailable, value: typeof value === "string" ? value : "" };
  });
  return { path, controls, issues };
}
