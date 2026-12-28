# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single-pass fused online-softmax Flash-DSA Triton kernels (zero Scores/Prob HBM materialization)."""

import triton
import triton.language as tl


@triton.jit
def dsa_gather_flash_fwd(
    Query,
    Latent,
    Ids,
    Out,
    Maximum,
    Denominator,
    N: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE_LOG2E: tl.constexpr,
    USE_TC: tl.constexpr,
    SPLIT_D: tl.constexpr,
    D_EXACT: tl.constexpr,
    H_EXACT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    part = tl.program_id(2)
    h_mask = h < H
    heads = row * H + h.to(tl.int64)
    batch_offset = (row // N) * S

    peak = tl.full((BH,), -float("inf"), dtype=tl.float32)
    denom = tl.zeros((BH,), dtype=tl.float32)

    if SPLIT_D:
        # D in (256, 512]: split into two 256-dim halves (BD == 256) to prevent register spilling
        # while loading Latent only ONCE per key tile for both QK and PV.
        d_lo = tl.arange(0, BD)
        d_hi = BD + tl.arange(0, BD)
        if H_EXACT and D_EXACT:
            q_lo = tl.load(Query + heads[:, None] * D + d_lo[None, :])
            q_hi = tl.load(Query + heads[:, None] * D + d_hi[None, :])
        else:
            q_lo = tl.load(Query + heads[:, None] * D + d_lo[None, :], mask=h_mask[:, None], other=0.0)
            q_hi = tl.load(
                Query + heads[:, None] * D + d_hi[None, :],
                mask=h_mask[:, None] & (d_hi[None, :] < D),
                other=0.0,
            )
        acc_lo = tl.zeros((BH, BD), dtype=tl.float32)
        acc_hi = tl.zeros((BH, BD), dtype=tl.float32)

        for block in range(part, tl.cdiv(W, BK), SPLITS):
            t = block * BK + tl.arange(0, BK)
            ids = tl.load(Ids + row * W + t, mask=t < W, other=-1)
            valid = (ids >= 0) & (ids < S)
            if tl.max(valid.to(tl.int32), axis=0) > 0:
                safe_ids = tl.minimum(tl.maximum(ids, 0), S - 1)
                keys = batch_offset + safe_ids.to(tl.int64)
                k_lo = tl.load(Latent + keys[:, None] * D + d_lo[None, :], mask=valid[:, None], other=0.0)
                if D_EXACT:
                    k_hi = tl.load(Latent + keys[:, None] * D + d_hi[None, :], mask=valid[:, None], other=0.0)
                else:
                    k_hi = tl.load(
                        Latent + keys[:, None] * D + d_hi[None, :],
                        mask=valid[:, None] & (d_hi[None, :] < D),
                        other=0.0,
                    )

                if USE_TC:
                    score = tl.dot(q_lo, tl.trans(k_lo))
                    score = tl.dot(q_hi, tl.trans(k_hi), acc=score)
                else:
                    score = tl.dot(q_lo, tl.trans(k_lo), input_precision="ieee")
                    score = tl.dot(q_hi, tl.trans(k_hi), acc=score, input_precision="ieee")
                score = tl.where(valid[None, :], score * SCALE_LOG2E, -float("inf"))

                new_peak = tl.maximum(peak, tl.max(score, axis=1))
                shift = tl.where(new_peak == -float("inf"), 0.0, new_peak)
                alpha = tl.math.exp2(peak - shift)
                p = tl.math.exp2(score - shift[:, None])
                denom = denom * alpha + tl.sum(p, axis=1)

                if USE_TC:
                    p_hi = p.to(q_lo.dtype)
                    p_lo = (p - p_hi.to(tl.float32)).to(q_lo.dtype)
                    acc_lo = tl.dot(p_hi, k_lo, acc=acc_lo * alpha[:, None])
                    acc_lo = tl.dot(p_lo, k_lo, acc=acc_lo)
                    acc_hi = tl.dot(p_hi, k_hi, acc=acc_hi * alpha[:, None])
                    acc_hi = tl.dot(p_lo, k_hi, acc=acc_hi)
                else:
                    acc_lo = tl.dot(p, k_lo, acc=acc_lo * alpha[:, None], input_precision="ieee")
                    acc_hi = tl.dot(p, k_hi, acc=acc_hi * alpha[:, None], input_precision="ieee")
                peak = new_peak

        if SPLITS == 1:
            safe_denom = tl.where(denom > 0.0, denom, 1.0)
            out_lo = (acc_lo / safe_denom[:, None]).to(Out.dtype.element_ty)
            out_hi = (acc_hi / safe_denom[:, None]).to(Out.dtype.element_ty)
            if H_EXACT and D_EXACT:
                tl.store(Out + heads[:, None] * D + d_lo[None, :], out_lo)
                tl.store(Out + heads[:, None] * D + d_hi[None, :], out_hi)
            else:
                tl.store(Out + heads[:, None] * D + d_lo[None, :], out_lo, mask=h_mask[:, None])
                tl.store(
                    Out + heads[:, None] * D + d_hi[None, :],
                    out_hi,
                    mask=h_mask[:, None] & (d_hi[None, :] < D),
                )
        else:
            offset = heads * SPLITS + part
            if H_EXACT:
                tl.store(Maximum + offset, peak)
                tl.store(Denominator + offset, denom)
            else:
                tl.store(Maximum + offset, peak, mask=h_mask)
                tl.store(Denominator + offset, denom, mask=h_mask)
            if H_EXACT and D_EXACT:
                tl.store(Out + offset[:, None] * D + d_lo[None, :], acc_lo)
                tl.store(Out + offset[:, None] * D + d_hi[None, :], acc_hi)
            else:
                tl.store(Out + offset[:, None] * D + d_lo[None, :], acc_lo, mask=h_mask[:, None])
                tl.store(
                    Out + offset[:, None] * D + d_hi[None, :],
                    acc_hi,
                    mask=h_mask[:, None] & (d_hi[None, :] < D),
                )
    else:
        # D <= 256: single register tile covers the full head dimension.
        d = tl.arange(0, BD)
        d_mask = d < D
        if H_EXACT and D_EXACT:
            q = tl.load(Query + heads[:, None] * D + d[None, :])
        else:
            q = tl.load(Query + heads[:, None] * D + d[None, :], mask=h_mask[:, None] & d_mask[None, :], other=0.0)
        acc = tl.zeros((BH, BD), dtype=tl.float32)

        for block in range(part, tl.cdiv(W, BK), SPLITS):
            t = block * BK + tl.arange(0, BK)
            ids = tl.load(Ids + row * W + t, mask=t < W, other=-1)
            valid = (ids >= 0) & (ids < S)
            if tl.max(valid.to(tl.int32), axis=0) > 0:
                safe_ids = tl.minimum(tl.maximum(ids, 0), S - 1)
                keys = batch_offset + safe_ids.to(tl.int64)
                if D_EXACT:
                    kv = tl.load(Latent + keys[:, None] * D + d[None, :], mask=valid[:, None], other=0.0)
                else:
                    kv = tl.load(
                        Latent + keys[:, None] * D + d[None, :],
                        mask=valid[:, None] & d_mask[None, :],
                        other=0.0,
                    )

                if USE_TC:
                    score = tl.dot(q, tl.trans(kv))
                else:
                    score = tl.dot(q, tl.trans(kv), input_precision="ieee")
                score = tl.where(valid[None, :], score * SCALE_LOG2E, -float("inf"))

                new_peak = tl.maximum(peak, tl.max(score, axis=1))
                shift = tl.where(new_peak == -float("inf"), 0.0, new_peak)
                alpha = tl.math.exp2(peak - shift)
                p = tl.math.exp2(score - shift[:, None])
                denom = denom * alpha + tl.sum(p, axis=1)

                if USE_TC:
                    p_hi = p.to(q.dtype)
                    p_lo = (p - p_hi.to(tl.float32)).to(q.dtype)
                    acc = tl.dot(p_hi, kv, acc=acc * alpha[:, None])
                    acc = tl.dot(p_lo, kv, acc=acc)
                else:
                    acc = tl.dot(p, kv, acc=acc * alpha[:, None], input_precision="ieee")
                peak = new_peak

        if SPLITS == 1:
            safe_denom = tl.where(denom > 0.0, denom, 1.0)
            out_tile = (acc / safe_denom[:, None]).to(Out.dtype.element_ty)
            if H_EXACT and D_EXACT:
                tl.store(Out + heads[:, None] * D + d[None, :], out_tile)
            else:
                tl.store(Out + heads[:, None] * D + d[None, :], out_tile, mask=h_mask[:, None] & d_mask[None, :])
        else:
            offset = heads * SPLITS + part
            if H_EXACT:
                tl.store(Maximum + offset, peak)
                tl.store(Denominator + offset, denom)
            else:
                tl.store(Maximum + offset, peak, mask=h_mask)
                tl.store(Denominator + offset, denom, mask=h_mask)
            if H_EXACT and D_EXACT:
                tl.store(Out + offset[:, None] * D + d[None, :], acc)
            else:
                tl.store(Out + offset[:, None] * D + d[None, :], acc, mask=h_mask[:, None] & d_mask[None, :])


@triton.jit
def dsa_gather_splitk_reduce(
    Numerator,
    Maximum,
    Denominator,
    Out,
    D: tl.constexpr,
    BD: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
):
    row_head = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, SPLITS_PAD)
    s_mask = s < SPLITS
    stat_base = row_head * SPLITS
    peaks = tl.load(Maximum + stat_base + s, mask=s_mask, other=-float("inf"))
    denoms = tl.load(Denominator + stat_base + s, mask=s_mask, other=0.0)
    gmax = tl.max(peaks, axis=0)
    shift = tl.where(gmax == -float("inf"), 0.0, gmax)
    weights = tl.where(s_mask, tl.math.exp2(peaks - shift), 0.0)
    total_denom = tl.sum(denoms * weights, axis=0)
    inv_denom = tl.where(total_denom > 0.0, 1.0 / tl.where(total_denom > 0.0, total_denom, 1.0), 0.0)

    d = tl.arange(0, BD)
    d_mask = d < D
    acc = tl.zeros((BD,), dtype=tl.float32)
    num_base = row_head * SPLITS * D
    for split_idx in range(SPLITS):
        peak_s = tl.load(Maximum + stat_base + split_idx)
        if peak_s > -float("inf"):
            w_s = tl.math.exp2(peak_s - shift)
            part_v = tl.load(Numerator + num_base + split_idx * D + d, mask=d_mask, other=0.0)
            acc += w_s * part_v
    tl.store(Out + row_head * D + d, (acc * inv_denom).to(Out.dtype.element_ty), mask=d_mask)
