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

"""Split-key online softmax over physical MLA pages with split-D register tiling and empty-pool skipping."""

import triton
import triton.language as tl


@triton.jit
def _paged_mla(
    Query,
    QueryPE,
    Cache,
    Tables,
    Sequence,
    Position,
    Selected,
    Numerator,
    Maximum,
    Denominator,
    H: tl.constexpr,
    L: tl.constexpr,
    L_HALF: tl.constexpr,
    R: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    PAGE: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    SCALE_RAW: tl.constexpr,
    SCALE_LOG2E: tl.constexpr,
    USE_WINDOW: tl.constexpr,
    WINDOW: tl.constexpr,
    USE_SOFT_CAP: tl.constexpr,
    SOFT_CAP: tl.constexpr,
    OUT_SCALE: tl.constexpr,
    IS_BF16: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
    FAST_POOLED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = row * H + tl.program_id(1) * BH + tl.arange(0, BH)
    part = tl.program_id(2)
    table_base = tl.load(Sequence + row).to(tl.int64) * TABLE_WIDTH
    pos = tl.load(Position + row)

    d_lo = tl.arange(0, L_HALF)
    d_hi = L_HALF + tl.arange(0, L_HALF)
    r = tl.arange(0, R)

    q_lo = tl.load(Query + heads[:, None] * L + d_lo[None, :])
    q_hi = tl.load(Query + heads[:, None] * L + d_hi[None, :])
    qr = tl.load(QueryPE + heads[:, None] * R + r[None, :])

    peak = tl.full((BH,), -float("inf"), tl.float32)
    denom = tl.zeros((BH,), tl.float32)
    acc_lo = tl.zeros((BH, L_HALF), tl.float32)
    acc_hi = tl.zeros((BH, L_HALF), tl.float32)

    cap_f = SOFT_CAP + 0.0
    scale_raw_f = SCALE_RAW + 0.0
    scale_log2e_f = SCALE_LOG2E + 0.0
    out_scale_f = OUT_SCALE + 0.0
    low_ty = tl.bfloat16 if IS_BF16 else tl.float16

    if pos >= 0:
        min_tok = tl.maximum(pos - WINDOW + 1, 0) if USE_WINDOW else 0
        if FAST_POOLED:
            # CHUNK == PAGE: resolve each pool and physical page once per scalar slot,
            # skip empty/out-of-range pools before any KV load, and issue contiguous page loads.
            max_pool = pos // PAGE
            min_pool = min_tok // PAGE if USE_WINDOW else 0
            t_off = tl.arange(0, PAGE)
            tail_count = (pos % PAGE) + 1
            for slot in range(part, WIDTH, SPLITS):
                pool_id = tl.load(Selected + row * WIDTH + slot)
                if (pool_id >= min_pool) & (pool_id <= max_pool) & (pool_id < TABLE_WIDTH):
                    phys_page = tl.load(Tables + table_base + pool_id)
                    if (phys_page >= 0) & (phys_page < NUM_PAGES):
                        if USE_WINDOW:
                            is_partial = (pool_id == max_pool) | (pool_id == min_pool)
                        else:
                            is_partial = pool_id == max_pool
                        page_base = phys_page.to(tl.int64) * PAGE * STRIDE
                        row_ptrs = page_base + t_off[:, None].to(tl.int64) * STRIDE
                        if is_partial:
                            if USE_WINDOW:
                                tok_pos = pool_id.to(tl.int64) * PAGE + t_off.to(tl.int64)
                                tok_valid = (tok_pos <= pos) & (tok_pos >= min_tok)
                            else:
                                tok_valid = t_off < tail_count
                            k_lo = tl.load(Cache + row_ptrs + d_lo[None, :], mask=tok_valid[:, None], other=0.0)
                            k_hi = tl.load(Cache + row_ptrs + d_hi[None, :], mask=tok_valid[:, None], other=0.0)
                            kr = tl.load(Cache + row_ptrs + L + r[None, :], mask=tok_valid[:, None], other=0.0)
                        else:
                            k_lo = tl.load(Cache + row_ptrs + d_lo[None, :])
                            k_hi = tl.load(Cache + row_ptrs + d_hi[None, :])
                            kr = tl.load(Cache + row_ptrs + L + r[None, :])

                        score = tl.dot(q_lo, tl.trans(k_lo))
                        score = tl.dot(q_hi, tl.trans(k_hi), acc=score)
                        score = tl.dot(qr, tl.trans(kr), acc=score)
                        if USE_SOFT_CAP:
                            x = (score * scale_raw_f) / cap_f
                            e_val = tl.math.exp2(-2.0 * tl.abs(x) * 1.4426950408889634)
                            t_val = (1.0 - e_val) / (1.0 + e_val)
                            tanh_x = tl.where(x >= 0.0, t_val, -t_val)
                            score = (cap_f * tanh_x) * 1.4426950408889634
                        else:
                            score = score * scale_log2e_f
                        if is_partial:
                            if USE_WINDOW:
                                tok_pos = pool_id.to(tl.int64) * PAGE + t_off.to(tl.int64)
                                tok_valid = (tok_pos <= pos) & (tok_pos >= min_tok)
                            else:
                                tok_valid = t_off < tail_count
                            score = tl.where(tok_valid[None, :], score, -float("inf"))

                        new_peak = tl.maximum(peak, tl.max(score, axis=1))
                        shift = tl.where(new_peak == -float("inf"), 0.0, new_peak)
                        alpha = tl.math.exp2(peak - shift)
                        p = tl.math.exp2(score - shift[:, None])
                        denom = denom * alpha + tl.sum(p, axis=1)
                        p_hi = p.to(low_ty)
                        acc_lo = tl.dot(p_hi, k_lo, acc=acc_lo * alpha[:, None])
                        acc_hi = tl.dot(p_hi, k_hi, acc=acc_hi * alpha[:, None])
                        if IS_BF16:
                            p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
                            acc_lo = tl.dot(p_lo, k_lo, acc=acc_lo)
                            acc_hi = tl.dot(p_lo, k_hi, acc=acc_hi)
                        peak = new_peak
        else:
            # General token-selected (CHUNK == 1) and arbitrary CHUNK != PAGE path.
            for block in range(part, tl.cdiv(WIDTH * CHUNK, BK), SPLITS):
                i = block * BK + tl.arange(0, BK)
                slot = i // CHUNK
                selected = tl.load(Selected + row * WIDTH + slot, mask=slot < WIDTH, other=-1)
                if CHUNK == 1:
                    tok = selected
                    valid = (tok >= min_tok) & (tok <= pos)
                else:
                    # Widen before expansion so invalid large pool IDs cannot wrap in int32.
                    tok = selected.to(tl.int64) * CHUNK + i % CHUNK
                    valid = (selected >= 0) & (selected <= pos // CHUNK) & (tok >= min_tok) & (tok <= pos)

                if tl.max(valid.to(tl.int32), axis=0) > 0:
                    safe = tl.where(valid, tok, 0)
                    logical = safe // PAGE
                    valid = valid & (logical < TABLE_WIDTH)
                    page = tl.load(Tables + table_base + tl.where(valid, logical, 0), mask=valid, other=-1)
                    valid = valid & (page >= 0) & (page < NUM_PAGES)
                    if tl.max(valid.to(tl.int32), axis=0) > 0:
                        # Clamp only the address: Triton 3.6 can give the pooled page and select mask
                        # different slice layouts.
                        page = tl.minimum(tl.maximum(page, 0), NUM_PAGES - 1)
                        base = (page.to(tl.int64) * PAGE + (safe % PAGE).to(tl.int64)) * STRIDE
                        k_lo = tl.load(Cache + base[:, None] + d_lo[None, :], mask=valid[:, None], other=0.0)
                        k_hi = tl.load(Cache + base[:, None] + d_hi[None, :], mask=valid[:, None], other=0.0)
                        kr = tl.load(Cache + base[:, None] + L + r[None, :], mask=valid[:, None], other=0.0)

                        score = tl.dot(q_lo, tl.trans(k_lo))
                        score = tl.dot(q_hi, tl.trans(k_hi), acc=score)
                        score = tl.dot(qr, tl.trans(kr), acc=score)
                        if USE_SOFT_CAP:
                            x = (score * scale_raw_f) / cap_f
                            e_val = tl.math.exp2(-2.0 * tl.abs(x) * 1.4426950408889634)
                            t_val = (1.0 - e_val) / (1.0 + e_val)
                            tanh_x = tl.where(x >= 0.0, t_val, -t_val)
                            scaled = (cap_f * tanh_x) * 1.4426950408889634
                        else:
                            scaled = score * scale_log2e_f
                        score = tl.where(valid[None, :], scaled, -float("inf"))

                        new_peak = tl.maximum(peak, tl.max(score, axis=1))
                        shift = tl.where(new_peak == -float("inf"), 0.0, new_peak)
                        alpha = tl.math.exp2(peak - shift)
                        p = tl.math.exp2(score - shift[:, None])
                        denom = denom * alpha + tl.sum(p, axis=1)
                        p_hi = p.to(low_ty)
                        acc_lo = tl.dot(p_hi, k_lo, acc=acc_lo * alpha[:, None])
                        acc_hi = tl.dot(p_hi, k_hi, acc=acc_hi * alpha[:, None])
                        if IS_BF16:
                            p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
                            acc_lo = tl.dot(p_lo, k_lo, acc=acc_lo)
                            acc_hi = tl.dot(p_lo, k_hi, acc=acc_hi)
                        peak = new_peak

    if SPLITS == 1:
        inv_denom = tl.where(denom > 0.0, out_scale_f / tl.where(denom > 0.0, denom, 1.0), 0.0)
        acc_lo = acc_lo * inv_denom[:, None]
        acc_hi = acc_hi * inv_denom[:, None]
        tl.store(Numerator + heads[:, None] * L + d_lo[None, :], acc_lo.to(low_ty))
        tl.store(Numerator + heads[:, None] * L + d_hi[None, :], acc_hi.to(low_ty))
    else:
        offset = heads * SPLITS + part
        tl.store(Maximum + offset, peak)
        tl.store(Denominator + offset, denom)
        tl.store(Numerator + offset[:, None] * L + d_lo[None, :], acc_lo)
        tl.store(Numerator + offset[:, None] * L + d_hi[None, :], acc_hi)


@triton.jit
def _paged_mla_reduce(
    Numerator,
    Maximum,
    Denominator,
    Out,
    L: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    OUT_SCALE: tl.constexpr,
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
    out_scale_f = OUT_SCALE + 0.0
    inv_denom = tl.where(total_denom > 0.0, out_scale_f / tl.where(total_denom > 0.0, total_denom, 1.0), 0.0)

    d = tl.arange(0, L)
    acc = tl.zeros((L,), dtype=tl.float32)
    num_base = row_head * SPLITS * L
    for split_idx in range(SPLITS):
        peak_s = tl.load(Maximum + stat_base + split_idx)
        if peak_s > -float("inf"):
            w_s = tl.math.exp2(peak_s - shift)
            part_v = tl.load(Numerator + num_base + split_idx * L + d)
            acc += w_s * part_v
    tl.store(Out + row_head * L + d, (acc * inv_denom).to(Out.dtype.element_ty))
