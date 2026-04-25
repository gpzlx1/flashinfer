"""
Triton implementations of Flash Attention with Skip-Softmax.
Supports GQA: Q = [bsz, num_qo_heads, seqlen, dim]
              K = [bsz, num_kv_heads, seqlen, dim]
              V = [bsz, num_kv_heads, seqlen, dim]

V1: Original per-element criterion  skip if exp(lmax - gmax) < tau
V4: l-fraction criterion            skip if K*exp(lmax - gmax) < tau * l
"""

import math
import torch
import triton
import triton.language as tl


# ===========================================================================
# V1 — Original Skip-Softmax (per-element criterion, GQA)
# ===========================================================================

@triton.jit
def _flash_attn_skip_v1_fwd(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    TotalBlocks_ptr, ComputedBlocks_ptr, SkippedBlocks_ptr,
    q_len, kv_len, dim, num_qo_heads, num_kv_heads,
    softmax_scale, tau,
    stride_q_bsz, stride_q_head, stride_q_seq, stride_q_dim,
    stride_k_bsz, stride_k_head, stride_k_seq, stride_k_dim,
    stride_v_bsz, stride_v_head, stride_v_seq, stride_v_dim,
    stride_o_bsz, stride_o_head, stride_o_seq, stride_o_dim,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    # ---- program id ----------------------------------------------------------
    pid_bh = tl.program_id(0)          # index into [bsz * num_qo_heads]
    pid_q  = tl.program_id(1)          # Q-block index

    bsz_id  = pid_bh // num_qo_heads
    qo_head = pid_bh % num_qo_heads

    # GQA: map QO head → KV head
    group_size = num_qo_heads // num_kv_heads
    kv_head = qo_head // group_size

    # Pointers to this (batch, head) slice.
    q_base = Q_ptr + bsz_id * stride_q_bsz + qo_head * stride_q_head
    k_base = K_ptr + bsz_id * stride_k_bsz + kv_head * stride_k_head
    v_base = V_ptr + bsz_id * stride_v_bsz + kv_head * stride_v_head
    o_base = O_ptr + bsz_id * stride_o_bsz + qo_head * stride_o_head

    # ---- load Q tile ---------------------------------------------------------
    q_start = pid_q * BLOCK_M
    q_offs = q_start + tl.arange(0, BLOCK_M)
    d_offs = tl.arange(0, BLOCK_D)
    q_valid = q_offs < q_len
    d_valid = d_offs < dim
    q_ptrs = q_base + q_offs[:, None] * stride_q_seq + d_offs[None, :] * stride_q_dim
    q = tl.load(q_ptrs, mask=q_valid[:, None] & d_valid[None, :], other=0.0)

    # ---- running statistics --------------------------------------------------
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    m_i = tl.where(q_valid, m_i, 0.0)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    # ---- per-block counters --------------------------------------------------
    total_blocks    = tl.zeros([1], dtype=tl.int32)
    computed_blocks = tl.zeros([1], dtype=tl.int32)
    skipped_blocks  = tl.zeros([1], dtype=tl.int32)
    num_kv_blocks = (kv_len + BLOCK_N - 1) // BLOCK_N
    if CAUSAL:
        # Match tiled_attention_triton statistics domain:
        # only count KV blocks visible to this q-tile.
        T_c_eff = tl.minimum((q_start + BLOCK_M - 1) // BLOCK_N + 1, num_kv_blocks)
    else:
        T_c_eff = num_kv_blocks

    # ---- main KV loop --------------------------------------------------------
    for kv_idx in range(T_c_eff):
        kv_start = kv_idx * BLOCK_N
        total_blocks += 1
        kv_offs = kv_start + tl.arange(0, BLOCK_N)
        kv_valid = kv_offs < kv_len

        k_ptrs = k_base + kv_offs[:, None] * stride_k_seq + d_offs[None, :] * stride_k_dim
        v_ptrs = v_base + kv_offs[:, None] * stride_v_seq + d_offs[None, :] * stride_v_dim
        k = tl.load(k_ptrs, mask=kv_valid[:, None] & d_valid[None, :], other=0.0)
        v = tl.load(v_ptrs, mask=kv_valid[:, None] & d_valid[None, :], other=0.0)

        # ---- BMM1 ------------------------------------------------------------
        qk = tl.dot(q, tl.trans(k)) * softmax_scale

        # ---- causal mask ----------------------------------------------------
        qk = tl.where(kv_valid[None, :], qk, float("-inf"))
        if CAUSAL:
            mask = q_offs[:, None] >= kv_offs[None, :]
            qk = tl.where(mask, qk, float("-inf"))
        qk = tl.where(q_valid[:, None], qk, float("-inf"))

        # ---- local max ------------------------------------------------------
        m_local = tl.max(qk, axis=1)
        m_local = tl.where(q_valid, m_local, float("-inf"))

        # ---- V1 skip criterion -----------------------------------------------
        #   skip if exp(m_local - m_global) < tau  for ALL rows
        can_skip = tl.exp(m_local - m_i) < tau      # per-row bool
        can_skip = tl.where(q_valid, can_skip, True)
        do_skip = tl.min(can_skip.to(tl.int32))     # 1 if all rows agree

        # ---- softmax + BMM2 (only if not skipped) ----------------------------
        if do_skip == 0:
            computed_blocks += 1
            m_new = tl.maximum(m_i, m_local)
            m_new = tl.where(q_valid, m_new, 0.0)
            p = tl.exp(qk - m_new[:, None])
            p = tl.where(q_valid[:, None], p, 0.0)

            correction = tl.exp(m_i - m_new)
            correction = tl.where(q_valid, correction, 0.0)
            l_i = l_i * correction + tl.sum(p, axis=1)
            m_i = m_new

            acc = acc * correction[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc)
        else:
            skipped_blocks += 1

    # ---- final output --------------------------------------------------------
    l_safe = tl.where(q_valid, l_i, 1.0)
    acc = acc / l_safe[:, None]
    o_ptrs = o_base + q_offs[:, None] * stride_o_seq + d_offs[None, :] * stride_o_dim
    tl.store(o_ptrs, acc.to(q.dtype), mask=q_valid[:, None] & d_valid[None, :])

    # ---- store per-block stats -----------------------------------------------
    num_q_blocks = (q_len + BLOCK_M - 1) // BLOCK_M
    stat_idx = pid_bh * num_q_blocks + pid_q
    tl.atomic_add(TotalBlocks_ptr    + stat_idx, tl.sum(total_blocks).to(tl.int32))
    tl.atomic_add(ComputedBlocks_ptr + stat_idx, tl.sum(computed_blocks).to(tl.int32))
    tl.atomic_add(SkippedBlocks_ptr  + stat_idx, tl.sum(skipped_blocks).to(tl.int32))


# ===========================================================================
# V4 — l-Fraction Skip-Softmax (exp-space, GQA)
# ===========================================================================

@triton.jit
def _flash_attn_skip_v4_fwd(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    TotalBlocks_ptr, ComputedBlocks_ptr, SkippedBlocks_ptr,
    q_len, kv_len, dim, num_qo_heads, num_kv_heads,
    softmax_scale, tau, local_b,
    stride_q_bsz, stride_q_head, stride_q_seq, stride_q_dim,
    stride_k_bsz, stride_k_head, stride_k_seq, stride_k_dim,
    stride_v_bsz, stride_v_head, stride_v_seq, stride_v_dim,
    stride_o_bsz, stride_o_head, stride_o_seq, stride_o_dim,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    """
    V4 l-Fraction Skip-Softmax (exp-space, using running l).

    Criterion:  K * exp(m_local - m_global)  <  tau * l
    K=2 empirical constant absorbed into tau on the host side.
    """
    # ---- program id ----------------------------------------------------------
    pid_bh = tl.program_id(0)
    pid_q  = tl.program_id(1)

    bsz_id  = pid_bh // num_qo_heads
    qo_head = pid_bh % num_qo_heads

    # GQA mapping
    group_size = num_qo_heads // num_kv_heads
    kv_head = qo_head // group_size

    q_base = Q_ptr + bsz_id * stride_q_bsz + qo_head * stride_q_head
    k_base = K_ptr + bsz_id * stride_k_bsz + kv_head * stride_k_head
    v_base = V_ptr + bsz_id * stride_v_bsz + kv_head * stride_v_head
    o_base = O_ptr + bsz_id * stride_o_bsz + qo_head * stride_o_head

    # ---- load Q tile ---------------------------------------------------------
    q_start = pid_q * BLOCK_M
    q_offs = q_start + tl.arange(0, BLOCK_M)
    d_offs = tl.arange(0, BLOCK_D)
    q_valid = q_offs < q_len
    d_valid = d_offs < dim
    q_ptrs = q_base + q_offs[:, None] * stride_q_seq + d_offs[None, :] * stride_q_dim
    q = tl.load(q_ptrs, mask=q_valid[:, None] & d_valid[None, :], other=0.0)

    # ---- running statistics --------------------------------------------------
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    m_i = tl.where(q_valid, m_i, 0.0)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    # ---- per-block counters --------------------------------------------------
    total_blocks    = tl.zeros([1], dtype=tl.int32)
    computed_blocks = tl.zeros([1], dtype=tl.int32)
    skipped_blocks  = tl.zeros([1], dtype=tl.int32)
    num_kv_blocks = (kv_len + BLOCK_N - 1) // BLOCK_N
    if CAUSAL:
        # Match tiled_attention_triton statistics domain:
        # only count KV blocks visible to this q-tile.
        T_c_eff = tl.minimum((q_start + BLOCK_M - 1) // BLOCK_N + 1, num_kv_blocks)
    else:
        T_c_eff = num_kv_blocks
    local_b_eff = tl.maximum(local_b, 0)
    local_count = tl.minimum(local_b_eff, T_c_eff)
    head_count = T_c_eff - local_count

    # ---- main KV loop --------------------------------------------------------
    for kv_iter in range(T_c_eff):
        kv_iter_t = tl.full([], kv_iter, dtype=tl.int32)
        # Reordered scan: tail local_b blocks first, then from block 0.
        kv_idx = tl.where(
            kv_iter_t < local_count,
            head_count + kv_iter_t,
            kv_iter_t - local_count,
        )
        kv_start = kv_idx * BLOCK_N
        total_blocks += 1
        kv_offs = kv_start + tl.arange(0, BLOCK_N)
        kv_valid = kv_offs < kv_len

        k_ptrs = k_base + kv_offs[:, None] * stride_k_seq + d_offs[None, :] * stride_k_dim
        v_ptrs = v_base + kv_offs[:, None] * stride_v_seq + d_offs[None, :] * stride_v_dim
        k = tl.load(k_ptrs, mask=kv_valid[:, None] & d_valid[None, :], other=0.0)
        v = tl.load(v_ptrs, mask=kv_valid[:, None] & d_valid[None, :], other=0.0)

        # ---- BMM1 ------------------------------------------------------------
        qk = tl.dot(q, tl.trans(k)) * softmax_scale

        # ---- causal mask ----------------------------------------------------
        qk = tl.where(kv_valid[None, :], qk, float("-inf"))
        if CAUSAL:
            mask = q_offs[:, None] >= kv_offs[None, :]
            qk = tl.where(mask, qk, float("-inf"))
        qk = tl.where(q_valid[:, None], qk, float("-inf"))

        # ---- local max ------------------------------------------------------
        m_local = tl.max(qk, axis=1)
        m_local = tl.where(q_valid, m_local, float("-inf"))

        # ---- V4 l-fraction skip criterion (exp-space) ------------------------
        #  contrib = exp(m_local - m_global)  <  tau * l    for ALL rows
        #  (K=2 factor absorbed into tau on the host side)
        contrib = tl.exp(m_local - m_i) * 2               # [BLOCK_M], ≤ 1
        can_skip = contrib < (tau * l_i)               # per-row
        can_skip = tl.where(q_valid, can_skip, True)
        do_skip = tl.min(can_skip.to(tl.int32))

        # ---- softmax + BMM2 (only if not skipped) ----------------------------
        if do_skip == 0:
            computed_blocks += 1
            m_new = tl.maximum(m_i, m_local)
            m_new = tl.where(q_valid, m_new, 0.0)
            p = tl.exp(qk - m_new[:, None])
            p = tl.where(q_valid[:, None], p, 0.0)

            correction = tl.exp(m_i - m_new)
            correction = tl.where(q_valid, correction, 0.0)
            l_i = l_i * correction + tl.sum(p, axis=1)
            m_i = m_new

            acc = acc * correction[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc)
        else:
            skipped_blocks += 1

    # ---- final output --------------------------------------------------------
    l_safe = tl.where(q_valid, l_i, 1.0)
    acc = acc / l_safe[:, None]
    o_ptrs = o_base + q_offs[:, None] * stride_o_seq + d_offs[None, :] * stride_o_dim
    tl.store(o_ptrs, acc.to(q.dtype), mask=q_valid[:, None] & d_valid[None, :])

    # ---- store per-block stats -----------------------------------------------
    num_q_blocks = (q_len + BLOCK_M - 1) // BLOCK_M
    stat_idx = pid_bh * num_q_blocks + pid_q
    tl.atomic_add(TotalBlocks_ptr    + stat_idx, tl.sum(total_blocks).to(tl.int32))
    tl.atomic_add(ComputedBlocks_ptr + stat_idx, tl.sum(computed_blocks).to(tl.int32))
    tl.atomic_add(SkippedBlocks_ptr  + stat_idx, tl.sum(skipped_blocks).to(tl.int32))


# ===========================================================================
# Python wrappers
# ===========================================================================

def _make_stats_tensors(bsz, num_qo_heads, num_q_blocks, device):
    shape = (bsz * num_qo_heads, num_q_blocks)
    return (
        torch.zeros(shape, dtype=torch.int32, device=device),
        torch.zeros(shape, dtype=torch.int32, device=device),
        torch.zeros(shape, dtype=torch.int32, device=device),
    )


def _summarize_stats(total_blk, comp_blk, skip_blk):
    total = int(total_blk.sum().item())
    computed = int(comp_blk.sum().item())
    skipped = int(skip_blk.sum().item())
    if total < 0:
        total = 0
    if computed < 0:
        computed = 0
    if skipped < 0 or computed + skipped != total:
        skipped = max(total - computed, 0)
    return {
        "total_blocks": total,
        "computed_blocks": computed,
        "skipped_blocks": skipped,
        "skip_ratio": (skipped / total) if total > 0 else 0.0,
    }


def _format_stats(stats):
    total = stats["total_blocks"]
    computed = stats["computed_blocks"]
    skipped = stats["skipped_blocks"]
    if total <= 0:
        return "total=0  computed=0 (0.0%)  skipped=0 (0.0%)  skip_rate=0.00%"
    return (f"total={total}  computed={computed} ({100*computed/total:.1f}%)  "
            f"skipped={skipped} ({100*skipped/total:.1f}%)  "
            f"skip_rate={skipped/total*100:.2f}%")


def flash_attn_skip_v1(
    q: torch.Tensor,                 # [bsz, num_qo_heads, q_len, dim]
    k: torch.Tensor,                 # [bsz, num_kv_heads, kv_len, dim]
    v: torch.Tensor,                 # [bsz, num_kv_heads, kv_len, dim]
    tau: float = 0.0,
    causal: bool = True,
    return_stats: bool = False,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
):
    """
    V1 Skip-Softmax Flash Attention (GQA).

    Args:
        q:   [bsz, num_qo_heads, q_len, dim]
        k:   [bsz, num_kv_heads, kv_len, dim]
        v:   [bsz, num_kv_heads, kv_len, dim]
        tau: dimensionless threshold. 0 = disable.
        return_stats: if True, also returns a stats dict.

    Returns:
        o: [bsz, num_qo_heads, seqlen, dim]
        stats: dict (only if return_stats=True), aligned with tiled_attention_triton
    """
    bsz, num_qo_heads, q_len, dim = q.shape
    bsz_k, num_kv_heads, kv_len, dim_k = k.shape
    bsz_v, num_kv_heads_v, kv_len_v, dim_v = v.shape
    assert bsz_k == bsz and bsz_v == bsz, "Batch size mismatch among q/k/v"
    assert num_kv_heads_v == num_kv_heads, "k/v num_kv_heads mismatch"
    assert kv_len_v == kv_len, "k/v sequence length mismatch"
    assert dim_k == dim and dim_v == dim, "q/k/v head_dim mismatch"
    assert num_qo_heads % num_kv_heads == 0, "GQA requires num_qo_heads % num_kv_heads == 0"

    softmax_scale = 1.0 / math.sqrt(dim)
    o = torch.empty_like(q)

    num_q_blocks = triton.cdiv(q_len, BLOCK_M)
    grid = (bsz * num_qo_heads, num_q_blocks)
    BLOCK_D = min(triton.next_power_of_2(dim), 128)

    total_blk, comp_blk, skip_blk = _make_stats_tensors(bsz, num_qo_heads, num_q_blocks, q.device)

    _flash_attn_skip_v1_fwd[grid](
        q, k, v, o,
        total_blk, comp_blk, skip_blk,
        q_len, kv_len, dim, num_qo_heads, num_kv_heads, softmax_scale, tau,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, CAUSAL=causal,
    )
    if return_stats:
        return o, _summarize_stats(total_blk, comp_blk, skip_blk)
    return o


def flash_attn_skip_v4(
    q: torch.Tensor,                 # [bsz, num_qo_heads, q_len, dim]
    k: torch.Tensor,                 # [bsz, num_kv_heads, kv_len, dim]
    v: torch.Tensor,                 # [bsz, num_kv_heads, kv_len, dim]
    tau: float = 0.0,
    causal: bool = True,
    return_stats: bool = False,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
    local_b: int = 0,
):
    """
    V4 l-Fraction Skip-Softmax Flash Attention (GQA, exp-space).

    tau is pre-divided by K=2 on the host (matching CUDA logic).
    local_b controls reordered scan:
      process last local_b visible blocks first, then scan from block 0.
    """
    bsz, num_qo_heads, q_len, dim = q.shape
    bsz_k, num_kv_heads, kv_len, dim_k = k.shape
    bsz_v, num_kv_heads_v, kv_len_v, dim_v = v.shape
    assert bsz_k == bsz and bsz_v == bsz, "Batch size mismatch among q/k/v"
    assert num_kv_heads_v == num_kv_heads, "k/v num_kv_heads mismatch"
    assert kv_len_v == kv_len, "k/v sequence length mismatch"
    assert dim_k == dim and dim_v == dim, "q/k/v head_dim mismatch"
    assert num_qo_heads % num_kv_heads == 0

    softmax_scale = 1.0 / math.sqrt(dim)
    o = torch.empty_like(q)

    num_q_blocks = triton.cdiv(q_len, BLOCK_M)
    grid = (bsz * num_qo_heads, num_q_blocks)
    BLOCK_D = min(triton.next_power_of_2(dim), 128)

    total_blk, comp_blk, skip_blk = _make_stats_tensors(bsz, num_qo_heads, num_q_blocks, q.device)

    # Pre-divide tau by K=2 (matching CUDA runner logic)
    tau_k = tau * 0.5

    _flash_attn_skip_v4_fwd[grid](
        q, k, v, o,
        total_blk, comp_blk, skip_blk,
        q_len, kv_len, dim, num_qo_heads, num_kv_heads, softmax_scale, tau_k, local_b,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, CAUSAL=causal,
    )
    if return_stats:
        return o, _summarize_stats(total_blk, comp_blk, skip_blk)
    return o


# ===========================================================================
# Test
# ===========================================================================

if __name__ == "__main__":
    torch.manual_seed(42)

    bsz, num_qo_heads, num_kv_heads, seqlen, dim = 1, 8, 2, 2048, 128
    dtype = torch.float16
    device = "cuda"

    q = torch.randn(bsz, num_qo_heads, seqlen, dim, dtype=dtype, device=device)
    k = torch.randn(bsz, num_kv_heads, seqlen, dim, dtype=dtype, device=device)
    v = torch.randn(bsz, num_kv_heads, seqlen, dim, dtype=dtype, device=device)

    # Warmup
    for _ in range(3):
        flash_attn_skip_v1(q, k, v, tau=0.0)

    # Exact baseline
    o_ref = flash_attn_skip_v1(q, k, v, tau=0.0)

    # V1 with stats
    o_v1, stats_v1 = flash_attn_skip_v1(q, k, v, tau=1e-3, return_stats=True)
    print(f"V1, tau=1e-3: {_format_stats(stats_v1)}")

    # V4 with stats
    o_v4, stats_v4 = flash_attn_skip_v4(q, k, v, tau=1e-3, return_stats=True)
    print(f"V4, tau=1e-3: {_format_stats(stats_v4)}")

    # Accuracy
    def stats(a, b, name):
        diff = (a.float() - b.float()).abs()
        print(f"  {name}: max_abs_diff={diff.max().item():.6f}  "
              f"mean_abs_diff={diff.mean().item():.8f}")

    print("\nAccuracy vs exact (tau=0):")
    stats(o_v1, o_ref, "V1, tau=1e-3")
    stats(o_v4, o_ref, "V4, tau=1e-3")

    # Larger tau to trigger more skips
    o_v4b, stats_v4b = flash_attn_skip_v4(q, k, v, tau=1e-2, return_stats=True)
    print(f"\nV4, tau=1e-2: {_format_stats(stats_v4b)}")
    stats(o_v4b, o_ref, "V4, tau=1e-2")

    # Timing
    warmup, iters = 5, 20
    for _ in range(warmup):
        flash_attn_skip_v1(q, k, v, tau=0.0)
    torch.cuda.synchronize()

    def time_it(fn, *args):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters): fn(*args)
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    t_exact = time_it(flash_attn_skip_v1, q, k, v, 0.0)
    t_v1    = time_it(flash_attn_skip_v1, q, k, v, 1e-3)
    t_v4    = time_it(flash_attn_skip_v4, q, k, v, 1e-3)

    print(f"\nTiming (seq={seqlen}, GQA {num_qo_heads}/{num_kv_heads}):")
    print(f"  V1 tau=0  (exact): {t_exact:.3f} ms")
    print(f"  V1 tau=1e-3:       {t_v1:.3f} ms  ({t_exact/t_v1:.3f}x)")
    print(f"  V4 tau=1e-3:       {t_v4:.3f} ms  ({t_exact/t_v4:.3f}x)")
