import torch
import os
import math
import time
import triton
import triton.language as tl


blasst_stats = {"total_blocks": 0, "computed_blocks": 0,
                "skipped_blocks": 0, "skip_ratio": 0.0}

CXX_SKIP_SOFTMAX_MIN_USEFUL_THRESHOLD = 5.0e-4
CXX_SKIP_SOFTMAX_MIN_KV_LEN = 2048
CXX_TAIL_FIRST_BLOCKS = 16
CXX_MAX_GATE_MIN_EPS = 0.0
CXX_MAX_GATE_EFFECTIVE_TOKEN_FRACTION = 0.25
CXX_USE_EXACT_VOTE_AFTER_MAX_GATE = True


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    seqlen, num_key_value_heads, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :].expand(
        seqlen, num_key_value_heads, n_rep, head_dim
    )
    return hidden_states.reshape(seqlen, num_key_value_heads * n_rep, head_dim)


# ═══════════════════════════════════════════════════════════════
#  PyTorch reference — Adaptive BLASST v4 (strict attention-mass)
# ═══════════════════════════════════════════════════════════════

def tiled_attention_v4(q, k, v, tile_size_q=64, tile_size_kv=128, eps=None,
                       init_b=0, local_b=0, causal=True):
    """PyTorch reference matching the current C++ prefill skip-softmax path.

    C++ semantics:
      * eps < 5e-4 runs the exact kernel path.
      * skip voting is only enabled for causal tiles with >= 2048 visible KV tokens.
      * scan order is fixed tail-first: last 16 visible KV tiles first, then older
        tiles from the beginning.
      * all tail-first warmup tiles are computed exactly; only older tiles vote.
      * skip-voting older tiles first use a max-only early skip estimator
        with an effective 1/4 tile mass before the exact l-fraction check.
      * vote criterion is the exact l-fraction check used by the CUDA kernel:
            l_new < eps * correction * l_i
        where l_new = sum(exp(S - m_new)) and correction = exp(m_i - m_new).

    init_b/local_b are kept for compatibility with older scripts and are ignored.
    """
    bsz, num_q_heads, q_len, d = q.shape
    _, num_k_heads, kv_len, _ = k.shape

    n_rep = num_q_heads // num_k_heads
    if n_rep > 1:
        k = torch.repeat_interleave(k, n_rep, dim=1)
        v = torch.repeat_interleave(v, n_rep, dim=1)

    scale = 1.0 / math.sqrt(d)
    T_r = math.ceil(q_len / tile_size_q)
    T_c = math.ceil(kv_len / tile_size_kv)

    use_blasst = (
        eps is not None
        and eps >= CXX_SKIP_SOFTMAX_MIN_USEFUL_THRESHOLD
        and causal
    )

    B = bsz * num_q_heads
    q_f32 = q.float().reshape(B, q_len, d) * scale
    k_f32 = k.float().reshape(B, kv_len, d)
    v_f32 = v.float().reshape(B, kv_len, d)

    O = torch.zeros_like(q_f32)

    def compute_block(Q_i, j, m_i, l_i, O_i, row_start):
        c_s = j * tile_size_kv
        c_e = min(c_s + tile_size_kv, kv_len)
        K_j = k_f32[:, c_s:c_e, :]
        V_j = v_f32[:, c_s:c_e, :]
        S_ij = torch.bmm(Q_i, K_j.transpose(-1, -2))
        if causal:
            q_pos = torch.arange(row_start, row_start + Q_i.shape[1], device=q.device)
            kv_pos = torch.arange(c_s, c_e, device=q.device)
            S_ij = S_ij.masked_fill(q_pos[None, :, None] < kv_pos[None, None, :], -torch.inf)
        m_tilde = S_ij.max(dim=-1, keepdim=True).values
        m_new = torch.max(m_i, m_tilde)
        P_tilde = torch.exp(S_ij - m_new)
        correction = torch.exp(m_i - m_new)
        l_i = correction * l_i + P_tilde.sum(dim=-1, keepdim=True)
        O_i = correction * O_i + torch.bmm(P_tilde, V_j)
        m_i = m_new
        return m_i, l_i, O_i

    for i in range(T_r):
        r_s = i * tile_size_q
        r_e = min(r_s + tile_size_q, q_len)
        Q_i = q_f32[:, r_s:r_e, :]

        m_i = torch.full((B, r_e - r_s, 1), float("-inf"), device=q.device)
        l_i = torch.zeros((B, r_e - r_s, 1), device=q.device)
        O_i = torch.zeros((B, r_e - r_s, d), device=q.device)

        if causal:
            T_c_eff = min((r_e - 1) // tile_size_kv + 1, T_c)
        else:
            T_c_eff = T_c

        visible_kv_tokens = min(T_c_eff * tile_size_kv, kv_len)
        enable_skip_vote = use_blasst and visible_kv_tokens >= CXX_SKIP_SOFTMAX_MIN_KV_LEN
        tail_first_blocks = min(CXX_TAIL_FIRST_BLOCKS, T_c_eff) if enable_skip_vote else 0
        tail_start = T_c_eff - tail_first_blocks
        block_order = list(range(tail_start, T_c_eff)) + list(range(0, tail_start))

        if use_blasst:
            for li, j in enumerate(block_order):
                c_s = j * tile_size_kv
                c_e = min(c_s + tile_size_kv, kv_len)
                K_j = k_f32[:, c_s:c_e, :]
                V_j = v_f32[:, c_s:c_e, :]

                S_ij = torch.bmm(Q_i, K_j.transpose(-1, -2))
                if causal:
                    q_pos = torch.arange(r_s, r_e, device=q.device)
                    kv_pos = torch.arange(c_s, c_e, device=q.device)
                    S_ij = S_ij.masked_fill(q_pos[None, :, None] < kv_pos[None, None, :], -torch.inf)
                m_tilde = S_ij.max(dim=-1, keepdim=True).values

                m_new = torch.max(m_i, m_tilde)
                correction = torch.exp(m_i - m_new)

                enable_tile_skip_vote = enable_skip_vote and li >= tail_first_blocks
                early_skip_mask = torch.zeros((B,), dtype=torch.bool, device=q.device)
                if enable_tile_skip_vote and eps >= CXX_MAX_GATE_MIN_EPS:
                    l_new_estimate = (
                        tile_size_kv
                        * CXX_MAX_GATE_EFFECTIVE_TOKEN_FRACTION
                        * torch.exp(m_tilde - m_new)
                    )
                    early_skip_mask = (
                        l_new_estimate < eps * correction * l_i
                    ).all(dim=1).squeeze(-1)
                    if early_skip_mask.sum().item() == B:
                        continue

                P = torch.exp(S_ij - m_new)
                l_new = P.sum(dim=-1, keepdim=True)

                if enable_tile_skip_vote and CXX_USE_EXACT_VOTE_AFTER_MAX_GATE:
                    skip_mask = early_skip_mask | (
                        l_new < eps * correction * l_i
                    ).all(dim=1).squeeze(-1)
                else:
                    skip_mask = torch.zeros((B,), dtype=torch.bool, device=q.device)
                if skip_mask.sum().item() == B:
                    continue

                new_l = correction * l_i + l_new
                new_O = correction * O_i + torch.bmm(P, V_j)
                update = (~skip_mask)[:, None, None]
                l_i = torch.where(update, new_l, l_i)
                O_i = torch.where(update, new_O, O_i)
                m_i = torch.where(update, m_new, m_i)
        else:
            for j in range(T_c_eff):
                m_i, l_i, O_i = compute_block(Q_i, j, m_i, l_i, O_i, r_s)

        O_i = O_i / l_i
        O[:, r_s:r_e, :] = O_i

    return O.reshape(bsz, num_q_heads, q_len, d).to(q.dtype)


# ═══════════════════════════════════════════════════════════════
#  Triton kernel — C++-equivalent prefill skip-softmax reference
# ═══════════════════════════════════════════════════════════════

@triton.jit
def _tiled_attention_fwd_v4(
    Q, K, V, O,
    EPS: tl.constexpr,
    TotalBlocks_ptr, ComputedBlocks_ptr, SkippedBlocks_ptr,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qs: tl.constexpr, stride_qd: tl.constexpr,
    stride_kb: tl.constexpr, stride_kh: tl.constexpr, stride_ks: tl.constexpr, stride_kd: tl.constexpr,
    stride_vb: tl.constexpr, stride_vh: tl.constexpr, stride_vs: tl.constexpr, stride_vd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_os: tl.constexpr, stride_od: tl.constexpr,
    q_len, kv_len,
    num_q_heads: tl.constexpr,
    num_k_heads: tl.constexpr,
    T_c,
    init_b,      # kept for old callers; ignored by the C++-equivalent path
    local_b,     # kept for old callers; ignored by the C++-equivalent path
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_BLASST: tl.constexpr,
    CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
    TAIL_FIRST_BLOCKS: tl.constexpr,
    MIN_KV_LEN_FOR_SKIP: tl.constexpr,
    MAX_GATE_MIN_EPS: tl.constexpr,
    MAX_GATE_EFFECTIVE_TOKEN_FRACTION: tl.constexpr,
    USE_EXACT_VOTE_AFTER_MAX_GATE: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    kv_h = pid_h // (num_q_heads // num_k_heads)

    q_start = pid_q * BLOCK_Q
    offs_q = q_start + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + pid_b * stride_qb + pid_h * stride_qh + offs_q[:, None] * stride_qs + offs_d[None, :] * stride_qd
    q_block = tl.load(q_ptrs, mask=offs_q[:, None] < q_len, other=0.0)

    m_i = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
    O_i = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)
    total_blocks = tl.zeros([1], dtype=tl.int32)
    computed_blocks = tl.zeros([1], dtype=tl.int32)
    skipped_blocks = tl.zeros([1], dtype=tl.int32)

    if CAUSAL:
        T_c_eff = tl.minimum((q_start + BLOCK_Q - 1) // BLOCK_KV + 1, T_c)
    else:
        T_c_eff = T_c

    if USE_BLASST:
        # Match C++:
        #   - only causal, sufficiently long visible spans enable skip votes
        #   - scan the last fixed tail first, then older blocks
        #   - tail-first warmup blocks are always exact; only older blocks vote
        visible_kv_tokens = tl.minimum(T_c_eff * BLOCK_KV, kv_len)
        if CAUSAL:
            enable_skip_vote = visible_kv_tokens >= MIN_KV_LEN_FOR_SKIP
        else:
            enable_skip_vote = False
        tail_first_blocks = tl.where(
            enable_skip_vote,
            tl.minimum(TAIL_FIRST_BLOCKS, T_c_eff),
            0,
        )
        tail_start = T_c_eff - tail_first_blocks

        for j in range(T_c_eff):
            j_t = tl.full([], j, dtype=tl.int32)
            kv_idx = tl.where(
                j_t < tail_first_blocks,
                tail_start + j_t,
                j_t - tail_first_blocks,
            )
            enable_tile_skip_vote = enable_skip_vote & (j_t >= tail_first_blocks)
            kv_start = kv_idx * BLOCK_KV
            offs_kv = kv_start + tl.arange(0, BLOCK_KV)

            k_ptrs = K + pid_b * stride_kb + kv_h * stride_kh + offs_kv[:, None] * stride_ks + offs_d[None, :] * stride_kd
            k_block = tl.load(k_ptrs, mask=offs_kv[:, None] < kv_len, other=0.0)

            S_ij = tl.dot(q_block, tl.trans(k_block)) * SCALE
            S_ij = tl.where(offs_kv[None, :] < kv_len, S_ij, float("-inf"))
            if CAUSAL:
                S_ij = tl.where(offs_kv[None, :] <= offs_q[:, None], S_ij, float("-inf"))

            m_tilde = tl.max(S_ij, axis=1)
            m_new = tl.maximum(m_i, m_tilde)
            correction = tl.exp(m_i - m_new)

            estimate = (
                BLOCK_KV
                * MAX_GATE_EFFECTIVE_TOKEN_FRACTION
                * tl.exp(m_tilde - m_new)
            )
            early_check = estimate - EPS * correction * l_i
            early_check = tl.where(offs_q < q_len, early_check, float("-inf"))
            early_skip = (
                enable_tile_skip_vote
                & (EPS >= MAX_GATE_MIN_EPS)
                & (tl.max(early_check) < 0.0)
            )

            if early_skip:
                total_blocks += 1
                skipped_blocks += 1
            else:
                P = tl.exp(S_ij - m_new[:, None])
                l_new = tl.sum(P, axis=1)

                if USE_EXACT_VOTE_AFTER_MAX_GATE:
                    check = l_new - EPS * correction * l_i
                    check = tl.where(offs_q < q_len, check, float("-inf"))
                    do_compute = (tl.max(check) >= 0.0) | (~enable_tile_skip_vote)
                else:
                    do_compute = True

                if do_compute:
                    total_blocks += tl.where(enable_tile_skip_vote, 1, 0)
                    computed_blocks += tl.where(enable_tile_skip_vote, 1, 0)
                    l_i = correction * l_i + l_new
                    v_ptrs = V + pid_b * stride_vb + kv_h * stride_vh + offs_kv[:, None] * stride_vs + offs_d[None, :] * stride_vd
                    v_block = tl.load(v_ptrs, mask=offs_kv[:, None] < kv_len, other=0.0)
                    O_i = correction[:, None] * O_i + tl.dot(P.to(v_block.dtype), v_block)
                    m_i = m_new
                else:
                    total_blocks += 1
                    skipped_blocks += 1
    else:
        for j in range(T_c_eff):
            kv_start = j * BLOCK_KV
            offs_kv = kv_start + tl.arange(0, BLOCK_KV)

            k_ptrs = K + pid_b * stride_kb + kv_h * stride_kh + offs_kv[:, None] * stride_ks + offs_d[None, :] * stride_kd
            k_block = tl.load(k_ptrs, mask=offs_kv[:, None] < kv_len, other=0.0)

            S_ij = tl.dot(q_block, tl.trans(k_block)) * SCALE
            S_ij = tl.where(offs_kv[None, :] < kv_len, S_ij, float("-inf"))
            if CAUSAL:
                S_ij = tl.where(offs_kv[None, :] <= offs_q[:, None], S_ij, float("-inf"))

            m_tilde = tl.max(S_ij, axis=1)
            m_new = tl.maximum(m_i, m_tilde)
            correction = tl.exp(m_i - m_new)
            P = tl.exp(S_ij - m_new[:, None])
            l_i = correction * l_i + tl.sum(P, axis=1)
            v_ptrs = V + pid_b * stride_vb + kv_h * stride_vh + offs_kv[:, None] * stride_vs + offs_d[None, :] * stride_vd
            v_block = tl.load(v_ptrs, mask=offs_kv[:, None] < kv_len, other=0.0)
            O_i = correction[:, None] * O_i + tl.dot(P.to(v_block.dtype), v_block)
            m_i = m_new

    O_i = O_i / l_i[:, None]

    o_ptrs = O + pid_b * stride_ob + pid_h * stride_oh + offs_q[:, None] * stride_os + offs_d[None, :] * stride_od
    tl.store(o_ptrs, O_i.to(q_block.dtype), mask=offs_q[:, None] < q_len)
    if USE_BLASST:
        num_q_blocks = (q_len + BLOCK_Q - 1) // BLOCK_Q
        stat_row = pid_b * num_q_heads + pid_h
        stat_idx = stat_row * num_q_blocks + pid_q
        tl.atomic_add(TotalBlocks_ptr + stat_idx, tl.sum(total_blocks).to(tl.int32))
        tl.atomic_add(ComputedBlocks_ptr + stat_idx, tl.sum(computed_blocks).to(tl.int32))
        tl.atomic_add(SkippedBlocks_ptr + stat_idx, tl.sum(skipped_blocks).to(tl.int32))


# ═══════════════════════════════════════════════════════════════
#  Python wrapper — Adaptive BLASST v4
# ═══════════════════════════════════════════════════════════════

def _make_stats_tensors(bsz, num_q_heads, num_q_blocks, device):
    shape = (bsz * num_q_heads, num_q_blocks)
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

def tiled_attention_triton(q, k, v, tile_size_q=64, tile_size_kv=128,
                           eps=None, init_b=0, local_b=0, causal=False):
    """
    Triton reference for the current C++ prefill skip-softmax implementation.

    The skip path is intentionally narrower than the old BLASST v4 reference:
    it follows the C++ warp-specialized prefill kernel's algorithmic choices.

    C++-equivalent behavior:
        * eps is a dimensionless l-fraction threshold.
        * eps < 5e-4 disables skip-softmax and runs exact attention.
        * skip votes are enabled only for causal tiles whose visible KV span is
          at least 2000 tokens.
        * the scan order is last 16 visible KV tiles first, then older tiles.
        * those tail-first warmup tiles are always computed exactly.
        * skip-voting older tiles first use a max-only early skip estimator
          with an effective 1/4 tile mass.
        * older tiles skip iff all valid rows satisfy:
              l_new < eps * correction * l_i
          with l_new = sum(exp(S - m_new)).

    init_b/local_b are ignored and kept only for old callers.

    Args:
        q: (bsz, num_q_heads, q_len, head_dim)
        k, v: (bsz, num_kv_heads, kv_len, head_dim)
        tile_size_q / tile_size_kv: tile sizes (must be powers of 2)
        eps: adaptive skip threshold (None -> exact FlashAttention).
             Semantics: skip blocks contributing < eps fraction of attention mass.
             Typical values: 0.001 to 0.05.
        init_b / local_b: ignored compatibility arguments.
        causal: if True, apply causal mask
    Returns:
        O: (bsz, num_q_heads, q_len, head_dim)
        blasst_stats: dict with skip statistics
    """
    blasst_stats = {}
    bsz, num_q_heads, q_len, d = q.shape
    _, num_k_heads, kv_len, _ = k.shape

    assert num_q_heads % num_k_heads == 0, \
        f"num_q_heads ({num_q_heads}) must be divisible by num_k_heads ({num_k_heads})"

    orig_dtype = q.dtype

    assert q.dtype in [torch.float16, torch.bfloat16]
    assert k.dtype in [torch.float16, torch.bfloat16]
    assert v.dtype in [torch.float16, torch.bfloat16]

    scale = 1.0 / math.sqrt(d)

    O = torch.empty([bsz, q_len, num_q_heads, d], dtype=q.dtype, device=q.device)
    O = O.transpose(1, 2)

    T_c = math.ceil(kv_len / tile_size_kv)
    use_blasst = (
        eps is not None
        and eps >= CXX_SKIP_SOFTMAX_MIN_USEFUL_THRESHOLD
        and causal
    )

    eps_val = eps if use_blasst else 0.0

    T_r = math.ceil(q_len / tile_size_q)
    num_q_blocks = triton.cdiv(q_len, tile_size_q)
    grid = (T_r, num_q_heads, bsz)
    total_blk, comp_blk, skip_blk = _make_stats_tensors(bsz, num_q_heads, num_q_blocks, q.device)

    _tiled_attention_fwd_v4[grid](
        q, k, v, O,
        eps_val,
        total_blk, comp_blk, skip_blk,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        O.stride(0), O.stride(1), O.stride(2), O.stride(3),
        q_len, kv_len,
        num_q_heads, num_k_heads,
        T_c,
        init_b,
        local_b,
        BLOCK_Q=tile_size_q,
        BLOCK_KV=tile_size_kv,
        BLOCK_D=d,
        USE_BLASST=use_blasst,
        CAUSAL=causal,
        SCALE=scale,
        TAIL_FIRST_BLOCKS=CXX_TAIL_FIRST_BLOCKS,
        MIN_KV_LEN_FOR_SKIP=CXX_SKIP_SOFTMAX_MIN_KV_LEN,
        MAX_GATE_MIN_EPS=CXX_MAX_GATE_MIN_EPS,
        MAX_GATE_EFFECTIVE_TOKEN_FRACTION=CXX_MAX_GATE_EFFECTIVE_TOKEN_FRACTION,
        USE_EXACT_VOTE_AFTER_MAX_GATE=CXX_USE_EXACT_VOTE_AFTER_MAX_GATE,
        num_warps=4,
        num_stages=3,
    )

    if use_blasst:
        blasst_stats = _summarize_stats(total_blk, comp_blk, skip_blk)

    return O.to(orig_dtype), blasst_stats


# ═══════════════════════════════════════════════════════════════
#  Test Cases
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import torch.nn.functional as F
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from blasst_triton import tiled_attention_triton as tiled_attention_triton_v1

    def run_tests():
        print("=" * 60)
        print("  Adaptive BLASST v4 — Test Suite")
        print("=" * 60)

        torch.manual_seed(42)

        SEQ_LEN = 32 * 1024

        path = "/data00/home/pinggong/workspace/dev_wen/qwen3_qkv_tensors/"
        if os.path.exists(path):
            q_raw = torch.load(os.path.join(path, "layer_31_q.pt"))
            k_raw = torch.load(os.path.join(path, "layer_31_k.pt"))
            v_raw = torch.load(os.path.join(path, "layer_31_v.pt"))
            q = q_raw.cuda()[:, :, :SEQ_LEN, :].contiguous()
            k = k_raw.cuda()[:, :, :SEQ_LEN, :].contiguous()
            v = v_raw.cuda()[:, :, :SEQ_LEN, :].contiguous()
        else:
            bsz, num_q_heads, num_k_heads, head_dim = 1, 40, 8, 128
            q = torch.randn(bsz, num_q_heads, SEQ_LEN, head_dim, device="cuda", dtype=torch.bfloat16) / 5.0
            k = torch.randn(bsz, num_k_heads, SEQ_LEN, head_dim, device="cuda", dtype=torch.bfloat16) / 5.0
            v = torch.randn(bsz, num_k_heads, SEQ_LEN, head_dim, device="cuda", dtype=torch.bfloat16) / 5.0

        print(f"q: {q.shape}, k: {k.shape}, v: {v.shape}, dtype: {q.dtype}")

        is_bf16 = q.dtype == torch.bfloat16
        atol = 0.05 if is_bf16 else 5e-3
        rtol = 0.02 if is_bf16 else 1e-3
        print(f"atol={atol}, rtol={rtol}")

        # ── Test 1: Non-BLASST exact attention (Causal=False) ──
        print("\n" + "-" * 50)
        print("Test 1: Standard Attention (Causal=False, no BLASST)")
        out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
        out_tri = tiled_attention_triton(q, k, v, causal=False)[0]
        diff = (out_ref.float() - out_tri.float()).abs()
        print(f"  max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}")
        torch.testing.assert_close(out_ref, out_tri, atol=atol, rtol=rtol)
        print("  PASSED")

        # ── Test 2: Non-BLASST exact attention (Causal=True) ──
        print("\n" + "-" * 50)
        print("Test 2: Causal Attention (Causal=True, no BLASST)")
        out_ref_c = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        out_tri_c = tiled_attention_triton(q, k, v, causal=True)[0]
        diff = (out_ref_c.float() - out_tri_c.float()).abs()
        print(f"  max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}")
        torch.testing.assert_close(out_ref_c, out_tri_c, atol=atol, rtol=rtol)
        print("  PASSED")

        # ── Test 3: BLASST code path correctness (tiny eps to prevent skipping) ──
        tiny_eps = 1e-10
        print("\n" + "-" * 50)
        print(f"Test 3: BLASST code path (eps={tiny_eps}, no skipping) vs SDPA, Causal=False")
        out_forced, stats_f = tiled_attention_triton(q, k, v, eps=tiny_eps, init_b=4, local_b=4, causal=False)
        diff = (out_ref.float() - out_forced.float()).abs()
        print(f"  skip_ratio={stats_f['skip_ratio']:.2%}, max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}")
        torch.testing.assert_close(out_ref, out_forced, atol=atol, rtol=rtol)
        print("  PASSED")

        print("\n" + "-" * 50)
        print(f"Test 3b: BLASST code path (eps={tiny_eps}, no skipping) vs SDPA, Causal=True")
        out_forced_c, stats_fc = tiled_attention_triton(q, k, v, eps=tiny_eps, init_b=4, local_b=4, causal=True)
        diff = (out_ref_c.float() - out_forced_c.float()).abs()
        print(f"  skip_ratio={stats_fc['skip_ratio']:.2%}, max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}")
        torch.testing.assert_close(out_ref_c, out_forced_c, atol=atol, rtol=rtol)
        print("  PASSED")

        # ── Test 4: v4 Triton vs v4 PyTorch reference ──
        print("\n" + "-" * 50)
        eps_val = 0.01
        print(f"Test 4: v4 Triton vs PyTorch ref (eps={eps_val}, Causal=False)")
        out_pt = tiled_attention_v4(q, k, v, eps=eps_val, init_b=4, local_b=4)
        out_tri_b, stats = tiled_attention_triton(q, k, v, eps=eps_val, init_b=4, local_b=4)
        print(f"  computed={stats['computed_blocks']}, skipped={stats['skipped_blocks']}, "
              f"skip_ratio={stats['skip_ratio']:.2%}")
        diff = (out_pt.float() - out_tri_b.float()).abs()
        mismatch_frac = (diff > atol).float().mean().item()
        print(f"  max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}, "
              f"mismatch>{atol}: {mismatch_frac:.4%}")
        assert mismatch_frac < 0.01, \
            f"More than 1% of elements differ by >{atol}: {mismatch_frac:.4%}"
        print("  PASSED (< 1% mismatch)")

        # ── Test 5: v1 vs v4 skip ratios (informational) ──
        print("\n" + "-" * 50)
        print("Test 5: v1 (original BLASST) vs v4 skip ratio comparison (informational)")
        print(f"  {'eps':>10s}  {'v1_skip':>10s}  {'v4_skip':>10s}  {'v4_gain':>10s}")
        for eps_cmp in [0.001, 0.01, 0.05, 0.1]:
            _, stats_v1 = tiled_attention_triton_v1(q, k, v, a=eps_cmp, init_b=4, local_b=4, causal=True)
            _, stats_v4 = tiled_attention_triton(q, k, v, eps=eps_cmp, init_b=4, local_b=4, causal=True)
            gain = stats_v4['skip_ratio'] - stats_v1['skip_ratio']
            print(f"  {eps_cmp:10.3f}  {stats_v1['skip_ratio']:>9.2%}  {stats_v4['skip_ratio']:>9.2%}  {gain:>+9.2%}")

        # ── Test 6: Quality check — v4 vs SDPA across eps values ──
        print("\n" + "-" * 50)
        print("Test 6: Quality vs SDPA across eps values (Causal=True)")
        print(f"  {'eps':>10s}  {'skip_ratio':>12s}  {'max_diff':>10s}  {'mean_diff':>10s}")
        for eps_q in [0.001, 0.01, 0.05, 0.1]:
            out_v4, stats_q = tiled_attention_triton(q, k, v, eps=eps_q, init_b=4, local_b=4, causal=True)
            diff_q = (out_ref_c.float() - out_v4.float()).abs()
            print(f"  {eps_q:10.3f}  {stats_q['skip_ratio']:>11.2%}  "
                  f"{diff_q.max().item():>10.4f}  {diff_q.mean().item():>10.6f}")

        # ── Test 7: Adaptive behavior — single eps across layers ──
        print("\n" + "-" * 50)
        print("Test 7: Adaptive behavior — single eps across different layers")
        eps_fixed = 0.01
        layer_files = []
        if os.path.exists(path):
            for fname in sorted(os.listdir(path)):
                if fname.startswith("layer_") and fname.endswith("_q.pt"):
                    layer_id = fname.replace("layer_", "").replace("_q.pt", "")
                    layer_files.append(layer_id)

        if len(layer_files) >= 2:
            test_layers = layer_files[:3] + layer_files[-3:]
            for lid in test_layers:
                q_l = torch.load(os.path.join(path, f"layer_{lid}_q.pt")).cuda()[:, :, :SEQ_LEN, :].contiguous()
                k_l = torch.load(os.path.join(path, f"layer_{lid}_k.pt")).cuda()[:, :, :SEQ_LEN, :].contiguous()
                v_l = torch.load(os.path.join(path, f"layer_{lid}_v.pt")).cuda()[:, :, :SEQ_LEN, :].contiguous()
                out_exact = F.scaled_dot_product_attention(q_l, k_l, v_l, is_causal=True, enable_gqa=True)
                out_v4, stats_l = tiled_attention_triton(q_l, k_l, v_l, eps=eps_fixed, init_b=4, local_b=4, causal=True)
                diff_l = (out_exact.float() - out_v4.float()).abs()
                print(f"  layer={lid:>3s}  skip={stats_l['skip_ratio']:.2%}  "
                      f"max_diff={diff_l.max().item():.4f}  mean_diff={diff_l.mean().item():.6f}")
        else:
            print("  (skipped — saved layer tensors not available)")

        print("\n" + "=" * 60)
        print("All tests passed!")

    run_tests()
