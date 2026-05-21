import argparse
import math
import os
from typing import Optional, Tuple

import torch

from flashinfer.decode import trtllm_batch_decode_with_kv_cache


def _to_tokens_h_d(t: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """Convert common Q/K/V tensor layouts to [tokens, num_heads, head_dim]."""
    if t.ndim == 3:
        # [tokens, heads, dim] or [heads, tokens, dim]
        if t.shape[1] == num_heads and t.shape[2] == head_dim:
            return t.contiguous()
        if t.shape[0] == num_heads and t.shape[2] == head_dim:
            return t.transpose(0, 1).contiguous()
    elif t.ndim == 4:
        # Common: [batch, heads, tokens, dim] or [batch, tokens, heads, dim]
        if t.shape[1] == num_heads and t.shape[3] == head_dim:
            return t.transpose(1, 2).reshape(-1, num_heads, head_dim).contiguous()
        if t.shape[2] == num_heads and t.shape[3] == head_dim:
            return t.reshape(-1, num_heads, head_dim).contiguous()

    raise ValueError(
        f"Unsupported tensor shape {tuple(t.shape)} for heads={num_heads}, dim={head_dim}"
    )


def _load_real_qkv(
    q_path: str,
    k_path: str,
    v_path: str,
    device: torch.device,
    dtype: torch.dtype,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    total_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.load(q_path, map_location="cpu")
    k = torch.load(k_path, map_location="cpu")
    v = torch.load(v_path, map_location="cpu")

    q = _to_tokens_h_d(q, num_qo_heads, head_dim).to(device=device, dtype=dtype)
    k = _to_tokens_h_d(k, num_kv_heads, head_dim).to(device=device, dtype=dtype)
    v = _to_tokens_h_d(v, num_kv_heads, head_dim).to(device=device, dtype=dtype)

    min_tokens = min(q.shape[0], k.shape[0], v.shape[0])
    if min_tokens < total_tokens:
        raise ValueError(
            f"Real QKV tokens not enough: need {total_tokens}, got q/k/v min={min_tokens}"
        )

    return (
        q[:total_tokens].contiguous(),
        k[:total_tokens].contiguous(),
        v[:total_tokens].contiguous(),
    )


def _make_qkv(
    args: argparse.Namespace,
    total_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not args.q_path and not args.k_path and not args.v_path:
        default_dir = "/data00/home/pinggong/workspace/dev_wen/qwen3_qkv_tensors"
        dq = os.path.join(default_dir, "layer_20_q.pt")
        dk = os.path.join(default_dir, "layer_20_k.pt")
        dv = os.path.join(default_dir, "layer_20_v.pt")
        if os.path.exists(dq) and os.path.exists(dk) and os.path.exists(dv):
            args.q_path, args.k_path, args.v_path = dq, dk, dv

    if args.q_path and args.k_path and args.v_path:
        print(
            f"Using real QKV: q={args.q_path}, k={args.k_path}, v={args.v_path}"
        )
        return _load_real_qkv(
            args.q_path,
            args.k_path,
            args.v_path,
            device,
            dtype,
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            total_tokens,
        )

    print("Using random QKV tensors.")
    torch.manual_seed(args.seed)
    q = torch.randn(
        total_tokens,
        args.num_qo_heads,
        args.head_dim,
        dtype=dtype,
        device=device,
    )
    k = torch.randn(
        total_tokens,
        args.num_kv_heads,
        args.head_dim,
        dtype=dtype,
        device=device,
    )
    v = torch.randn(
        total_tokens,
        args.num_kv_heads,
        args.head_dim,
        dtype=dtype,
        device=device,
    )
    return q, k, v


def _build_decode_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch_size: int,
    seq_len: int,
    page_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    total_tokens = batch_size * seq_len
    q = q[:total_tokens].view(batch_size, seq_len, num_qo_heads, head_dim)
    k = k[:total_tokens].view(batch_size, seq_len, num_kv_heads, head_dim)
    v = v[:total_tokens].view(batch_size, seq_len, num_kv_heads, head_dim)

    # Decode uses one query token per request; here we pick the last token.
    query = q[:, -1, :, :].contiguous()

    pages_per_seq = (seq_len + page_size - 1) // page_size
    padded_seq_len = pages_per_seq * page_size
    total_pages = batch_size * pages_per_seq

    k_padded = torch.zeros(
        batch_size,
        padded_seq_len,
        num_kv_heads,
        head_dim,
        dtype=k.dtype,
        device=k.device,
    )
    v_padded = torch.zeros_like(k_padded)
    k_padded[:, :seq_len] = k
    v_padded[:, :seq_len] = v

    k_pages = (
        k_padded.view(batch_size, pages_per_seq, page_size, num_kv_heads, head_dim)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(total_pages, num_kv_heads, page_size, head_dim)
    )
    v_pages = (
        v_padded.view(batch_size, pages_per_seq, page_size, num_kv_heads, head_dim)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(total_pages, num_kv_heads, page_size, head_dim)
    )
    kv_cache = torch.stack([k_pages, v_pages], dim=1).contiguous()

    block_tables = torch.arange(
        total_pages, dtype=torch.int32, device=q.device
    ).view(batch_size, pages_per_seq)
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=q.device)
    return query, kv_cache, block_tables, seq_lens


def benchmark_once(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    head_dim: int,
    warmup: int,
    iters: int,
    scale_factor: float,
    o_dtype: torch.dtype,
    workspace_buffer: torch.Tensor,
    backend: str,
) -> Tuple[float, float, torch.Tensor]:
    sm_scale = 1.0 / math.sqrt(head_dim)
    out = torch.empty_like(query, dtype=o_dtype)

    def run_kernel() -> None:
        trtllm_batch_decode_with_kv_cache(
            query=query,
            kv_cache=kv_cache,
            workspace_buffer=workspace_buffer,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            bmm1_scale=sm_scale,
            bmm2_scale=1.0,
            window_left=-1,
            out=out,
            out_dtype=o_dtype,
            kv_layout="HND",
            backend=backend,
            q_len_per_req=1,
            skip_softmax_threshold_scale_factor=scale_factor,
        )

    for _ in range(warmup):
        run_kernel()
    if warmup == 0:
        # Produce a valid correctness snapshot even when measuring cold/no-warmup timing.
        run_kernel()
    torch.cuda.synchronize()

    out_snapshot = out.clone()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        run_kernel()
    end.record()
    torch.cuda.synchronize()

    avg_ms = start.elapsed_time(end) / iters

    batch_size = seq_lens.numel()
    # Approximate decode attention FLOPs for reporting.
    total_flops = 2.0 * batch_size * query.shape[1] * max_seq_len * head_dim
    tflops = (total_flops / (avg_ms / 1000.0)) / 1e12
    return avg_ms, tflops, out_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark decode skip-softmax using last-token query per request"
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=62244)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--num-qo-heads", type=int, default=40)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--backend",
        choices=["xqa", "trtllm-gen", "auto"],
        default="xqa",
        help="Decode backend. Use xqa (default) or trtllm-gen for skip-softmax support.",
    )
    parser.add_argument(
        "--epsilons",
        type=str,
        default="0,1e-6,1e-5,1e-4,1e-3,3e-3,5e-3,1e-2,1e-1,5e-1,9e-1",
        help="Comma-separated epsilon list (dimensionless l-fraction threshold, e.g., 1e-4 = skip tiles with <0.01%% contribution).",
    )
    parser.add_argument("--q-path", type=str, default="")
    parser.add_argument("--k-path", type=str, default="")
    parser.add_argument("--v-path", type=str, default="")
    args = parser.parse_args()

    if args.page_size <= 0:
        raise ValueError("page_size must be positive")

    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    total_tokens = args.batch_size * args.seq_len

    q, k, v = _make_qkv(args, total_tokens, device, dtype)
    query, kv_cache, block_tables, seq_lens = _build_decode_inputs(
        q,
        k,
        v,
        args.batch_size,
        args.seq_len,
        args.page_size,
        args.num_qo_heads,
        args.num_kv_heads,
        args.head_dim,
    )

    workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    max_seq_len = args.seq_len

    eps_list = [float(x.strip()) for x in args.epsilons.split(",") if x.strip()]
    if 0.0 not in eps_list:
        eps_list = [0.0] + eps_list

    print(
        f"Decode Skip-Softmax Benchmark (q=last token, {args.dtype}, seq_len={args.seq_len}, batch={args.batch_size}, page_size={args.page_size}, backend={args.backend})"
    )
    print(
        f"{'epsilon':<10} | {'Time (ms)':<12} | {'TFLOPS':<10} | {'Speedup':<10} | {'MaxAbsDiff':<12} | {'MeanAbsDiff':<12} | {'MaxRelDiff':<12} | {'MeanRelDiff':<12}"
    )
    print("-" * 116)

    baseline_t = None
    baseline_out: Optional[torch.Tensor] = None

    for eps in eps_list:
        # Match prefill semantics: epsilon is used directly as the l-fraction threshold.
        threshold = eps
        t, tflops, out = benchmark_once(
            query=query,
            kv_cache=kv_cache,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            head_dim=args.head_dim,
            warmup=args.warmup,
            iters=args.iters,
            scale_factor=threshold,
            o_dtype=dtype,
            workspace_buffer=workspace_buffer,
            backend=args.backend,
        )

        if baseline_t is None:
            baseline_t = t
            baseline_out = out
            speedup = 1.0
            max_abs = mean_abs = max_rel = mean_rel = 0.0
        else:
            speedup = baseline_t / t
            assert baseline_out is not None
            a = baseline_out.float()
            b = out.float()
            abs_diff = (a - b).abs()
            max_abs = float(abs_diff.max().item())
            mean_abs = float(abs_diff.mean().item())
            rel_diff = abs_diff / torch.clamp(a.abs(), min=1e-5)
            max_rel = float(rel_diff.max().item())
            mean_rel = float(rel_diff.mean().item())

        print(
            f"{eps:<10.4g} | {t:<12.4f} | {tflops:<10.2f} | {speedup:<10.3f} | {max_abs:<12.6f} | {mean_abs:<12.8f} | {max_rel:<12.6f} | {mean_rel:<12.8f}"
        )


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this benchmark.")
    main()
