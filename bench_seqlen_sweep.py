"""Sweep sequence length to find when l_new skip-softmax gives consistent speedup."""
import argparse, math, os, torch
from flashinfer.prefill import trtllm_fmha_v2_prefill


def run_kernel(q, kv, seq_lens, cum_seq_lens, max_q_len, max_kv_len,
               batch_size, head_dim, scale_factor, o_dtype, workspace_buffer):
    sm_scale = 1.0 / math.sqrt(head_dim)
    out = torch.empty(q.shape[0], q.shape[1], q.shape[2], dtype=o_dtype, device=q.device)
    trtllm_fmha_v2_prefill(
        (q, kv), "CONTIGUOUS_Q_KV", workspace_buffer=workspace_buffer,
        seq_lens=seq_lens, max_q_len=max_q_len, max_kv_len=max_kv_len,
        bmm1_scale=sm_scale, bmm2_scale=1.0, batch_size=batch_size,
        cum_seq_lens_q=cum_seq_lens, cum_seq_lens_kv=cum_seq_lens,
        block_tables=None, out=out, out_dtype=o_dtype,
        mask_mode="CAUSAL", window_left=-1,
        skip_softmax_threshold_scale_factor=scale_factor,
        pos_encoding_mode=None, save_softmax_stats=False,
    )
    return out


def time_kernel(fn, warmup, iters):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-qo-heads", type=int, default=40)
    p.add_argument("--num-kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    default_dir = "/data00/home/pinggong/workspace/dev_wen/qwen3_qkv_tensors"
    q_path = os.path.join(default_dir, "layer_30_q.pt")
    k_path = os.path.join(default_dir, "layer_30_k.pt")
    v_path = os.path.join(default_dir, "layer_30_v.pt")
    use_real = os.path.exists(q_path) and os.path.exists(k_path) and os.path.exists(v_path)

    seq_lens_list = [2048, 4096, 8192, 16384, 32768, 62244]
    eps_list = [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]

    print(f"l_new Skip-Softmax — Seqlen Sweep  ({args.dtype}, heads={args.num_qo_heads}/{args.num_kv_heads})")
    print(f"Real QKV: {use_real}")
    print()

    for seq_len in seq_lens_list:
        total_tokens = args.batch_size * seq_len
        seq_lens_t = torch.full((args.batch_size,), seq_len, dtype=torch.int32, device=device)
        cum_seq_lens = torch.zeros(args.batch_size + 1, dtype=torch.int32, device=device)
        cum_seq_lens[1:] = torch.cumsum(seq_lens_t, dim=0)

        if use_real:
            q_raw = torch.load(q_path, map_location="cpu")
            k_raw = torch.load(k_path, map_location="cpu")
            v_raw = torch.load(v_path, map_location="cpu")
            # q_raw: [bsz, num_qo_heads, seq, dim] or [tokens, heads, dim]
            if q_raw.ndim == 4:
                q_raw = q_raw.transpose(1, 2).reshape(-1, q_raw.shape[1], q_raw.shape[3])
                k_raw = k_raw.transpose(1, 2).reshape(-1, k_raw.shape[1], k_raw.shape[3])
                v_raw = v_raw.transpose(1, 2).reshape(-1, v_raw.shape[1], v_raw.shape[3])
            n = min(q_raw.shape[0], k_raw.shape[0], v_raw.shape[0], total_tokens)
            q = q_raw[:n].to(device=device, dtype=dtype).contiguous()
            kv = torch.stack([k_raw[:n].to(device=device, dtype=dtype),
                              v_raw[:n].to(device=device, dtype=dtype)], dim=1).contiguous()
        else:
            torch.manual_seed(args.seed)
            q = torch.randn(total_tokens, args.num_qo_heads, args.head_dim, dtype=dtype, device=device)
            kv = torch.randn(total_tokens, 2, args.num_kv_heads, args.head_dim, dtype=dtype, device=device)

        ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

        print(f"{'='*90}")
        print(f"  seq_len = {seq_len}  (KV tiles ≈ {seq_len // 64})")
        print(f"  {'eps':>8s} | {'Time(ms)':>10s} | {'Speedup':>8s} | {'MaxAbs':>10s} | {'MeanAbs':>10s} | {'MaxRel':>10s} | {'MeanRel':>10s}")
        print(f"  {'-'*86}")

        base_t = None; base_out = None
        for eps in eps_list:
            out = run_kernel(q, kv, seq_lens_t, cum_seq_lens, seq_len, seq_len,
                             args.batch_size, args.head_dim, eps, dtype, ws)
            t = time_kernel(lambda: run_kernel(q, kv, seq_lens_t, cum_seq_lens,
                            seq_len, seq_len, args.batch_size, args.head_dim,
                            eps, dtype, ws), args.warmup, args.iters)

            if eps == 0.0:
                base_t = t; base_out = out
                print(f"  {eps:>8.0e} | {t:>10.3f} | {'1.000x':>8s} | {'—':>10s} | {'—':>10s} | {'—':>10s} | {'—':>10s}  ← baseline")
            else:
                a, b = base_out.float(), out.float()
                d = (a - b).abs()
                rd = d / torch.clamp(a.abs(), min=1e-5)
                print(f"  {eps:>8.0e} | {t:>10.3f} | {base_t/t:>7.3f}x | "
                      f"{float(d.max()):>10.6f} | {float(d.mean()):>10.8f} | "
                      f"{float(rd.max()):>10.2f} | {float(rd.mean()):>10.6f}")


if __name__ == "__main__":
    main()
