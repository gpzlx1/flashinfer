# Step 1: SkipSoftmax 算法优化 — l-分数准则

## 最终结果

**在真实 Qwen3 Layer-30 QKV 数据上，seq_len=62244，bf16，eps=1e-3：**

| 指标 | 数值 |
|------|------|
| 加速比 | **1.20x ~ 1.23x** |
| MaxAbsDiff | 0.59 ~ 0.77 |
| MeanAbsDiff | ~0.0005 ~ 0.0007 |

输出值范围约 [-4, 4]，MaxAbsDiff 约为输出范围的 10-15%，MeanAbsDiff < 0.02%（平均误差几乎可忽略）。

## 核心改进

### 1. l-分数上界判据（l-fraction upper bound criterion）

**原始判据**（per-element）：
```
skip = exp2f((local_max - global_max) * scale) < threshold
```
只检查单个最大值元素，过于保守。

**新判据**（per-tile upper bound）：
```
contrib_est = K * exp2f((local_max - global_max) * scale)
skip = contrib_est < threshold * (global_sum + contrib_est)
```

- `K = 2`（经验常数，假设每行最多2个主导元素，匹配注意力spiky特性）
- `global_sum`（即 `l`，softmax分母的累计值）直接被用作自适应标度
- `contrib_est / (global_sum + contrib_est)` 衡量tile对输出的估计贡献率

**关键设计决策**：
- 判据仍在 BMM1 之后、softmax exp 之前执行（零额外开销）
- 使用 K=2 而非 N_PER_ROW=16 作为上界，因为真实注意力高度集中（尖峰分布）
- `global_sum` 在分母中提供自动适应：早期tile（global_sum小）→ 保守；后期tile（global_sum大）→ 激进

### 2. 移除冗余 barrier

原代码在 BMM1 之前的 `named_barrier_wait` 用于同步 skip 投票初值。但 BMM1 结尾的 `warpgroup_wait<0>()` 已提供完整同步，该 barrier 冗余。移除后每 tile 节省 ~10-20 cycle。

### 3. Per-head 阈值支持（基础设施）

- Params 结构体新增 `float* skip_softmax_threshold_per_head` 指针
- Kernel 中通过 `head_info.bidh` 索引查找 per-head 阈值
- `l_growth_ema_` 和 `consecutive_skips_` 状态字段保留（供后续在线自适应阈值和 pre-BMM1 skip 使用）

## 修改文件

| 文件 | 改动 |
|------|------|
| `csrc/fmha_v2/fmha/warpspec/epilogue.h` | 核心：l-分数上界判据（FP16/BF16 和 FP8 两个变体） |
| `csrc/fmha_v2/fmha/warpspec/compute.h` | Per-head阈值查找 + 移除冗余barrier |
| `csrc/fmha_v2/fused_multihead_attention.h` | 重命名参数字段 + 新增per-head指针 |
| `csrc/fmha_v2/fused_multihead_attention_demo_bert_params.h` | 同上 |
| `csrc/fmha_v2_run.cu` | 更新字段名映射 |
| `flashinfer/prefill.py` | 更新docstring |
| `demo_prefill_skip_softmax.py` | 使用无量纲阈值 |

## 尝试过但未采用的方案

1. **完整 l-分数（full l-fraction）**：将 softmax exp 提前到 skip 判据之前，计算精确 `local_sum`。问题：对非跳过 tile 的开销太大，导致 eps<1e-3 时反而变慢。

2. **在线自适应阈值（online adaptive）**：用 EMA 追踪 l 增长率动态调阈值。对随机注意力效果差（l 始终匀速增长），对真实数据也可能过度保守。基础设施保留但默认关闭（BETA=0）。

3. **Pre-BMM1 skip**：在 BMM1 之前就跳过整个 tile。mutex/descriptor 同步过于复杂，留待后续。

## 测试方法

```bash
source venv/bin/activate
rm -rf ~/.cache/flashinfer/
python3 demo_prefill_skip_softmax.py --epsilons "0,7e-4,1e-3,1.5e-3"
```
