# FlashMLA TLE Kernel 优化总结

## 当前最佳结果（最新完整 Benchmark）

用户入口使用 `FLAGGEMS_VLLM_FLASH_MLA_TLE_VARIANT=auto`，内部实现由调度逻辑自动选择。运行环境为 NVIDIA H20、`torch.bfloat16`、`b=128, h_q=128, d=576, dv=512`，参数为 `--warmup 10 --iter 20`。

加速比口径：`baseline latency / ours latency`，数值 **大于 1** 表示 ours 更快。

| max_seqlen_pad | vLLM | 原始 Triton | ours (`auto`) | vLLM / ours | 原始 Triton / ours | `auto` 内部实现 |
|----------------|------|-------------|---------------|-------------|---------------------|-----------------|
| 1280 | 0.4087ms | 0.4401ms | 0.4138ms | 0.988x | 1.064x | TLE `3wg` |
| 2304 | 0.6715ms | 0.7897ms | 0.7401ms | 0.907x | 1.067x | TLE `3wg` |
| 4352 | 1.2050ms | 1.4813ms | 1.3086ms | 0.921x | 1.132x | `splitkv_lite` |
| 8448 | 2.2862ms | 2.8668ms | 2.4837ms | 0.920x | 1.154x | `splitkv_lite` |
| 16640 | 4.4427ms | 5.6431ms | 4.8204ms | 0.922x | 1.171x | `splitkv_lite` |

**当前结论**: `auto` 在全部 core shape 上均快于初始 Triton，收益为 `1.064x-1.171x`；目前仍未超过 vLLM，达到 vLLM 的 `0.907x-0.988x`。

## 目录

1. [项目背景](#1-项目背景)
2. [工作流程速查](#2-工作流程速查)
3. [性能演进总览](#3-性能演进总览)
4. [优化尝试记录](#4-优化尝试记录)
5. [实现详解：普通 Attention、Split-KV 与 Combine](#5-实现详解普通-attentionsplit-kv-与-combine)
6. [最终架构](#6-最终架构)
7. [NCU 分析方法](#7-ncu-分析方法)

---

## 1. 项目背景

### 目标
优化 FlashMLA dense kernel 以接近 vLLM baseline 性能。MLA (Multi-head Latent Attention) 参数：`d=576, dv=512, BK=64`。

### 关键文件

| 文件 | 用途 |
|------|------|
| `src/flaggems_vllm/ops/flash_mla.py` | 主 kernel 实现（TLE + 原始 Triton） |
| `benchmark/test_flash_mla.py` | Benchmark 脚本（vs vLLM baseline） |
| `tests/test_flash_mla.py` | 正确性测试（pytest） |
| `tools/profile_flash_mla_single.py` | 单 case 性能/profile 驱动脚本 |
| `tools/flash_mla_twill_schedule.py` | Twill Z3 调度求解器（分析辅助） |
| `ncu-reports/` | NCU profile 报告目录 |
| `/workspace/twill/tle.md` | tle 可用命令功能及其示例 如果优化过程中需要某些功能 可以查看这个文档|

### 硬件环境
- **GPU**: NVIDIA H20 (SM90, Hopper), 96GB HBM3, ~4.0 TB/s bandwidth
- **CUDA**: CC 9.0
- **Triton/TLE**: `triton.experimental.tle.language`

### vLLM Baseline
vLLM 使用 CUDA C++ 扩展 `flash_fwd_splitkv_mla_kernel` + `flash_fwd_mla_combine_kernel`：
- **Persistent kernel**: Grid = 78（= SM 数量），tile scheduler 动态分配工作
- **Split-KV**: 每个 block 处理部分 K blocks，输出 partial result + LSE，最后 combine
- **SM90 优化**: 手写 CUDA，零 register spilling，Waves Per SM = 1.0

---

## 2. 工作流程速查

### 2.1 正确性测试

```bash
cd /workspace/FlagGems-vllm
PYTHONPATH=/workspace/FlagGems-vllm/src \
FLAGGEMS_VLLM_FLASH_MLA_TLE=1 \
uv run --active --no-project pytest -q tests/test_flash_mla.py -s
```

输出示例：
```
4 passed
```

### 2.2 Benchmark（vs vLLM）

```bash
cd /workspace/FlagGems-vllm
PYTHONPATH=/workspace/FlagGems-vllm/src \
FLAGGEMS_VLLM_FLASH_MLA_TLE=1 \
FLAGGEMS_VLLM_FLASH_MLA_TLE_VARIANT=auto \
uv run --active --no-project pytest -q benchmark/test_flash_mla.py -s \
  --level core --warmup 10 --iter 20 \
  --metrics latency_base --metrics latency --metrics speedup
```

测量最初的纯 Triton `flash_mla_attn_kernel` 基线时使用：

```bash
cd /workspace/FlagGems-vllm
PYTHONPATH=/workspace/FlagGems-vllm/src \
FLAGGEMS_VLLM_FLASH_MLA_TLE=0 \
FLAGGEMS_VLLM_FLASH_MLA_TLE_VARIANT=triton \
uv run --active --no-project pytest -q benchmark/test_flash_mla.py -s \
  --level core --warmup 10 --iter 20 \
  --metrics latency_base --metrics latency --metrics speedup
```

### 2.3 单 Case Profile

```bash
cd /workspace/FlagGems-vllm
PYTHONPATH=/workspace/FlagGems-vllm/src \
FLAGGEMS_VLLM_FLASH_MLA_TLE=1 \
FLAGGEMS_VLLM_FLASH_MLA_TLE_VARIANT=3wg \
/workspace/gemms_env/bin/python tools/profile_flash_mla_single.py --impl gems --seqlen 8192

# 也支持 --impl vllm 来跑 baseline
/workspace/gemms_env/bin/python tools/profile_flash_mla_single.py --impl vllm --seqlen 8192
```

### 2.4 ad-hoc Benchmark（快速对比多个场景）

```bash
cd /workspace/FlagGems-vllm
PYTHONPATH=/workspace/FlagGems-vllm/src \
FLAGGEMS_VLLM_FLASH_MLA_TLE=1 \
FLAGGEMS_VLLM_FLASH_MLA_TLE_VARIANT=auto \
/workspace/gemms_env/bin/python -c "
import torch, os, sys, time, math
sys.path.insert(0, '/workspace/FlagGems-vllm/src')
import triton, flaggems_vllm
from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache, get_mla_metadata
# ... (see optimization_summary.md for full script)
"
```

### 2.5 环境变量说明

| 变量 | 值 | 说明 |
|------|-----|------|
| `FLAGGEMS_VLLM_FLASH_MLA_TLE` | `0`/`1` | 启用/禁用 TLE path |
| `FLAGGEMS_VLLM_FLASH_MLA_TLE_VARIANT` | `auto`/`3wg`/`splitkv`/`persistent`/`2wg`/`none`/`triton` | 选择 kernel 变体；`persistent` 为长序列实验路径，`triton` 仅用于测原始基线 |

用户性能测试和实际使用均应选择 `auto` 模式，由入口根据输入自动选择内部实现。

---

## 3. 性能演进总览

文档开头的“当前最佳结果”表维护当前最优版本。已有历史结果按当时记录保留；从下一次有效优化开始，使用相同 `auto` benchmark 重测，在对应优化条目中保存当次完整对比表，并在结果优于当前最佳时同步更新开头表格。

---

## 4. 优化尝试记录

### 4.1 尝试 #1: "Independent Softmax" — ❌ 被否决

**思路**: 消除 cross-WG softmax max 交换，让每个 consumer 独立做 softmax。

**Twill solver 结果**: II 仍然 = 8，没有理论优势。

**结果**: 用户直接否决（"这个优化已经被否决了"），未实现。

### 4.2 尝试 #2: TLE Split-KV (BH=64) — ✅ 功能正确，性能差

**思路**: 实现 split-KV 架构，每个 block 处理部分 K blocks。Grid = (head_groups, batch, splits)。

**问题**:
- Register spilling 严重 (613KB local memory spill, 14656 shared memory spill requests)
- Grid=16（batch=1 时），SM 利用率低 (Waves Per SM = 0.21)
- Duration: 202.69us (vLLM: 49.15us)

**NCU 数据 (batch=1, seqlen=8192)**:
```
Duration:         202.69us
Grid Size:        16
Registers:        255 (max!)
SM Throughput:    7.84%
Memory Throughput: 8.95%
Occupancy:        12.5%
Local Spill:      613KB (100% overhead)
Shared Spill:     14656 requests (100% overhead)
Waves Per SM:     0.21
```

**结论**: 需要降低 register pressure。

### 4.3 尝试 #3: Split-KV BH=16 — ✅ 巨大成功

**思路**: 将 BH 从 64 降到 16。`acc_l[16,256]` + `acc_r[16,256]` = 8192 float32，远低于 BH=64 时的 32768 float32，register pressure 大幅降低。

**修改**:
- 新增 `TLE_FLASH_MLA_SPLITKV_BH = 16`
- 创建独立的 TMA descriptor（`block_shape=[16, 256]`）
- 自适应 BLOCKS_PER_SPLIT（见 4.4）

**NCU 数据 (batch=1, seqlen=8192)**:
```
Duration:         102.40us  (from 202.69us, 2.0x faster!)
SM Throughput:    23.05%    (from 7.84%)
Local Spill:      0         (from 613KB!)
Shared Spill:     0         (from 14656!)
```

**性能**:
| batch | 改进前 | 改进后 | 提升 |
|-------|--------|--------|------|
| 1, s=8192 | 0.229ms | 0.121ms | **1.9x** |
| 1, s=16384 | 0.273ms | 0.201ms | **1.4x** |

**Bug 修复记录**:
1. LSE 公式: `max * log_scale * ln(2) + log(sum_exp)`
2. Consumer 归一化: 在存储 o_partial 前执行 `acc /= sum_exp`
3. Q tail TMA offset: `2*DPH` 而非 `D` (576)
4. 移除 consumer 中的 early return（TLE 不支持含 pipe ops 的 multi-BB 函数）

### 4.4 尝试 #4: 动态 BLOCKS_PER_SPLIT — ✅ 对长序列有效

**思路**: 根据 max_nk (K block 总数) 动态调整 BLOCKS_PER_SPLIT。

**最终公式**:
```python
if max_nk <= 128:    BLOCKS_PER_SPLIT = 8
elif max_nk <= 384:  BLOCKS_PER_SPLIT = 16
else:                BLOCKS_PER_SPLIT = 32
```

**效果**: seqlen=16384 从 0.212ms 降到 0.180ms (15% improvement)，seqlen=32768 从 0.433ms 降到 0.350ms (19% improvement)。

### 4.5 尝试 #5: Split-KV Lite (非 TLE) — ✅ 对 batch 3-8 有效

**思路**: 基于原始 Triton kernel 加 split 维度，不用 TLE。避免 TLE 的 warp_specialize overhead。

**性能**: batch=4, s=8192: 0.284ms (vs 之前 TLE splitkv 的 0.80ms)

**使用条件**: batch 3-8 且 variant="none" 时启用。

**Bug 修复**: 当 TLE=1 且 auto 选择 "none" 时，splitkv_lite 之前被 `_can_use_tle_flash_mla()` 误判跳过。修复：在 `use_splitkv_lite` 条件中加入 `variant == "none"` 判断。

### 4.6 尝试 #6: 预计算 variant 避免重复计算 — ✅ 消除开销

**问题**: 每次 `flash_mla()` 调用都会执行 `cache_seqlens.max().item()` (GPU→CPU sync, ~0.15ms)，以及两次 `_flash_mla_tle_variant()` 读环境变量。

**修复**:
1. 将 variant 计算提前到函数顶部 (`_effective_variant`)
2. 移除 `max().item()` 调用（auto 选择只用 `batch_size` 和 `max_seqlen_pad`）
3. 当 variant="none" 时跳过整个 TMA descriptor 创建

### 4.7 尝试 #7: num_splits=1 (消除 combine) — ❌ 性能灾难

**思路**: 对于 batch>=16，设置 num_splits=1（不分片），让每个 block 处理全部 128 K blocks。期望通过消除 combine kernel 来节省时间。

**结果**: batch=32 从 0.668ms 骤降到 3.117ms (4.7x 慢！)

**根因**: 每个 block 串行处理全部 128 K blocks（no splits = no parallelism within a batch），128 blocks/78 SMs = 大量 blocks 排队等待。SM 上每个 block 需要处理全量 K，无法利用多 SM 并行。

**教训**: 牺牲并行度来减少 overhead 是错误的方向。更多 splits = 更多并行度 = 更好性能。

### 4.8 尝试 #8: Persistent Kernel (TLE) — ⚠️ 未完成

**思路**: 模仿 vLLM，Grid = 78（=SM 数量），每个 block 用 tl.atomic_add 抢 tile，循环处理。

**问题**: `tle.gpu.alloc` 和 `tle.pipe` 需要放在循环外面（它们是一次性的 shared memory 分配），但 `warp_specialize` 也需要在 pipe 创建之后。在 TLE 中循环调用 `warp_specialize` 的可行性未验证。

**代码已写入但仍需调试**: `_tle_persistent_splitkv_fwd`, `_tle_persistent_splitkv_producer`, `_tle_persistent_splitkv_consumer`。

### 4.9 尝试 #9: splitkv_lite 覆盖 batch=16 + 动态 SPLIT_SIZE — ✅ 中小 batch 有效

**思路**: batch=16 使用 3wg 时 grid=(2,16)=32 blocks，SM 利用率不足；强制 `splitkv_lite` 后更快。继续扫描 split 粒度后发现原固定 `SPLIT_SIZE=16` 过细，combine 和额外启动成本偏高。

**修改**:
- auto 分流改为 `batch > 16 → 3wg`，`batch <= 2 → TLE splitkv`，其余走 `splitkv_lite`
- 新增 `FLAGGEMS_VLLM_FLASH_MLA_SPLITKV_LITE_SPLIT_SIZE` 用于覆盖 split 粒度
- 默认 split 粒度按 batch 分段：`<=4: 24`, `<=8: 32`, `<=12: 48`, `<=16: 64`

**性能 (seqlen=8192, auto)**:
| batch | 改进前 | 改进后 | 说明 |
|-------|--------|--------|------|
| 16 | 0.678ms | 0.409ms | 1.66x faster |
| 12 | - | 0.314ms | 新覆盖范围 |
| 8 | 0.395ms | 0.292ms | 1.35x faster |
| 4 | 0.274ms | 0.247ms | 1.11x faster |

**验证**: `tests/test_flash_mla.py` 通过，batch=1/2 TLE splitkv 路径保持不变。

### 4.10 尝试 #10: batch=128 长序列切到 splitkv_lite — ✅ batch=128 有效

**思路**: 3wg 在 batch=128 长序列下只有约 0.84x vLLM；强制扫描 `splitkv_lite` 发现长序列上 split-combine 虽然多一个 kernel，但更高的 grid 并行度可以超过 3wg。

**修改**:
- auto 分流新增：`batch >= 128 and max_seqlen_pad >= 4096 → splitkv_lite`
- 短序列 `max_seqlen_pad < 4096` 仍走 3wg
- batch>=128 默认 `SPLIT_SIZE`: `<=4352 → 48`, `>4352 → 112`

**官方 core benchmark (batch=128)**:
| max_seqlen_pad | vLLM | 改进前 | 改进后 | ratio |
|----------------|------|--------|--------|-------|
| 1280 | 0.408ms | 0.415ms | 0.416ms | 0.98 |
| 2304 | 0.670ms | 0.741ms | 0.741ms | 0.91 |
| 4352 | 1.206ms | 1.393ms | 1.356ms | 0.89 |
| 8448 | 2.280ms | 2.702ms | 2.575ms | 0.89 |
| 16640 | 4.432ms | 5.316ms | 5.019ms | 0.88 |

**验证**: `tests/test_flash_mla.py` 通过，`benchmark/test_flash_mla.py --level core` 通过。

### 4.11 尝试 #11: splitkv_lite combine BH=8 + main num_stages=2 — ✅ batch=128 有效

**NCU 发现**:
- vLLM main kernel: 2.262ms, grid=78, waves/SM=1.0, SM throughput 91.9%
- 当前 splitkv_lite main: 2.492ms, grid=512, waves/SM=6.56, SM throughput 83.3%
- combine kernel: 29.4us, grid=256, registers/thread=255, 明显比 vLLM combine 的 8.8us 重

**修改**:
- batch>=128 的 splitkv_lite combine `BLOCK_H` 从 64 改为 8
- batch>=128 的 splitkv_lite main `num_stages` 从 H20 默认 3 改为 2
- 保留环境变量覆盖：
  - `FLAGGEMS_VLLM_FLASH_MLA_SPLITKV_LITE_COMBINE_BH`
  - `FLAGGEMS_VLLM_FLASH_MLA_SPLITKV_LITE_COMBINE_WARPS`
  - `FLAGGEMS_VLLM_FLASH_MLA_SPLITKV_LITE_MAIN_WARPS`
  - `FLAGGEMS_VLLM_FLASH_MLA_SPLITKV_LITE_MAIN_STAGES`

**NCU 改进**:
| Kernel | 改进前 | 改进后 |
|--------|--------|--------|
| combine duration | 29.4us | 13.9us |
| combine regs/thread | 255 | 54 |
| combine grid | 256 | 2048 |

**官方 core benchmark (batch=128)**:
| max_seqlen_pad | vLLM | 改进前(#10) | 改进后 | ratio |
|----------------|------|-------------|--------|-------|
| 1280 | 0.410ms | 0.416ms | 0.415ms | 0.99 |
| 2304 | 0.679ms | 0.742ms | 0.742ms | 0.92 |
| 4352 | 1.208ms | 1.356ms | 1.309ms | 0.92 |
| 8448 | 2.277ms | 2.575ms | 2.485ms | 0.92 |
| 16640 | 4.428ms | 5.019ms | 4.833ms | 0.92 |

**剩余差距**: main kernel 仍比 vLLM 慢约 0.22ms，核心差异仍是 vLLM persistent grid=78/waves=1，而 splitkv_lite grid=512/waves≈6.5。

### 4.12 尝试 #12: 长序列 batch>=17 扩大 splitkv_lite 分流 — ✅ batch 17-96 有效

**思路**: batch 17-96 在 `3wg` 下 grid 偏少或 waves 形态不理想。沿用 #11 的 `combine BH=8` 和 `num_stages=2`，扫描发现 `max_seqlen_pad>4352` 时 splitkv_lite 普遍优于 3wg；短序列和 pad=4352 仍保留 3wg（batch=128 的 pad=4352 特例仍用 splitkv_lite S=48）。

**新增分流**:
- `batch>=17 and max_seqlen_pad>4352 → splitkv_lite`
- `SPLIT_SIZE`: `17-19→64`, `20-26→88`, `27-30→96`, `31→104`, `>=32→112`

**seqlen=8192 最新结果**:
| batch | vLLM | ours | ratio |
|-------|------|------|-------|
| 17 | 0.320ms | 0.383ms | 0.84 |
| 18 | 0.335ms | 0.383ms | 0.87 |
| 19 | 0.355ms | 0.383ms | 0.93 |
| 20 | 0.371ms | 0.518ms | 0.72 |
| 24 | 0.443ms | 0.519ms | 0.85 |
| 28 | 0.515ms | 0.569ms | 0.90 |
| 31 | 0.566ms | 0.612ms | 0.93 |
| 32 | 0.582ms | 0.657ms | 0.89 |
| 64 | 1.143ms | 1.293ms | 0.88 |
| 96 | 1.706ms | 1.840ms | 0.93 |
| 128 | 2.286ms | 2.504ms | 0.91 |

**结论**: 扩大分流范围后，长序列的中大 batch 可共享 `splitkv_lite` 策略。当前最佳完整 core 结果见文档开头。

### 4.13 尝试 #13: batch=128 TLE Persistent Grid=78 — ❌ 不进入 auto

**思路**: 对齐 vLLM `grid=78` / `waves=1` 的主 kernel launch。新增显式
`FLAGGEMS_VLLM_FLASH_MLA_TLE_VARIANT=persistent` 实验路径：TLE-Lite
split-KV main kernel 以 78 个 CTA stride 遍历逻辑
`(head_group, batch, split)` tiles，继续复用已有 `splitkv_lite` combine。

**实现边界**:
- 结构化 `tle.pipe` + `warp_specialize` persistent 版本在循环复用 pipe 后，H20 上编译超过 120 秒仍未完成，不能作为可用路径。
- `tle.load(is_async=True)` 应用于送入两个 attention `tl.dot` 的 KV tile 时，触发 `TritonTleLowerAsyncLoad` 类型验证失败；关闭 async 后 KV 主载荷仍不能满足短序列精度阈值。
- 最终实验入口仅在 `max_seqlen_pad >= 8192` 启用 persistent main；较短形状回退现有 auto 路径。TLE-Lite 仅保留在页表加载上。

**正确性**:
```text
FLAGGEMS_VLLM_FLASH_MLA_TLE=1
FLAGGEMS_VLLM_FLASH_MLA_TLE_VARIANT=persistent
pytest -q tests/test_flash_mla.py -s
4 passed
```

**官方 core benchmark (batch=128, persistent 显式入口)**:
| max_seqlen_pad | vLLM | persistent | vLLM / persistent | 实际执行路径 |
|----------------|------|------------|-------------------|--------------|
| 1280 | 0.4074ms | 0.4140ms | 0.984x | auto fallback |
| 2304 | 0.6729ms | 0.7415ms | 0.907x | auto fallback |
| 4352 | 1.2093ms | 1.3094ms | 0.924x | auto fallback |
| 8448 | 2.2822ms | 4.5485ms | 0.502x | TLE persistent |
| 16640 | 4.4327ms | 6.4988ms | 0.682x | TLE persistent |

**结论**: vLLM 的优势不来自 `grid=78` 本身，而来自 persistent CTA 内部手写
CUDA split-KV pipeline / 调度。当前 TLE-Lite 实现把多个 output tile 串行化后显著
变慢，因此不修改 `auto` 分流；入口仅用于继续研究后端能力与 profile。

---

## 5. 实现详解：普通 Attention、Split-KV 与 Combine

本节从算法和代码两侧解释当前文件
`src/flaggems_vllm/ops/flash_mla.py` 中的各条路径。首先需要区分两种概念：

- **实现 variant**：`triton`、`3wg`、`splitkv`、`splitkv_lite`、`persistent`，指
  main kernel 如何计算 attention。
- **combine**：只在 main kernel 将 KV 序列切为多个独立 split 时需要；它不是
  一种 attention 近似算法，而是把多个严格等价的局部 softmax 结果重新合成完整结果。

### 5.1 当前 MLA 数据是什么

当前核心 shape 固定为：

| 符号 | 当前值 | 含义 |
|------|--------|------|
| `B` | `128` | batch 数 |
| `H` / `h_q` | `128` | query head 数 |
| `h_kv` | `1` | 所有 query heads 共享一个 KV head |
| `D` / `d` | `576` | 打分所用的 query/key 维度 |
| `DV` / `dv` | `512` | 输出 value 维度 |
| `BK` / `BLOCK_N` | `64` | 每次处理的 token/KV block 大小 |
| `BH` / `BLOCK_H` | 取决于实现 | 一个 CTA 同时处理的 query heads 数 |

MLA 的 key/value 被压在同一个 cache row 中：

```text
blocked_k[token, 0:512]     = latent/value 部分，同时参与 q_nope · k_nope
blocked_k[token, 512:576]   = RoPE key 部分，参与 q_pe · k_pe

q[head, 0:512]              = q_nope
q[head, 512:576]            = q_pe
```

因此对每个 query head 和 token，score 是：

```text
score = (q_nope @ k_nope + q_pe @ k_pe) / sqrt(576)
output = softmax(score over all tokens) @ value
```

代码中 `v_c` 实际读取 `blocked_k[..., :512]`，它既作为 `k_nope` 参与第一项
dot，又直接作为 value 参与输出累积。

### 5.2 普通 Triton 路径：一个 CTA 算完整序列

基础实现是 `flash_mla_attn_kernel`。它的 grid 为：

```text
grid = (ceil(H / BH), B)
H20 上 BH=64，所以 batch=128 时 grid = (2, 128) = 256 CTAs
```

一个 CTA 固定负责一个 `(batch_id, head_group)`：

```text
CTA
  读取 BH 个 query heads
  从 token block 0 循环到最后一个 token block
  在线更新 softmax 与输出累积值
  直接写最终 output
```

为了不保存整个 attention 矩阵，它使用 online softmax。每读入一个 token
block，维护三个量：

| 状态 | 形状 | 含义 |
|------|------|------|
| `e_max` | `[BH]` | 每个 head 已见 score 的最大值 |
| `e_sum` | `[BH]` | 以 `e_max` 为基准的指数和 |
| `acc` | `[BH, DV]` | 同一基准下的 value 加权和 |

当新 block 的最大值更大时，旧累积会乘
`exp(old_max - new_max)` 后继续使用，因此结果与一次性 softmax 等价。
循环结束后：

```text
output = acc / e_sum
```

这条路径没有中间缓冲，也没有 combine。问题是每个 CTA 必须独自走完整个
KV 序列；长序列时单 CTA 工作量太重，不能通过 KV 方向的更多 CTA 并行加速。

### 5.3 Split-KV 的核心思想

Split-KV 把同一条 KV 序列沿 token block 方向切段：

```text
完整 KV blocks:  [ 0 ................. NK-1 ]
split 0:         [ 0 ..... S-1 ]
split 1:         [ S ... 2S-1 ]
split 2:         [ 2S ...... ]
```

其中：

```text
NK = ceil(max_seqlen_pad / BK)
S  = SPLIT_SIZE 或 BLOCKS_PER_SPLIT
num_splits = ceil(NK / S)
```

main kernel 的 grid 增加 `split_id` 一维。一个 CTA 不再处理完整序列，而只处理：

```text
(head_group, batch_id, split_id)
```

优势是同一个 batch/head 的 KV 工作可以分给多个 CTA 并行执行。代价是每个
split 只能输出局部结果：

```text
O_partial[split, batch, head, dv]
LSE_partial[split, batch, head]
```

随后必须启动 combine kernel 得到最终 output。

### 5.4 为什么 Partial Output 可以精确 Combine

假设 split `s` 负责一段 token，它计算：

```text
LSE_s = log(sum_j exp(score_j))              # j 只属于 split s
O_s   = sum_j softmax_within_split(score_j) * V_j
```

注意 `O_s` 已在 split 内归一化，不能直接相加。完整 softmax 中，这个 split
整体应占的权重为：

```text
w_s = exp(LSE_s) / sum_t exp(LSE_t)
```

所以最终输出为：

```text
O = sum_s w_s * O_s
```

为避免 `exp(LSE_s)` 溢出，combine kernel 先找：

```text
max_lse = max_s(LSE_s)
w_s = exp(LSE_s - max_lse)
O = sum_s(w_s * O_s) / sum_s(w_s)
```

这正是两个 combine kernel 的实现方式：

| Main 实现 | Combine 实现 | 中间布局 |
|-----------|--------------|----------|
| `flash_mla_splitkv_kernel` / persistent 实验 | `flash_mla_splitkv_combine_kernel` | `[split, batch, head, dv]` 与 `[split, batch, head]` |
| `_tle_splitkv_fwd` | `_tle_splitkv_combine` | `[split, batch * head, dv]` 与 `[split, batch * head]` |

因此 combine 的存在不是额外近似；只要 partial `O_s` 与 `LSE_s` 正确，结果
在浮点误差范围内等价于完整序列 attention。

### 5.5 `splitkv_lite`：当前 batch=128 长序列默认实现

`splitkv_lite` 不是 TLE Struct kernel。它由普通 Triton 的两个函数组成：

```text
flash_mla_splitkv_kernel          # main: 每个 CTA 处理一个 split
flash_mla_splitkv_combine_kernel  # combine: 按 LSE 加权合并 partial
```

main kernel 与基础 Triton 路径的主要区别只有 `split_id`：

```text
main grid = (ceil(H / BH), B, num_splits)
BH = 64 on H20
```

它仍在寄存器中维护 `e_max / e_sum / acc`，但循环只覆盖自己的 KV 段；最后将
归一化后的 `O_partial` 和 `LSE_partial` 写入 global memory。

combine kernel 不重新读取 KV cache，也不重算 QK。它只读取较小的 partial
buffer，用上述 LSE 权重公式合并：

```text
combine grid = (ceil(H / combine_BH), B)
batch >= 17 时 combine_BH = 8，否则为 64
```

为什么 combine 使用更小的 `BH=8`？combine 的累积器形状为
`[BH, DV]`。`DV=512` 很大；原 `BH=64` 需要维护大量 float32 累积值，曾达到
`255 registers/thread`。降为 `BH=8` 后会产生更多小 CTA，但寄存器压力明显下降，
batch=128 实测 combine 从 `29.4us` 降到 `13.9us`。

`SPLIT_SIZE` 则控制 main 与 combine 之间的平衡：

| `SPLIT_SIZE` 变化 | Main 并行度 | Partial/Combine 成本 | 风险 |
|-------------------|------------|----------------------|------|
| 更小 | 更多 split，更高 KV 并行度 | 更多 partial，combine 更重 | launch/合并开销过大 |
| 更大 | 更少 split | combine 更轻 | main CTA 串行工作过多 |

当前 `batch=128` 的具体计算如下：

| `max_seqlen_pad` | `NK=pad/64` | `SPLIT_SIZE` | `num_splits` | main grid | combine grid (`BH=8`) |
|------------------|-------------|--------------|--------------|-----------|------------------------|
| `4352` | `68` | `48` | `2` | `2*128*2 = 512` | `16*128 = 2048` |
| `8448` | `132` | `112` | `2` | `512` | `2048` |
| `16640` | `260` | `112` | `3` | `768` | `2048` |

这解释了为什么它虽然多启动一次 combine，却在长序列上优于 `3wg`：main
有足够多的 KV 方向 CTA 可以铺满 SM。

### 5.6 TLE `splitkv`：面向小 batch 的 warp-specialized 实现

TLE split-KV 的算法与 `splitkv_lite` 相同：main 产出 partial 与 LSE，然后
combine。不同点是单个 main CTA 内部采用 TLE Struct 的 producer/consumer：

```text
_tle_splitkv_fwd
  ├── _tle_splitkv_producer: 读取 KV -> shared-memory pipe
  └── _tle_splitkv_consumer: 读取 Q，做 dot / online softmax / partial output

_tle_splitkv_combine: 合并多个 split
```

主要参数：

| 参数 | 值/规则 | 原因 |
|------|---------|------|
| `BK` | `64` | 每轮 KV token block |
| `BH` | `16` | 压低 consumer 中输出累积器的寄存器压力 |
| `BLOCKS_PER_SPLIT` | `NK<=128: 8`, `NK<=384: 16`, 否则 `32` | 长序列减少过多 split/合并开销 |
| main grid | `(ceil(H/16), B, num_splits)` | KV split 并行 |
| combine grid | `(ceil(B*H/16),)` | flatten batch/head 行进行合并 |

这里 `BH=16` 非常关键。consumer 为输出维护：

```text
acc_l[BH, 256] + acc_r[BH, 256]
```

如果 `BH=64`，float32 累积器极大，曾造成严重 local/shared spilling；降为
`BH=16` 后 profile 中 spilling 消失。它对很小 batch 有价值，因为增加
`split` 维能弥补 batch 维并行度不足；对于 batch=128，TLE pipe 与
warp-specialize 的额外开销不如 `splitkv_lite` 合适。

### 5.7 TLE `3wg`：无 Combine 的单 CTA 流水线

`3wg` 的目标不是沿 KV 方向制造更多 CTA，而是在一个 CTA 内用 producer 和
两个 consumer 重叠加载/计算：

```text
_tle_flash_mla_dense_fwd
  ├── producer: 交替准备 K block pair
  ├── consumer0: 负责 output 左半部分，并与 consumer1 交换 softmax 状态
  └── consumer1: 负责 output 右半部分，并与 consumer0 交换 softmax 状态
```

参数和输出特征：

| 项目 | 值 |
|------|----|
| `BH` | `64` |
| `BK` | `64` |
| `PAIR_BLOCKS` | `2` |
| grid | `(ceil(H/64), B)` |
| partial buffer | 无 |
| combine kernel | 无，main 直接写最终 output |

`3wg` 的优点是避免 partial 写回与 combine launch，对较短序列有利。它的限制
是 grid 不含 split 维；当单个 CTA 要处理很长的 KV 序列时，无法像
`splitkv_lite` 一样把这部分工作扩散到更多 CTA。因此 batch=128 的短序列
`1280/2304` 使用 `3wg`，长序列则切至 `splitkv_lite`。

### 5.8 TLE `2wg`：两 consumer 的备选 dense 路径

显式 `variant=2wg` 同样不切 KV，也不需要 combine。它由两个 consumer
分别计算一对 KV blocks 中的 `ck0` 与 `ck1`，再交换 max、probability 与
normalization sum，以便各自写 output 的一半：

```text
_tle_flash_mla_dense_2wg_fwd
  ├── consumer0: 处理 ck0，累积 output 左半 `[0:256]`
  └── consumer1: 处理 ck1，累积 output 右半 `[256:512]`
```

与 `3wg` 相比，它没有单独的 KV producer，两个 consumer 自己读取 KV；同时
使用更小的 `BH=32`。它是可以手动选择的比较/实验路径，当前 `auto` 不选择它，
因为现有测试 shape 下 `3wg` 或 `splitkv_lite` 更合适。

| 项目 | `2wg` | `3wg` |
|------|-------|-------|
| worker 构成 | 2 个 consumer | producer + 2 个 consumer |
| `BH` | `32` | `64` |
| 是否 split / combine | 否 / 否 | 否 / 否 |
| 是否进入 `auto` | 否 | 是，适用于部分非长序列 shape |

### 5.9 `persistent` 实验：Grid=78 不等于 vLLM

显式 `variant=persistent` 复用了 `splitkv_lite` 的 partial buffer 和 combine，
只把 main kernel 改为：

```text
main grid = (78,)        # H20 SM 数
每个 CTA: for tile_id in pid, pid + 78, ... 依次处理多个逻辑 split tile
```

逻辑 tile 仍是 `(head_group, batch_id, split_id)`。因此它验证的是“固定一波
CTA 调度”本身，而不是完整复现 vLLM CUDA kernel。

实测它在长序列明显慢于默认路径：

| pad | `auto` (`splitkv_lite`) | TLE persistent | 原因 |
|-----|-------------------------|----------------|------|
| `8448` | `2.4837ms` | `4.5485ms` | 每个 CTA 串行承担多个逻辑 tile |
| `16640` | `4.8204ms` | `6.4988ms` | 同上，且单 CTA 负担更重 |

vLLM 的 `grid=78` 能快，是因为其 CTA 内还包含专门为 SM90 编写的 tile
scheduler、split-KV pipeline 与资源控制，而不是仅因为 CTA 数恰好等于 SM 数。

### 5.10 所有实现一张表

| 实现 | 技术 | 是否切 KV | 是否 Combine | 主并行维度 | 当前角色 |
|------|------|-----------|--------------|------------|----------|
| `triton` 基线 | Triton | 否 | 否 | `(head_group, batch)` | 原始性能对照 |
| `3wg` | TLE Struct + warp specialization | 否 | 否 | `(head_group, batch)`，CTA 内流水 | batch=128 短序列默认 |
| `2wg` | TLE Struct + warp specialization | 否 | 否 | `(head_group, batch)`，双 consumer | 显式实验路径 |
| `splitkv_lite` | Triton | 是 | `flash_mla_splitkv_combine_kernel` | `(head_group, batch, split)` | batch=128 长序列默认 |
| `splitkv` | TLE Struct + pipe | 是 | `_tle_splitkv_combine` | `(small head_group, batch, split)` | 小 batch 路径 |
| `persistent` | TLE-Lite 实验 | 是 | 复用 lite combine | 78 CTA 循环逻辑 tiles | 研究入口，不进 auto |
| vLLM baseline | 手写 CUDA SM90 | 是 | CUDA combine | 78 persistent CTAs + 内部调度 | 当前目标基线 |

### 5.11 读代码时的调用链

实际入口是 `flash_mla()`，可按以下顺序阅读：

```text
flash_mla()
  1. _flash_mla_auto_select_variant() 根据 batch/pad 得到 variant
  2. 若选择 splitkv_lite 或 persistent:
       flash_mla_splitkv_kernel 或 flash_mla_splitkv_persistent_tle_kernel
       -> flash_mla_splitkv_combine_kernel
       -> return
  3. 若选择 TLE splitkv:
       _tle_splitkv_fwd
       -> _tle_splitkv_combine
       -> return
  4. 若选择 TLE 3wg/2wg:
       _tle_flash_mla_dense_fwd 或 _tle_flash_mla_dense_2wg_fwd
       -> return
  5. 否则:
       flash_mla_attn_kernel
```

对当前官方 benchmark 的 `batch=128`，可以简化成：

```text
pad=1280/2304       -> TLE 3wg -> 直接 output
pad=4352/8448/16640 -> splitkv_lite main -> combine -> output
```

---

## 6. 最终架构

### 6.1 三层 Auto Selection

```
flash_mla() 调用
├── batch > 16   →  3wg or splitkv_lite
│   TLE kernel: producer + consumer0 + consumer1
│   BH=64, BK=64, PAIR_BLOCKS=2
│   Grid: (heads/64, batch)
│   优势: 生产者预取，双消费者流水线
│   batch>=128 and max_seqlen_pad>=4096 时改用 splitkv_lite
│   batch>=17 and max_seqlen_pad>4352 时也改用 splitkv_lite
│
├── batch <= 2   →  TLE splitkv (BH=16)
│   TLE kernel: producer + consumer (2-warp-group)
│   BH=16, BK=64, BPS adaptive
│   Grid: (heads/16, batch, num_splits)
│   优势: 零 register spilling，128+ blocks 并行
│
└── batch 3-16   →  splitkv_lite (非 TLE，在长序列启用)
    Original triton kernel + split dimension
    BH=64, BK=64, SPLIT_SIZE adaptive by batch
    Grid: (heads/64, batch, num_splits)
    优势: 避免 TLE overhead
```

### 6.2 关键不变式

- **3wg**: 2 个 K block pair 交替预取，consumer0 处理左半维度，consumer1 处理右半
- **splitkv**: 每个 block 处理独立 K range，独立 softmax，最后 LSE combine
- **splitkv_lite**: 每个 block 处理独立 K range，独立 softmax，最后 LSE combine
- **persistent 实验**: 与 `splitkv_lite` 使用相同 partial/combine，仅改变 main grid 调度
- **常用 tile 参数**: `BK=64`；`BH=64` (`3wg`/`splitkv_lite`) 或 `BH=16` (TLE `splitkv`)

---

## 7. NCU 分析方法

### 7.1 基础命令

```bash
# Full profile (最详细，文件大)
 ncu \
  --target-processes application-only \
  --profile-from-start off \
  --set full \
  -o /tmp/report_name \
  /workspace/gemms_env/bin/python your_script.py

# Metrics-only (轻量，只看特定指标)
 env PYTHONPATH=/workspace/FlagGems-vllm/src \
  ncu \
  --target-processes application-only \
  --kernel-name regex:"flash_mla" \
  --metrics gpu__time_duration.sum,dram__bytes_read.sum,launch__grid_size \
  --launch-skip 1 --launch-count 1 \
  /workspace/gemms_env/bin/python tools/profile_flash_mla_single.py --impl gems --seqlen 8192
```

### 7.2 常用 Metrics

| Metric | 含义 |
|--------|------|
| `gpu__time_duration.sum` | Kernel GPU 时间 |
| `dram__bytes_read.sum` | DRAM 读取量 |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | DRAM 带宽利用率 |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | SM 计算利用率 |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | Active warp 比例 |
| `launch__grid_size` | Grid 维度 |
| `launch__registers_per_thread` | 每线程寄存器数 |
| `launch__shared_mem_per_block_dynamic` | 动态 shared memory / block |
| `launch__occupancy_limit_shared_mem` | Shared memory 是否限制 occupancy |
| `launch__occupancy_limit_registers` | Register 是否限制 occupancy |
| `smsp__warp_issue_stalled_*` | Warp stall 原因分析 |

### 7.3 读报告

```bash
# 文本模式查看
 ncu --import /tmp/report_name.ncu-rep --page details 2>/dev/null | \
  grep -E "Kernel|Duration|Grid|Registers|Spilling|Waves|Throughput"

# CSV 导出
 ncu --import /tmp/report_name.ncu-rep --page details --csv 2>/dev/null > report.csv
```

### 7.4 带 profiler API 的脚本模板

```python
import torch

# warmup
for _ in range(3):
    your_kernel(...)
torch.cuda.synchronize()

# profiled run
torch.cuda.cudart().cudaProfilerStart()
your_kernel(...)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
```

### 7.5 关键 NCU 发现记录

| Kernel | Duration | Grid | Regs | SMem | Spilling | Waves |
|--------|----------|------|------|------|----------|-------|
| vLLM splitkv | 49.15us | 78 | 245 | 230KB | 0 | 1.00 |
| TLE splitkv BH=64 | 202.69us | 16 | 255 | 164KB | 613KB+14656 | 0.21 |
| TLE splitkv BH=16 | 102.40us | - | - | - | **0** | - |
| vLLM combine | 16.77us | 16 | 46 | 2KB | 0 | - |

---

## 附录 A: 自动分流逻辑

```python
TLE_FLASH_MLA_BK = 64
TLE_FLASH_MLA_BH = 64           # for 3wg
TLE_FLASH_MLA_SPLITKV_BH = 16   # for splitkv (smaller to avoid register spilling)

def _flash_mla_auto_select_variant(batch_size, seqlen):
    if batch_size >= 128 and seqlen >= 4096:
        return "none"     # fall through to splitkv_lite
    if batch_size >= 17 and seqlen > 4352:
        return "none"     # fall through to splitkv_lite
    if batch_size > 16:
        return "3wg"      # TLE pair-block interleave
    elif batch_size <= 2:
        return "splitkv"  # TLE split-KV with BH=16
    else:
        return "none"     # fall through to splitkv_lite

def _flash_mla_splitkv_lite_split_size(batch_size, seqlen):
    if batch_size >= 128:
        if seqlen <= 4352: return 48
        return 112
    if batch_size >= 32: return 112
    if batch_size >= 31: return 104
    if batch_size >= 27: return 96
    if batch_size >= 20: return 88
    if batch_size >= 17: return 64
    if batch_size <= 4:  return 24
    if batch_size <= 8:  return 32
    if batch_size <= 12: return 48
    return 64

def _flash_mla_splitkv_lite_combine_bh(batch_size):
    if batch_size >= 17: return 8
    return 64

def _flash_mla_splitkv_bps(max_nk):
    if max_nk <= 128:   return 8
    elif max_nk <= 384: return 16
    else:               return 32
```

## 附录 B: vs vLLM 剩余差距分析

**大 batch (≥32)**:
- 3wg 达到 84-87% vLLM，差距主要来自 pair-block pipe 同步开销和 TLE abstraction
- 进一步优化方向：减少跨 WG pipe 次数，优化 register allocation

**中等 batch (16)**:
- 3wg 仅有 45%，因为 grid=(2,16)=32 blocks，SM 利用率不足
- 需要为这个 batch range 设计专门的策略

**小 batch (≤8)**:
- TLE splitkv BH=16: 24-34% vLLM
- **根本限制**: TLE warp_specialize + pipe 有 ~100us 固定开销，vLLM CSLA CUDA 可达 42us
- 要达到 90% 需要写 CUDA C++ persistent kernel 或 TLE-Raw 内联
