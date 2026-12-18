# BF16 QKV 投影随输入行数变化

在单张空闲且已分配的海光 K500SM_AI 上，使用已安装厂商 PyTorch 的环境，从仓库根目录运行：

```sh
python3 experiments/qkv/repro.py
```

无需模型、音频或 SGLang 服务。脚本使用当前可见的默认设备。海光 PyTorch 使用 `cuda` 接口。DTK 26.04，预检包版本 2.9.0+das.opt1.dtk2604。2026-12-17 实测退出码 0，启动时出现可选 triton.backends.hcu 导入告警。

```text
torch=2.9.0 changed=1264 total=3735552
```

每次取同一输入的前 82 行与全部 348 行，乘以同一份转置权重，比较前 76 行。分母为 8 × 76 × 6144。非零表示两种形状的结果未逐元素相等。不同运行栈无需复现同一计数。该实验没有启用 SGLang 确定性模式，不能据此判定后端错误或某个结果更准确。

[服务侧定位](../minicpm_o/c8/arrival-drift.md) 记录 MiniCPM-o 4.5 如何从到达时机追到第 5 个生成 token。合成对照只复现形状敏感性，不能单独复现转写。相关的 [Decode 补行实验](../minicpm_o/c8/pad16.md) 未通过质量门槛。

## SGLang 注册路径

在上述海光环境加 SGLang 1.0.0，独立进程运行。该开关在模块导入时读取。默认路径在本机调用缺失的 `deep_gemm.bf16_gemm_nn`，因此先禁用该分支。脚本使用当前版本的内部接口，只在本进程覆盖 ATen 注册。

```sh
SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0 python3 experiments/qkv/registered.py
```

K500SM_AI 单卡单次记录。每种形状一组随机输入，固定形状复算均逐元素一致。跨形状只比较前 76 行。时间为设备事件测得的单次矩阵乘法微秒数，预热后每组 10 次，共 5 组取中位数。原生先跑，注册后再跑，未平衡顺序。

|投影形状 N×K|路径|差异元素 / 总数|82 行 μs|348 行 μs|
|---|---|---:|---:|---:|
|MiniCPM-o 6144×4096|原生|154 / 466944|317.65|1069.36|
|同上|注册|0 / 466944|489.98|991.08|
|Qwen3-ASR 4096×1024|原生|0 / 311296|80.98|128.81|
|同上|注册|0 / 311296|200.61|200.87|

确认 DeepGEMM 分支关闭，注册函数命中 224 次（4 个形状各 56 次）。短矩阵开销上升。这里仅调用确定性推理使用的算子注册入口，未加载模型。零差异只适用于本次样本，不能推断服务精度、图重放或端到端性能。对照思路可参考 [vLLM 跨批次矩阵测试](https://github.com/vllm-project/vllm/blob/main/tests/v1/determinism/test_matmul_batch_invariant.py)。

### Omni 服务验证

K500SM_AI，DTK 26.04，SGLang 1.0.0，Omni 35c366d，经海光适配。启动前同样禁用上述 DeepGEMM 分支。Qwen3-ASR-0.6B 单开确定性模式后自动选择 FA3，当前环境缺少 `sgl_fa3`。显式传入以下组合后完成图捕获和请求：

```sh
--asr.engine.enable_deterministic_inference true --asr.engine.attention_backend triton
```

公开 FLEURS 中英文各 8 条，16 kHz 和同源 48 kHz，每轮按 C1、C4、C8 顺序各 32 次。容量和最大图桶均为 8，开启异步 Decode、编码及 Prefill/Decode 图，固定 Triton Decode KV 分割。下表吞吐为每档 32 除以两种采样率累计秒数，差异按同轮同采样率与串行归一化文本比较。

|配置|C1 请求/s|C4 请求/s|C8 请求/s|C4 差异|C8 差异|
|---|---:|---:|---:|---:|---:|
|历史常规，四轮|3.03–3.11|7.40–7.69|10.93–11.24|4/128|1/128|
|确定性组合，首轮|0.59|1.58|2.64|0/32|0/32|
|同进程第二轮|0.66|3.02|4.95|0/32|0/32|

确定性组合每档每轮中文 CER 42/484，英文 WER 24/404，与历史串行一致。历史 C4 每轮英文 26/404。重复样本不增加独立语料数。两轮速度波动大，未交错，且同时涉及采样、Attention 与算子注册，不能单独归因给 QKV。仅作为排查路径。

MiniCPM-o 4.5 使用相同的两个选项，前缀改为 `--thinker.engine`。完整注册在首条请求的 Whisper SDPA 进入 `bmm_kernel_persistent` 时失败，共享内存需要 66048 字节，设备上限 65536。仅在隔离进程将 ModelRunner 的注册调用改为 `enable_batch_invariant_mode(enable_bmm=False)`，保留原生 BMM，完成下列诊断。此为部分注册，不能代表完整确定性模式。

中英文各 8 条，串行 16 次与历史归一化结果相同。C8 每轮重复这组输入两遍，6 轮按常规、延迟、延迟、常规、常规、延迟交错。延迟仅对从零计第 26 号请求在取得并发槽后等待 75 ms。吞吐按三轮总请求数除以总秒数，包含等待。历史对照取相同顺序的一次运行。

|C8|请求/s|偏离串行|中文 CER|英文 WER|
|---|---:|---:|---:|---:|
|历史常规|2.920|9/96|108/1452|39/1212|
|部分注册常规|1.458|0/96|108/1452|48/1212|
|历史延迟|2.927|12/96|108/1452|51/1212|
|部分注册延迟|1.460|2/96|108/1452|55/1212|

延迟组两处变化都出现在第二轮延迟实验，位置为请求 10 和 24。比较的是归一化词序列，不等同于模型 token。稳定性改善未带来英文 WER 改善。服务退出有 semaphore 清理告警。以上为开发环境诊断，未发布完整服务探针，不作为默认部署配置。

### BMM 共享内存复现

同一环境独立进程，禁用 DeepGEMM。下面的 FP32 合成样本复现相同的 66048 / 65536 字节报错。服务未记录失败输入的 dtype 和步长，尚无法确认是同一特化。

```python
import torch
from sglang.srt.batch_invariant_ops.batch_invariant_ops import bmm_batch_invariant

a = torch.randn(8, 127, 64, device="cuda", dtype=torch.float32)
b = torch.randn_like(a).transpose(1, 2)
bmm_batch_invariant(a, b)               # 转置视图通过
bmm_batch_invariant(a, b.contiguous())  # 超限
```

在同一内核的 FP32 配置中维持 K 分块 32，将 num_stages 从 3 改成 1 后，两种布局均通过，批量 1 与 8 的首项相同，相对原生 BMM 的最大绝对差为 0。BF16 默认两种布局都通过。FP16 默认转置视图也超限，改为 K 分块 32、单阶段后通过。这里只验证了合成输入，未测该配置的服务性能。

后续见[选择性 QKV 与 BMM 分块实测](selective.md)，包含固定原生输出与候选自身串行输出两种对照。
