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
