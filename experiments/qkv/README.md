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
