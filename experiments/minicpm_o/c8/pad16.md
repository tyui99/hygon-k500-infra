# K500 · 8 行输入补至 16 行的反例

MiniCPM-o 单卡 TP1，仅在隔离副本的 UnquantizedLinearMethod.apply 入口执行下列分支。沿用 c8 默认配置及 1/2/4/8 桶。未区分同形状的 Prefill。无额外常驻权重副本。

```python
w = layer.weight
if (
    bias is None and x.ndim == 2 and x.shape[0] == 8 and x.is_cuda
    and x.dtype == w.dtype == torch.bfloat16
    and x.is_contiguous() and w.is_contiguous()
    and tuple(w.shape) == (24576, 4096)
    and getattr(layer, "prefix", "").endswith("gate_up_proj")
):
    return torch.mm(torch.nn.functional.pad(x, (0, 0, 0, 8)), w.T)[:8]
```

A 原生，B 补行。每次独立启动后预热一条，16 kHz FLEURS 中文 8 条再英文 8 条，C1 一遍，C8 两轮各两遍，C4 一轮两遍。每块每臂 C8 共 128 请求，按总墙钟计速，P95 最近秩，按服务序号、轮次与输入位置配对。两块复用同一语料。

|块|请求/s A→B|P95 ms A→B|归一化输出不同|英文编辑 A→B|
|---|---|---|---|---|
|k8pad01 BAAB|2.9202→3.1404|3614→3324|0/128|52→52|
|k8pad02 ABBA|2.9201→3.1578|3615→3324|1/128|52→56|

中文均 144 次编辑。第二块 448 个计量请求均记录到匹配结束 token，首块只有客户端检查。B1 第二轮 en2 第二遍相对 A1 编辑数 1→5。C4 负控也有波动，不能把退化直接归因于算子。吞吐提升 7.54% 和 8.14%，超过原预测 3–6%，仍低于目标且复验质量未过。停止推广。
