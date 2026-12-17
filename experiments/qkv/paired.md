# MiniCPM-o 4.5 ASR · 逐请求对照

只做诊断，不宣称端到端加速。K500SM_AI 单卡，DTK 26.04，SGLang 1.0.0，Omni 35c366d 海光适配环境。16 条 FLEURS 公开样本重复运行，样本数不随重复次数增加。生成前缀和缓存仅在进程中使用。

## 用 Omni 现有记录配对

[上游 ASR 任务](https://github.com/sgl-project/sglang-omni/blob/be925a61fdd025129229b963d3a45b1528d46411/benchmarks/tasks/asr_benchmark.py)已有逐条结果与 input_sha256。两次运行取同一语言、同一分词和归一化版本、同一并发、相同请求顺序，各自过滤出一个并发档。按 repeat 和 id 联结，保留失败分母。仅汇报计数，原始记录可能含转写和参考文本，不要公开。

```python
from tools.omni_asr_pairs import compare

counts = compare(baseline_records, candidate_records, baseline_sha256, candidate_sha256)
```

按每条 WER 下降、相等或上升分类。相等时另分转写相同和转写变化。此表不能替代语料级 WER，也不能把未评分的观察算成稳定。

下表由旧客户端脱敏记录映射为同一字段后复算，未使用上游完整 benchmark。用文件内容校验两组输入一致，在同一轮按请求位置和样本配对，归一化文本以摘要比较，错误率用编辑数除以参考长度。C8 六轮每轮 32 个请求，按常规、扰动、扰动、常规、常规、扰动顺序，扰动时第 27 个请求延迟 75 ms。仅列英文 96 次观察。

|相对原生|改善|相同|变差|漏评|
|---|---:|---:|---:|---:|
|仅 Prefill QKV|10|71|15|0|
|全局确定性加 BMM 分块|10|73|13|0|

在 C8 容量 8 下，选择性投影仅替换行数大于 8 的 BF16 QKV。对照组和候选分别启动，未按 ABBA 交错，故只作定位。全局确定性组还调整了 Attention 和采样，不能把变化归因给 BMM。
