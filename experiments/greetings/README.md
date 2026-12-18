# MiniCPM-o 4.5 · 短问候与背景噪声

[Omni #2896](https://github.com/sgl-project/sglang-omni/issues/2896) 的下游诊断。使用 [#3201](https://github.com/sgl-project/sglang-omni/pull/3201) 的公开片段，未用原报告者的录音。模型回应按官方 4 秒窗口计数，不判断答非所问。非真实麦克风验证。

## 条件

K500SM_AI 单卡，DTK 26.04、厂商 PyTorch 2.9、SGLang 1.0.0，Omni 35c366d 海光适配副本，session 模式、max_sessions 2，每次只跑一个会话。兼容改动包括使用原生新版树匹配、关闭语音分块图捕获、语音 DiT 按序列拆分 SDPA。详情见[插件接口反馈](https://github.com/HYGON-AI/sglang-plugin-das/issues/293)。未与官方模型参考循环做同卡对照。早期服务崩溃的 21 次尝试未通过协议检查，未计入下列分母。

每个会话 32 秒，80 ms 发包。问候在第 2、10、16 秒，随后第 23 秒是正常音量完整问题。轻声增益 0.1，噪声为固定种子 −50 dBFS 白噪声。单独的轻声完整问题在第 10 秒。每种条件 3 个独立会话。

## 原始基线

21 个会话均通过协议检查，672 个单元中 17 个 missed。所有完整问题都有回应。

|条件|问候回应|三次均漏答的会话|
|---|---:|---:|
|轻声 Hi|4/9|0/3|
|轻声 Hello|3/9|0/3|
|正常 Hi|5/9|0/3|
|正常 Hello|8/9|0/3|
|加噪轻声 Hi|0/9|3/3|
|加噪正常 Hi|2/9|2/3|

## 独立重启后的前端对照

使用 95 Hz 高通、20 ms 短时频谱掩码和最高 6 倍的门控增益，离线生成同长度 PCM。该探针未使用 Voxt 源码或 GTCRN。每种输入固定顺序成对送入，未随机化。30 个会话均通过协议检查，960 个单元中 12 个 missed。两组纯噪声各 3 个会话均无 response 事件。

|条件|原始回应|处理后回应|
|---|---:|---:|
|轻声 Hi|5/9|4/9|
|正常 Hi|8/9|6/9|
|加噪轻声 Hi|0/9|0/9|
|轻声完整问题|3/3|3/3|

没有观察到稳定改善。样本很小且为同一音频重复播放，不能估计线上误答率或断言前端使质量退化。保留默认音频链路。

## 复现前端对照

在能运行 Omni 原生全双工服务和 CLI 的环境中，从本目录运行。需 NumPy、SciPy、soundfile。提前设置 WS_URL 和 SERVER_SHA。下列脚本使用官方素材生成新的 pilot 目录。勿上传会话录音、事件、请求内容或环境信息。

```sh
python -m benchmarks.eval.benchmark_minicpmo_baselines inputs --output fullinputs
python prepare.py
python -m benchmarks.eval.benchmark_minicpmo_baselines record --inputs pilot \
    --url "$WS_URL" --output runs --server-revision "$SERVER_SHA" \
    --model openbmb/MiniCPM-o-4_5 --rounds 3
python -m benchmarks.eval.benchmark_minicpmo_baselines report --inputs pilot --runs runs
```

纯噪声不含问候事件，报告中的 0/0 不能表示没有误答，需要另查会话事件。整理版直接从 fullinputs 筛选四种语音输入，实测时先选出七种再筛选四种。

## 固定 Thinker 抽样后，问候落在分块的什么位置有影响吗？

同一台 K500SM_AI、同一适配版本、一个服务，四次新会话 ABBA。A 为公开 cold_soft_hi 原音，B 在开头补 4000 个 16 kHz 零样本，末尾等长静音截掉，事件时间后移 250 ms。每场 400 个 80 ms 包依次确认，发送 PCM 与输入相同，32 s 全部消费。四次 session.update 相同。只计回应事件，不评判答复语义。

| 输入 | 三次问候的回应起点（媒体秒） | 完整问题回应 |
|---|---|---|
| A 两次 | 3、10、16 | 26 s |
| B 两次 | 3、未回应、未回应 | 26 s |

诊断仅用于隔离进程。在 session_adapters.py 创建 Thinker 状态时将 noise_seed 设为 1729，复用 duplex_sampler.py 的 unit_step_noise，以单元、生成步和采样阶段派生噪声。每单元第零步记录强制监听、轮次结束标志、计数器、Listen 原始分数及其与最大值之差。在通过第一阶段的指定单元，另用 20000 至 20015 分别初始化独立设备生成器，生成 Exp(1) 噪声，对同一份处理后分数调用 sample_candidates。额外结果不写回会话。探针含同步，不能用于计时。

| 单元 | 输入 | Listen 原始值 | 重复惩罚后 | 实际选择监听 | 另抽 16 次选监听 |
|---|---|---:|---:|---|---:|
| 10 | A | 14.375 | 13.6905 | 否 | 10 |
| 10 | B | 14.0625 | 13.3929 | 是 | 16 |
| 16 | A | 15.75 | 15.0000 | 否 | 4 |
| 16 | B | 11.6875 | 11.1310 | 是 | 16 |

每组内两次的 32 行状态摘要与 7 行采样摘要一致。组间最早观测差异在单元 2，此时仍强制监听。单元 10 两组 Listen 原始分数都排在最高位，但第二阶段决定不同。单个 logit 不能表示概率，需结合竞争项和过滤后的分布。

四场只有单元 0–2 被强制监听。固定了初始条件与 Thinker 抽样，未冻结后续生成前缀、Talker 或完整 KV。平移整段音频也会改变首轮历史。仅一个样本、一个主种子，无法区分当前声学输入与前序上下文的影响。未复现首次问候丢失，未运行官方参考模型对照，不建议调整默认监听阈值。
