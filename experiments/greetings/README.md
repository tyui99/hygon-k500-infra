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
