# K500SM_AI 单卡语音识别与解码图重放

[在线服务实测](service.md) · Qwen3-ASR-1.7B 的原生 Decode 重放、HTTP 吞吐、尾延迟和逐请求精度。

在两组共用静态 KV、预构造的注意力掩码和 BF16 权重时，只把单步 Decode 从 Python eager 改为 HIP 图重放。两边均为 PyTorch + Transformers 裸模型，未接入 Omni 服务。Omni 既有 Decode 图路径的证据见[双卡服务对照](../tp2/README.md)。两条路径的收益不能相加。

## 固定轨迹的解码器

[逐轮数据](decoder.csv) · [重放脚本](decoder.py)。取官方公开权重中的语言主干，使用 Qwen3 兼容解码器和严格的键、形状检查。固定 64 个合成前缀 token 和后续 24 个外部指定 token，固定种子 6101。每次重新填充缓存，核对缓存长度，A 表示 eager、B 表示 graph，预热后按 ABBA、BAAB 执行。表中每步耗时取每组 4 轮的中位数。图捕获只记录一次，不计入热步时。

|语言主干|batch|eager ms/步|图重放 ms/步|步时降幅|捕获 ms|
|---|---:|---:|---:|---:|---:|
|Qwen3-ASR-1.7B|1|58.09|31.74|45.35%|63.0|
|MiniCPM-o 4.5|1|83.48|80.21|3.92%|107.7|
|Qwen3-ASR-1.7B|4|55.88|33.87|39.39%|74.9|
|MiniCPM-o 4.5|4|85.40|82.37|3.54%|195.0|

每臂 4 轮，32 条计量行的全词表 logits 对参考的最大绝对差均为 0。每个形状反复使用同一组输入。Qwen3-ASR-1.7B 的多模态 RoPE 扩展字段在兼容类上有未识别告警；这里仅覆盖一维文本位置，未经过音频、视觉、TTS 或生产服务。MiniCPM-o 只节省约 3 ms/步，未达到 5% 的推广门槛。优先跟进 ASR 的逐步发射成本。

**淘汰的候选**　 在相同主干短序列的早期筛选中，手写 Triton RMSNorm 全融合使 Qwen3-ASR-1.7B 和 MiniCPM-o 的首选 token 分别改变 1/16 和 4/16。保留原生 FP32 归约与 rsqrt 后，两个主干的 logits 差值恢复为零，但 Qwen 步时约增加 6%，MiniCPM-o 仅降约 3%。两版均停止。主表只对照原生 RMSNorm。

## 真实音频

[逐条数据](asr.csv) · [贪心解码](asr.py)。使用 [Qwen3-ASR-0.6B-hf 原始权重及固定 FLEURS 子集](../asr_ddp/README.md#复现)，没有使用短程训练产生的参数。选中英文各两条留出音频，批量 1，按 en6、en7、zh6、zh7 固定顺序 ABBA。A 为直接执行，B 为重放。先与原生 `generate()` 的贪心结果比较，任一 token 不同即停；随后两臂共享静态 KV，每次重新填充，包含停止符并检查 KV 长度。四条输入只捕获同一张单步 Decode 图，位置、掩码和 token 每步写入固定缓冲区。

|热请求指标|直接执行|图重放|
|---|---:|---:|
|首 token 中位 ms|92.56|92.76|
|模型请求中位 ms|1627.34|798.94|
|8 次请求累计模型耗时 s|14.25|6.87|
|输出 token / 累计模型秒|16.42|34.04|
|首 token 后每步中位 ms|59.28|27.12|

模型请求中位耗时下降 **50.91%**。两臂各 8 次，均包含 234 个生成 token。首 token 延迟基本持平。全部 16 次与基线逐 token 一致。按[本仓归一化](../../tools/fleurs_score.py)，每条样本只记一次，两个英文样本合计 2/32 词编辑，两个中文样本合计 2/77 字符编辑。重复运行只用于比较，不能扩大质量评估分母。

**计时范围**　音频已在内存完成特征处理和搬运。从重置缓存开始，包含音频编码、预填充、逐步取 token 及 CPU 判断 EOS，截止 EOS 返回。首 token 计至首次取值。环境加载、特征预处理、图捕获、文本反解和评分均在计时外。单用户热推理的小样本诊断，不覆盖实时流、排队、网络、服务吞吐或长音频。

## 复现

同节点单张空闲 K500SM_AI，DTK 26.04、Torch 2.9 DAS、Transformers 5.19.0、BF16、eager attention。使用镜像中的 safetensors 与 soundfile，权重只从本地读取。先按[训练环境和语料步骤](../asr_ddp/README.md#复现)准备 `REPO`、`PUBLIC_AUDIO_DIR`、`MODEL_DIR`，并设置单张空闲获配的卡。

```sh
cd "${PUBLIC_AUDIO_DIR:?}" && \
  HIP_VISIBLE_DEVICES="${SINGLE_GPU:?}" CUDA_VISIBLE_DEVICES="$SINGLE_GPU" \
  python "$REPO/experiments/decode_graph/asr.py" "$MODEL_DIR"
```

复现文本回放另需[Qwen3-ASR-1.7B 的本地目录](../qkv/paired.md)与 [MiniCPM-o 4.5](../tp2/README.md) 分片 checkpoint，将对应根目录分别设为 `ASR17`、`MINI`。确认预检通过，每个模型、批量使用单独进程。输出只有计量数据和公开样本编号，避免公开原始日志。

```sh
export HIP_VISIBLE_DEVICES="${SINGLE_GPU:?}" CUDA_VISIBLE_DEVICES="$SINGLE_GPU"
for model in "${ASR17:?}" "${MINI:?}"; do
  for batch in 1 4; do
    python "$REPO/experiments/decode_graph/decoder.py" "$model" --batch "$batch" --length 64 --steps 24 || exit 1
  done
done
```
