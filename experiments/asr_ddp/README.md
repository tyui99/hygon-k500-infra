# K500SM_AI · Qwen3-ASR 全参数双卡训练诊断

## 协议

在 [频谱代理的固定 microbatch 验证](../ddp/numerics.md) 基础上迁移至真实模型。使用官方 Transformers 原生 [Qwen/Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf)，revision `7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`，权重 SHA-256 `d3f212dd20abecd315d830bc54ae3865e56ebfc3276484e57b771288ba27fd35`。严格加载 checkpoint 后实际参数数 782,426,112，完整音频编码器、语言模型及输出头均参与监督训练。

软件为 K500SM_AI（gfx928、120 CU、每卡 65520 MiB）、DTK 26.04、DAS PyTorch 2.9.0+das.opt1.dtk2604、Transformers 5.19.0。载入 FP32 参数，BF16 autocast，eager attention，原生 foreach AdamW，学习率 1e-5，固定全局 batch8。运行前验证获配卡空闲。单卡使用双卡集合中的一张，两个拓扑串行运行；同节点无本轮其他 GPU 负载。

使用 [公开 FLEURS 固定样本](../../results/encoder/README.md) 的每语种 8 条，0–5 用于训练，6–7 保留验证。仅为系统诊断，不能用该小规模子集宣称泛化或 WER 改善。采用[官方 Qwen3-ASR 训练格式](https://huggingface.co/docs/transformers/main/model_doc/qwen3_asr#training)，助手端目标为语言标签、ASR 文本和结束符；核对完整序列的 prompt token 前缀，屏蔽 prompt、音频、padding，仅对转录目标应用 next-token loss。

在 CPU 将 16 条样本统一预处理为 input_ids/labels (16,300)，Mel (16,128,1900)，后续只按确定性样本索引切分。两 rank 对全部输入张量的摘要进行一致性检查。对于不同长度的目标序列，局部 microbatch 的平均损失乘以其有效目标 token 数、再乘 world size、除以全局有效目标 token 数。DDP 的梯度均值配合该缩放，与全局 token 加权训练目标等价。跨拓扑固定相同 microbatch 分组及其随机种子。双卡在多个局部 microbatch 时仅在最后一次反向执行通信。

两种子 6101、6301，各 6 次完整 optimizer 更新，前两步预热（首步抓取参数梯度），取后四步计量。单卡 full8 / fixed4 各两轮交错（种子间镜像顺序），双卡 fixed4 两轮；种子间反转拓扑顺序。逐轮恢复相同 checkpoint 和优化器初态。训练后核对各 DDP rank 参数逐元素相等。最终验证使用相同的 4 条保留样本、原生完整 logits 损失；公开仅聚合数值，并行比较使用本机 CPU 参数与梯度快照，不上传音频、转写或权重。

## 跨拓扑实测

12 轮真实训练，以下取各轮中位数。每步墙钟包含输入提交、前向、反向与参数更新，首步采集梯度不计入。样本/s、有效目标 token/s 使用计量请求数或 token 数除以累计步时；显存为各轮 PyTorch peak allocated 的最大 rank 值再取中位数。

|拓扑|局部 microbatch|步时 ms|样本/s|目标 token/s|每卡峰值 allocated MiB|reserved MiB|
|---|---:|---:|---:|---:|---:|---:|
|单卡|8|1167.36|6.86|210.60|24011.68|24898|
|单卡|4|1396.65|5.72|176.19|20407.33|20867|
|双卡|4|970.89|8.24|253.36|20331.42|21547|

相同局部形状的双卡/单卡强扩展为 1.44×，相比单卡 full8 为 1.20×。固定形状的单卡步时上升 19.6%，单卡 peak allocated 降低约 15.0%。双卡 GPU 数乘时长仍为单卡 fixed4 的约 1.39 倍，单位 GPU 秒吞吐未改善。

双卡 fixed4 前向、反向、优化器中位约 231.64、561.37、180.15 ms。DDP 内部 rank 0 backward compute / communication / overlap 计数的跨轮中位约 474.85 / 476.48 / 366.01 ms，包含计算/通信时序与等待，不能直接加到 GPU event 步时。优先比较减少词表 logits 计算、bucket 调整和局部梯度累积。

### 数值一致性

首次梯度与最终更新相对 L2 差均以单卡为参考（最终更新的分母是相对初始权重的更新范数）；训练损失取 6 步最大相对差，验证损失取最终相对差。

|seed|单卡形状 vs 双卡 fixed4|首次梯度相对 L2 差|最终更新相对 L2 差|训练损失最大相对差|最终验证损失相对差|
|---:|---|---:|---:|---:|---:|
|6101|full8|0.986408|0.514915|0.00820680|0.00091154|
|6101|fixed4|1.06908e-7|8.46353e-8|0|0|
|6301|full8|0.143316|0.304013|0.00524806|0.00855311|
|6301|fixed4|3.39066e-12|4.47492e-5|0|0.00168596|

两个种子的 fixed4 训练损失序列相同；6301 的验证损失相对差约 0.169%，最终更新存在微小差异。真实模型同配置重复本身也有少量不同的权重/梯度元素，训练损失重复一致。与前一轮代理相比，固定形状仍显著降低跨拓扑漂移，但真实模型的首步梯度和最终权重并非全部 bitwise 相等。完整 batch 与拆批的首步差异量级在该模型上明显更大，尚未定位具体层级。不要由代理的精确一致性外推其他模型。

[逐轮汇总](runs.csv) · [配对差异](pairs.csv)

## 双卡性能候选

固定全局 batch8，种子 6101，6 步，每项单独按 baseline、candidate、candidate、baseline 双卡 ABBA，均恢复同一 checkpoint。基线为局部 microbatch4、25 MiB bucket、eager attention、foreach AdamW；每个候选仅改变一个因素。保留网络和目标 token、学习率、数据顺序，先测算子级收益，再比较训练轨迹与验证损失。本组探索仅使用一个种子。

|候选|基线步时 ms|候选步时 ms|步时变化|基线/候选 peak allocated MiB|
|---|---:|---:|---:|---:|
|目标位置 packed logits|972.18|934.25|-3.90%|20679/18822|
|RCCL bucket 128 MiB|968.98|955.90|-1.35%|20658/20658|
|每 rank 两次累积，microbatch2|964.10|1201.79|+24.65%|20658/20154|
|原生 fused AdamW|967.75|913.25|-5.63%|20679/20656|
|原生 SDPA|976.42|940.53|-3.68%|20679/20698|

|候选|首步梯度相对 L2 差|最终更新相对 L2 差|训练损失最大相对差|最终验证损失相对差|
|---|---:|---:|---:|---:|
|packed logits|0.00748230|0.190012|0.01070039|0.00090791|
|bucket128|3.41951e-6|1.45517e-7|0|0|
|accum2|0.175776|0.431542|0.01623415|0.00069328|
|fused AdamW|2.69088e-8|0.261916|0.00263915|0.00122317|
|SDPA|0.230371|0.457182|0.00834946|0.00511482|

- **目标位置 logits** 在前向输出 hidden states 后，根据移位 labels 选择有效位置，再计算同一个词表 head 和 FP32 cross entropy，避免对音频/prompt/padding 的无监督位置生成词表 logits。数学目标相同，但 BF16 GEMM 形状和反向归约变化使实际更新产生差异。候选节省约 1.81 GiB 峰值 allocated，步时仅降低约 4%。
- **RCCL bucket** 128 MiB 将 DDP 内部 communication/overlap 计数中位从 479.16/362.07 ms 改为 454.47/346.63 ms，反向关键路径实际缩短约 11 ms。该模型上较大 bucket 的通信减少略超过重叠损失，数值接近基线。收益较小，尚未复测第二种子。
- **梯度累积** DDP 每 rank 两个 microbatch，仅在最后一次反向同步。减少了约 0.49 GiB 峰值 allocated，但两次前反向及小形状开销使步时明显增加。当前模型/显存约束下保持 microbatch4。
- **原生 fused AdamW** 真机支持，更新阶段从 181.37 ms 降至 123.61 ms（约 31.8%），整步下降 5.63%。首次梯度与基线几乎一致，更换 optimizer 后最终更新相对差较大，具体舍入路径需要独立核验。频谱代理的专用融合更新有独立的精度证据。保留为实验选项。
- **原生 SDPA** Transformers 运行时切换注意力实现，实际执行 scaled_dot_product_attention；厂商 Torch 提示 memory efficient attention 未编译。整步下降约 3.68%，首步梯度和最终更新差异明显。本次仅确认 SDPA 入口可训练及该负载实测收益，具体底层后端未跟踪。

以跨拓扑数值接近为约束时，目前保留局部 microbatch4、eager attention、原生 foreach AdamW 和 25 MiB bucket。128 MiB bucket 是数值接近且有小幅速度收益的候选；其余候选已经量化精度或资源代价。32 轮实测（含 12 轮双拓扑对照和 20 轮单因素探索）均公开聚合数据。

## 离线复算

从仓库根目录运行 `python3 experiments/asr_ddp/summary.py`。脚本只用 Python 标准库读取上方两个 CSV，无需模型、音频或设备。每组先取各轮步时的中位数，再计算比值。最后一列取对应种子中最大的最终更新相对 L2 差。

- **固定局部形状**用单卡两次 microbatch4 作对照，衡量相同局部形状下的双卡扩展。**整批单卡**用一次 batch8 作对照，衡量从单卡整批切换到双卡的实际收益。全局 batch 均为 8。
- **卡时比**为双卡步时 × 2 ÷ 单卡步时。大于 1 表示相同更新占用更多卡秒。它只覆盖计量步，未计入启动、排队和空闲时间。
- `delta` 是相对步时变化，负值表示更快。每个候选只与自己所在组的 fixed 基线比较。例如 fused 步时下降 5.63%，最终更新相对 L2 差却达 0.262。bucket128 只快 1.35%，但该差值低至 1.46e-7。两项都只有一个种子。

## 复现

在现有厂商 Python 3.11 / DTK 26.04 环境中，使用对应版本 torch、transformers、soundfile、safetensors。按 [公开 FLEURS 准备步骤](../../results/encoder/README.md#复现) 获取 16 条音频与 en.lst/zh.lst；在私有工作目录保存模型文件和运行输出。以下变量为实际获配设备编号、项目路径和公开资产目录。

```sh
export REPO=/path/to/hygon-k500-infra
export PUBLIC_AUDIO_DIR=/path/to/staged-fleurs
export MODEL_DIR=/path/to/qwen3-asr-0.6b-hf
python -c 'from huggingface_hub import snapshot_download; import os; snapshot_download("Qwen/Qwen3-ASR-0.6B-hf", revision="7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c", local_dir=os.environ["MODEL_DIR"])'
sha256sum "$MODEL_DIR/model.safetensors"

# SINGLE_GPU 填一张空闲获配卡的编号，TWO_GPUS 填包含该卡的两个空闲获配编号，用逗号分隔。
cd "${PUBLIC_AUDIO_DIR:?}" && \
  HIP_VISIBLE_DEVICES="${SINGLE_GPU:?}" CUDA_VISIBLE_DEVICES="$SINGLE_GPU" \
  python "$REPO/experiments/asr_ddp/train.py" --model "$MODEL_DIR" --phase smoke --batch 4 --micro 2 --steps 2

# 两卡进程内包含同一物理卡上的单卡对照；两种拓扑串行执行。
cd "${PUBLIC_AUDIO_DIR:?}" && \
  HIP_VISIBLE_DEVICES="${TWO_GPUS:?}" CUDA_VISIBLE_DEVICES="$TWO_GPUS" \
  python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=23956 \
  "$REPO/experiments/asr_ddp/train.py" --model "$MODEL_DIR" --phase parity --batch 8 --micro 4 --steps 6

# 单因素性能探索，使用相同模型与输入；按获配资源及实际需求选择候选。
cd "${PUBLIC_AUDIO_DIR:?}" && \
  HIP_VISIBLE_DEVICES="${TWO_GPUS:?}" CUDA_VISIBLE_DEVICES="$TWO_GPUS" \
  python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=23957 \
  "$REPO/experiments/asr_ddp/train.py" --model "$MODEL_DIR" --phase tune --batch 8 --micro 4 --steps 6 \
  --seeds 6101 --candidates packed bucket128 accum2
```

原生 fused AdamW 与 SDPA 各自在新进程重复同一 tune 命令，将候选参数分别改为 `--candidates fused`、`--candidates sdpa`，端口分别改为 23958、23959。

比较模型公开权重的 SHA-256 与本页记录。使用新进程、空闲卡与独立 loopback 端口；脚本逐轮输出 JSON 汇总，含 model peak memory、真实训练损失及配对差异。全部目标模型参数和原始音频仅在本机计算。
