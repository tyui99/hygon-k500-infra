# K500SM_AI · Qwen3-ASR 全参数双卡训练诊断

## 配对复核与旧数据

旧目录的两份清单与 WAV 软链接来自不同 FLEURS 子集。16 个同名音频的内容均不同，两份子集同一语言的参考文本交集为空。仅检查文件名和两边文本列会漏掉这一问题。在旧目录上复跑的第一批 AdamW 探索已排除。历史 32 轮记录的 Mel 长度为 1900，缺少可供事后追溯的逐文件摘要，无法确认它们与指定音频的对应关系。保留历史 CSV 和原始提交，撤回其作为正确配对训练基准的结论。

本次从同一目录读取清单与 WAV，逐条比对[既有公开记录](../../results/encoder/cleana.json)中 C1、16 kHz 的样本 ID、时长和归一化参考单位数，16/16 相符。训练入口拒绝跨目录指向的同名链接。推荐从校验归档和 TSV 摘要的[准备脚本](../../tools/prepare_fleurs.py)重新生成独立目录。路径检查本身无法发现同目录内被调换的文件。

本页仅使用 `paired_ddp`（12 轮）和 `matched`（8 轮）。两组隔离对照，禁止用其中一组的基线替另一组计算收益。[逐轮数据](runs.csv) · [配对差异](pairs.csv) · [历史协议及原表](https://github.com/tyui99/hygon-k500-infra/tree/6927165ac4d2f66c03dd9c9466ebbaaba33e2ce2/experiments/asr_ddp)

## 协议

在 [频谱代理的固定 microbatch 验证](../ddp/numerics.md) 基础上迁移至真实模型。使用官方 Transformers 原生 [Qwen/Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf)，revision `7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`，权重 SHA-256 `d3f212dd20abecd315d830bc54ae3865e56ebfc3276484e57b771288ba27fd35`。严格加载 checkpoint 后实际参数数 782,426,112，完整音频编码器、语言模型及输出头均参与监督训练。

软件为 K500SM_AI（gfx928、120 CU、每卡 65520 MiB）、DTK 26.04、DAS PyTorch 2.9.0+das.opt1.dtk2604、Transformers 5.19.0。载入 FP32 参数，BF16 autocast，eager attention，原生 foreach AdamW，学习率 1e-5，固定全局 batch8。运行前验证获配卡空闲。单卡使用双卡集合中的一张，两个拓扑串行运行；同节点无本轮其他 GPU 负载。

使用 [公开 FLEURS 固定样本](../../results/encoder/README.md) 的每语种 8 条，0–5 用于训练，6–7 保留验证。仅为系统诊断，不能用该小规模子集宣称泛化或 WER 改善。采用[官方 Qwen3-ASR 训练格式](https://huggingface.co/docs/transformers/main/model_doc/qwen3_asr#training)，助手端目标为语言标签、ASR 文本和结束符；核对完整序列的 prompt token 前缀，屏蔽 prompt、音频、padding，仅对转录目标应用 next-token loss。

在 CPU 将 16 条样本统一预处理为 input_ids/labels (16,275)，Mel (16,128,1600)，后续只按确定性样本索引切分。两 rank 对全部输入张量的摘要进行一致性检查。对于不同长度的目标序列，局部 microbatch 的平均损失乘以其有效目标 token 数、再乘 world size、除以全局有效目标 token 数。DDP 的梯度均值配合该缩放，与全局 token 加权训练目标等价。跨拓扑固定相同 microbatch 分组及其随机种子。双卡在多个局部 microbatch 时仅在最后一次反向执行通信。

两种子 6101、6301，各 6 次完整 optimizer 更新，前两步预热（首步抓取参数梯度），取后四步计量。单卡 full8 / fixed4 各两轮交错（种子间镜像顺序），双卡 fixed4 两轮；种子间反转拓扑顺序。逐轮恢复相同 checkpoint 和优化器初态。训练后核对各 DDP rank 参数逐元素相等。最终验证使用相同的 4 条保留样本、原生完整 logits 损失；公开仅聚合数值，并行比较使用本机 CPU 参数与梯度快照，不上传音频、转写或权重。

## 跨拓扑复测

每种拓扑汇总四轮中位数。每轮前两步预热，取后四步墙钟的中位数。样本/s 和目标 token/s 按实测总量除以计量步累计时长。峰值显存取较大 rank。

|拓扑|局部 microbatch|整步 ms|样本/s|目标 token/s|allocated MiB|reserved MiB|
|---|---:|---:|---:|---:|---:|---:|
|1 卡 full|8|1187.04|6.73|207.28|23676.26|24242.00|
|1 卡 fixed|4|1459.11|5.48|168.76|20183.62|20742.00|
|2 卡 fixed|4|991.48|8.07|247.67|20176.08|20983.00|

单卡从 full8 改为 fixed4 要做两次前反向。以相同局部形状为分母时，双卡加速 1.47×；以单卡整批为分母时降为 1.20×。对应卡时比分别为 1.36×、1.67×。固定 batch 8 时，双卡能更早完成同一步，消耗的总卡秒更多。

|种子|单卡模式 vs 双卡 fixed4|首步梯度相对 L2 差|最终更新相对 L2 差|训练损失最大相对差|验证损失相对差|
|---:|---|---:|---:|---:|---:|
|6101|full|0.18|0.47514|0.050549|0.097746|
|6101|fixed|6.5804e-08|2.5376e-08|0|0|
|6301|full|0.28889|0.53|0.20272|0.16|
|6301|fixed|5.2528e-10|0.00062923|0|0.016508|

固定局部形状缩小了跨拓扑漂移。fixed4 的两种子训练损失均对齐，但种子 6301 留出损失仍相差约 1.65%，未达到逐位一致。跨拓扑比较以单卡为参考。候选优化器的对照保持双卡拓扑不变。

## AdamW 更新对照

保留原生 `torch._foreach_addcdiv_` 做最后的参数更新，把权重衰减、一阶矩、二阶矩和分母合并到一次 Triton 遍历中。相比[先前的单卡代理](../adamw/README.md)，完整模型的偏置、归一化向量不保证是 512 的整数倍，[内核](matched.py)加了尾块掩码。为对齐本机 foreach 舍入路径，禁用隐式乘加融合，矩更新使用显式 FMA，开方经 FP64 再转回 FP32。

**只换优化器**。A 为 PyTorch foreach AdamW，B 为 `--candidates matched`。两张 K500SM_AI，25 MiB bucket，每步全局 8 条、每卡 4 条。种子 6101 为 ABBA，6301 为 BAAB。每轮重置 checkpoint 和优化器，6 步中丢弃前两步，再对每轮中位数取中位数。统计训练步包含输入、前向、反向和更新，排除编译、首次梯度快照和留出评测。

|种子|整步 A → B，ms|参数更新阶段 A → B，ms|训练损失最大相对差|留出损失相对差|最终更新相对 L2 差|
|---|---:|---:|---:|---:|---:|
|6101|997.55 → 906.28|181.01 → 88.50|0|0|2.02e-8|
|6301|998.89 → 903.93|181.72 → 88.12|0|0|9.09e-8|

整组步时 **998.89 → 905.87 ms（缩短 9.31%）**，优化器阶段 181.72 → 88.40 ms（缩短 51.35%）。单独优化的部分原先仅占整步约 18%，因此把更新耗时减半，整步只能省约 9%。参数更新相对差以基线参数离初始值的 L2 范数作分母。两个种子分别有 8、4 个参数元素不同，训练与留出损失在记录精度内均相同。留出集仅 4 条，未评估长期收敛、WER 或恢复训练。

仅用于当前配置。参数与梯度均为连续 FP32，BF16 autocast，学习率 1e-5，Triton 3.5.1。只覆盖这里的固定 AdamW 配置、每步全量更新、每次从头初始化。依赖厂商 Torch 的私有 foreach API。默认继续使用原生 foreach。

### 同梯度诊断

另跑单卡 6 步（种子 6101，全局 batch 8，microbatch 4）。在基线第一步前克隆全套参数，foreach 每次更新后，将其刚才使用的梯度按同一顺序传给独立的 matched 副本。每步对两个副本的所有参数做逐元素比较，6 步的不同元素数依次为 0、0、0、0、0、0。这项诊断只隔离单次更新路径，不包含在上表计时中。它没有比较两边的内部矩状态，结论限于这一台机器和这条短轨迹。

## 离线复算

从仓库根目录运行 `python3 experiments/asr_ddp/summary.py`。脚本只用 Python 标准库读取上方两个 CSV，无需模型、音频或设备。每组先取各轮步时的中位数，再计算比值。最后一列取对应种子中最大的最终更新相对 L2 差。

- **固定局部形状**用单卡两次 microbatch4 作对照，衡量相同局部形状下的双卡扩展。**整批单卡**用一次 batch8 作对照，衡量从单卡整批切换到双卡的实际收益。全局 batch 均为 8。
- **卡时比**为双卡步时 × 2 ÷ 单卡步时。大于 1 表示相同更新占用更多卡秒。它只覆盖计量步，未计入启动、排队和空闲时间。
- `delta` 是相对步时变化，负值表示更快。`old/` 标记输入配对未确认的历史记录，只为追溯保留。旧的 bucket、融合 AdamW、梯度累积、packed logits 和 SDPA 结果需重做配对后再考虑采用。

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

# 双卡训练中只替换优化器。请确认上一个进程组已退出并且端口可用。
cd "${PUBLIC_AUDIO_DIR:?}" && \
  HIP_VISIBLE_DEVICES="${TWO_GPUS:?}" CUDA_VISIBLE_DEVICES="$TWO_GPUS" \
  python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=24073 \
  "$REPO/experiments/asr_ddp/train.py" --model "$MODEL_DIR" --phase tune --batch 8 --micro 4 \
  --steps 6 --seeds 6101 6301 --candidates matched
```

按 `type=pair` 检查最终更新和损失差异。每种模式的第二次 `type=run` 含同配置复跑漂移。

## AdamW 迁移检查 · MiniCPM-o 4.5 音频骨干

**64 步时没有通过独立训练的一致性门槛。固定同一份梯度时，64/64 步参数和两个矩的最大绝对差均为零。** 这两项分别检查训练轨迹和优化器更新。前者失配时，用后者判断相同梯度是否导致不同更新。

[逐步交叉熵](whisper_loss.csv) · [终点差异](whisper_gate.csv) · [同梯度对照](whisper_shadow.csv)

使用 [MiniCPM-o 4.5 公开检查点](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/fb09628e98b1f55d8d5b863e0eccfcdd11bff499) 的 `apm.` 权重，严格装入 Transformers 的 WhisperEncoder（24 层，隐藏维度 1024）。搭配有效帧均值池化和二分类头，任务为英中语种识别。保留标准位置表的冻结状态，训练其余编码器参数和新头。采用标准离线 Whisper 输入和 SDPA。只诊断优化器迁移，未测多模态对话、转写或泛化。

相同环境，单卡 FP32 参数、BF16 autocast，AdamW lr 1e-5，固定种子 6101。每语种固定 8 条 FLEURS，前 6 条训练、后 2 条留出，batch 2，每步各一条，样本顺序按 6 步循环。每臂重置权重、优化器和随机种子。原定 foreach、matched、matched、foreach 各 64 步。预先约定最大逐步损失相对差、末步留出损失相对差或最终参数更新相对 L2 任一大于 0.001 即停止测速。两臂共 128 次更新，第二臂触发停止。该检查采用更新向量间 L2 距离除以原生更新 L2 范数，分母取最终参数减初始参数。时间和显存不参与这次验收。

- 前 18 步训练损失相同，第 19 步从 `0.046142578125` 到 `0.04559326171875`，64 步有 43 个不同的损失。最终参数最大绝对差 `1.6821e-4`，参数更新相对 L2 差 6.718%。两臂的留出损失为 `0.001589686` 和 `0.001093090`。分母很小，报告绝对值便于判断敏感性。
- 归因时在另一张同型空闲卡上重新跑 foreach，每步让候选优化器读取原生反传的同一份梯度，独立维护参数与两个矩，只有原生参数参与下一轮前向。每步对全部可训练参数及其状态逐元素取最大绝对差，64 步中三项最大值都为 0。原生复跑对原始 foreach 的损失也在第 19 步出现差异，共 45 步不同，留出损失绝对差 `0.000637650`。两次原生运行使用不同物理卡，无法分开跨卡差异和训练路径自身的重复性。没有证据将偏差单独归于融合更新，也没有足够依据沿用 Qwen3-ASR 的提速结论。

### 复现迁移检查

使用上文的单机环境，进入 FLEURS 音频与清单目录，保持同目录清单和音频配对校验，设置好本地公开权重目录与私有结果目录。第一条命令在触发门槛时仍会保留已完成臂的 JSON，随后以非零状态退出。仅在参考臂完整后单独运行同梯度诊断。诊断包含额外拷贝和同步，禁止拿它计时。

```bash
umask 077
python "$REPO/experiments/asr_ddp/whisper.py" "$MINICPM_CHECKPOINT" --steps 64 > "$PRIVATE/metrics.jsonl"
# 若出现 Divergence，检查 metrics.jsonl 的两臂，再单独运行
python "$REPO/experiments/asr_ddp/shadow.py" "$MINICPM_CHECKPOINT" "$PRIVATE/metrics.jsonl" > "$PRIVATE/shadow.jsonl"
```

## 迁移复查 · 固定一张卡复跑原生 AdamW

**数值复现通过的条件是开启确定性控制。默认路径仍未过线。** 固定 [Whisper 音频骨干](#adamw-迁移检查--minicpm-o-45-音频骨干)、BF16 autocast、学习率、输入、种子、参数初始化与 64 次更新。两组分别在同一张卡上从头做 foreach (A1)、foreach (A2)、MatchedAdamW (B)。两组共 384 步。每组只跟自己的第一轮作比较，采用前述 0.001 门槛。A/A 衡量原生训练自身重跑的波动，不能将 A/B 的差简单减去 A/A。

|设置|比较|首次出现损失差|64 步中损失不同|参数更新相对 L2 差|留出损失相对差|
|---|---|---:|---:|---:|---:|
|默认|A1 与 A2|22|40|4.8402%|4.1520%|
|默认|A1 与 B|19|42|4.1172%|41.8536%|
|确定性|A1 与 A2|无|0|0|0|
|确定性|A1 与 B|无|0|0|0|

[每步训练损失](same_device_loss.csv) · [参数、矩与留出损失](same_device_gate.csv) · [固定损失复跑](fixed_loss.py)

把问题移到优化器调用前。对第一批样本保留同一个前向计算图，清空梯度后反向四次，全程没有参数更新。默认设置下，368 个可训练参数张量中有两个出现差异，分别是 `encoder.conv1.weight` 和 `encoder.conv2.weight`。相对第一次反向，后面三次各有 2、1、1 个张量发生变化，最大绝对差 `7.6293945e-6`。相同方法开启确定性控制时为 0、0、0。固定梯度的[优化器影子对照](shadow.py)此前也得到 64 步完全一致。这说明反向阶段已有可观测波动，观察位置还不足以指认具体的卷积内核。

确定性组同时启用 `torch.use_deterministic_algorithms(True)` 和后端 deterministic 标志，关闭 benchmark。64 步后两次原生与候选的损失、参数、一阶矩、二阶矩及留出损失逐一相同。确定性组与默认组首臂也有 60 步训练损失不同。这个开关改变了计算路径，不能用结果证明两条路径全程等价。固定反向的诊断用另一张空闲同型卡，默认与确定性成对；独立训练的六臂在同一张物理卡上执行。当前目标仅是数值迁移，不对这组三臂的执行时间排名。

在同一模型、FLEURS 目录与已通过预检的单卡环境执行。保留检查点原件和配对输入。诊断模式会完整记录三臂，即使出现超阈漂移，也不进入性能验收。正常测速仍沿用原有的首次偏差停止逻辑。

```bash
exp="$REPO/experiments/asr_ddp"
python "$exp/whisper.py" "$MINICPM_CHECKPOINT" --steps 64 --native-repeat > "$PRIVATE/native.jsonl"
python "$exp/fixed_loss.py" "$MINICPM_CHECKPOINT" > "$PRIVATE/grad.jsonl"
python "$exp/whisper.py" "$MINICPM_CHECKPOINT" --steps 64 --native-repeat --deterministic > "$PRIVATE/deterministic.jsonl"
```

### 确定性设置的单卡开销

同一张 K500，固定上面的 Whisper 输入、初始权重和原生 foreach AdamW。A 用框架默认，D 使用上文确定性组合。两次独立进程，各臂重置种子和模型，新建优化器。前 8 步预热，整步为同步墙钟均值，含清梯度、前反向和更新，排除音频加载与留出评估。更新段取同一计时区间的设备事件中位数。

[逐臂原始汇总](determinism.csv) · [交错运行脚本](determinism.py)

- 64 步 ADDA 中，A 从 427.08 漂到 600.27 ms/步。保留四臂记录，时间变化的来源未确认。
- 改为 24 步 ADDADAAD，相邻配对使 A、D 各有两次先跑。四对的整步增幅 6.46%–6.70%，按臂均值计算为 426.34 → 454.28 ms（+6.55%）。更新段为 69.61 → 73.62 ms（+5.76%）。每臂计 16 步，同一进程中的四个配对。
- 这个差额衡量确定性配置对训练路径的成本。开关涉及多个内核，独立事件中位数不能直接从整步均值相减做因果归因。D 的四条短轮损失序列相同，A 有波动。仅在核对逐位一致时支付这项成本。

```bash
python "$exp/determinism.py" "$MINICPM_CHECKPOINT" --steps 64
python "$exp/determinism.py" "$MINICPM_CHECKPOINT" --steps 24
```

### 确定性配置下的原生与匹配更新

[四臂数据](paired24.csv)。复用上文 MiniCPM-o 音频骨干与特征池。单张经过空闲预检的 K500，种子 6101，启用确定性算法，关闭 cuDNN benchmark。A 为原生 foreach，B 为 MatchedAdamW。ABBA 各臂重新恢复同一份初始权重、种子和全新优化器。每臂 24 次更新，先 8 步预热，再计时 16 步。每步 2 条固定顺序样本。

- 每臂 24 个训练损失、留出损失、最终参数和两组矩逐项与首臂相同。逐臂不匹配张量数均为 0。
- 对两个同配置臂取平均，整步 454.42 → 421.48 ms，缩短 7.25%，约 1.078 倍吞吐。更新区间的设备计时中位数取两臂均值，73.63 → 40.64 ms。峰值显存两臂均值 7.155 → 7.165 GiB。
- 这一轮是同进程、固定种子的短窗口。没有覆盖训练收敛、其他模型或默认非确定性配置。复用 `whisper.py` 的 `run`，按默认四臂顺序在确定性上下文里跑 24 步。确定性开关的成本与优化器对照分轮计时，两组墙钟时间各自在组内比较。

```bash
PYTHONPATH="$exp${PYTHONPATH:+:$PYTHONPATH}" python - "$MINICPM_CHECKPOINT" <<'PY'
import sys
from pathlib import Path

import torch
from whisper import main

torch.use_deterministic_algorithms(True)
with torch.backends.cudnn.flags(deterministic=True, benchmark=False):
    main(Path(sys.argv[1]), 24)
PY
```

在 FLEURS 音频与清单目录内运行，沿用前文的 `exp`。复跑命令复用仓库的相对漂移检查，本次计时还对所有状态调用 `torch.equal` 并以损失或状态第一处不一致为停止条件。

## 冻结音频骨干后，重复四遍能省多少计算？

[复跑脚本](frozen_reuse.py) · [逐臂时间和一致性](frozen_reuse.csv)。在前文准备好的 FLEURS 目录运行 `python "$exp/frozen_reuse.py" "$MINICPM_CHECKPOINT"`。单张 K500，沿用同一份 MiniCPM-o Whisper 编码器，冻结参数并固定为 eval。取中英文各 6 条做二分类，另各 2 条留出。以固定顺序每批两条，共 6 批，重复 4 遍。训练只更新线性头，推理仅做语言分类。

|四遍合计，毫秒|每遍重新编码 A|首遍编码后复用 B|平均耗时之比|
|---|---:|---:|---:|
|分类头训练，24 步 AdamW|3028.92|780.64|3.880×|
|分类推理，48 条次|3023.14|760.14|3.977×|

每种任务各跑 ABBA。每臂预热后恢复相同初始参数、种子 6101 和空缓存，训练重建优化器。Mel 已在卡上。按遍同步并计墙钟，计入首次填充，排除加载、预热、留出集和事后比对。编码调用从 24 次降到 6 次，保存的 FP32 池化向量共 48 KiB。8 臂逐项核对特征、分类分数和留出结果，训练另核对逐步损失、最终参数及两个矩，非有限值与不一致均为零。

仅在单臂内按固定批次序号取回特征，依赖相同音频、预处理、批序、精度和冻结权重。换数据、加随机增强或更新编码器时需重新计算。四遍只需一次编码，理论收益接近四倍，首遍仍需约 756 ms。该结果只覆盖固定小池的重复访问，全参训练及在线转写需独立评估。

### 单卡首步梯度定位

[重放脚本](attention_drift.py)。沿用本页全参 Qwen3-ASR 和已配对的 12 训、4 留出 FLEURS 输入。进入准备好的数据目录，独占一张空闲卡。使用本页的模型目录和依赖，保持 Transformers 的 attention registry 接口版本。运行时只在当前进程观察接口，保存第一处音频和文本注意力调用的输入、输出与传回的梯度。只向标准输出写数值摘要。每次启动恢复 checkpoint，种子 6101、首批 8 条、FP32 参数、BF16 autocast，固定首步随机状态。包括音频 252 次和文本 28 次注意力调用。比较损失和全部参数的首个 backward，尚未进行 AdamW 更新。

```bash
HIP_VISIBLE_DEVICES="${SINGLE_GPU:?}" CUDA_VISIBLE_DEVICES="$SINGLE_GPU" \
  python "$REPO/experiments/asr_ddp/attention_drift.py" "$MODEL_DIR"
```

#### 哪条路径先变

相对 L2 为差向量二范数除以当前对照的二范数。下表的对照是同一首批的原生 eager 全模型梯度。使用同一权重和每步随机状态，切换分支，记录实际 attention 接口调用次数，最后再跑原生。排查两次独立启动，清理后的脚本另做完整实卡复跑。以下取复跑值，小样本只作数值筛查。

|变化范围|默认 SDPA|请求 SDPA math 后端|
|---|---:|---:|
|音频编码器|24.82%|52.00%|
|文本解码器|8.01%|8.01%|
|两侧同时|18.98%|130.63%|

原生重复为 3.82e-8。两条路径的贡献相互作用，差值不能加总。在首个音频注意力调用中，切 SDPA 前后的 Q、K、V 逐元素相等，BF16 输出最大绝对差 0.015625。单独切文本，首个文本调用的 Q/K/V 也相同。切换音频后，进入文本时 Q/K/V 已经不同，故另做局部检验。

#### 固定反传输入

从原生注意力的第一个音频片段取 Q、K、V 和同一份上游 dO，形状 [1,14,75,64]，无掩码、无 dropout。单独重算正向和向量雅可比积。脚本要求局部 eager 结果与截取输出逐元素相同。相对本地 FP32 显式实现，BF16 原生 dQ 相对差约 1.20%，默认 SDPA 为 18.11%，指定 math 后端为 0.16%。换成 math 后端降低了这一处差异，全模型与原训练路径的差异却上升。局部接近 FP32 和全模型复现原轨迹是两个检验。

令 P 为 softmax 概率，dP = dO × Vᵀ，D 为逐行的 Σ(P · dP)，dQ = (P · (dP − D)) × K × scale。固定 P、dP、K 和缩放系数，**只改变 D 的计算输入**。解析 dQ 与 FP32 自动求导相对差 1.35e-5。在同一片段上：

|D 的来源|相对解析 dQ|相对默认 BF16 SDPA 的 dQ|
|---|---:|---:|
|FP32 输出与 dO 点积|0.0024%|17.88%|
|仅把 FP32 输出舍入 BF16 后点积|15.94%|8.98%|
|取默认 SDPA 输出再用 FP32 点积|18.18%|0.48%|

表里的解析 dQ 只用于定位局部数值敏感性。将舍入后的输出用于行归约，足以复现大部分 Q 梯度偏差。这里没有替换厂商内核中的保存张量，未验证厂商内部具体指令，也没有在全模型量化该项占比。优先考察保留更高精度的行归约或按块重算，后续验收仍需全模型对照。

另一个容易误判的现象在文本侧。捕获到 822 个全部被屏蔽的查询位置，传回的 dO 最大绝对值为 0。比较 FP32 两种局部实现时，包含这些行的输出相对差约 48.8%，只保留 1,378 个有效位置后为 8.25e-7。BF16 仍需检查有效行。对掩码的布尔转换只适用于这里的 0/极小值约定，不能通用地转换位置偏置。

参考 [PyTorch SDPA](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html) 的后端和掩码约定。社区的 [FlashMLA](https://github.com/deepseek-ai/FlashMLA) 和海光 [aiter-das](https://github.com/HYGON-AI/aiter-das) 提供注意力实现参考。本实验只报告当前 Torch 接口在该卡的观测值。

### 音频反向行归约与逐段重算

[复放入口](audio_rows.py) · [八臂原始计时和数值门槛](audio_rows.csv)。接上面的首步漂移诊断，仍用单卡原生 eager 对照、同一份模型和 FLEURS 切分。只拦截无掩码、无 dropout、等头数的 BF16 音频自注意力，保持文本路径、完整输出投影、损失、样本顺序和 AdamW 相同。进入准备好的数据目录，先按以下顺序运行。每次只暴露已分配的空闲卡。

```bash
export HIP_VISIBLE_DEVICES="${SINGLE_GPU:?}" CUDA_VISIBLE_DEVICES="$SINGLE_GPU"
python "$REPO/experiments/asr_ddp/audio_rows.py" "$MODEL_DIR"
# 核对 checkpoint 首批全模型梯度和 eager 自复跑后，再进入多步数值门和计时。
python "$REPO/experiments/asr_ddp/audio_rows.py" "$MODEL_DIR" --phase paired
```

**首步筛查。** 固定第一个 batch 的八条和随机状态，比较所有可训练参数的梯度拼接向量，门槛为相对 L2 ≤ 0.001。前向按原顺序做 BF16 QK、FP32 softmax、概率转 BF16、乘 V。六次 loss 在该批次相同。两次独立进程均得到以下判定：

|反向候选|首步相对差，公开脚本实机复核|决策|
|---|---:|---|
|delta32：BF16 dP，FP32 重算 P 与逐行 Σ(P·dP)|0.002440|停止|
|tiled：每 32 个查询一片，FP32 dP 与行归约，累加 dK/dV|0.003179|停止|
|native_tiled：同样切片，回到框架 softmax 反向|0.003013|停止|
|checkpoint：不跨音频片段，在每个片段反向时按原顺序重建完整计算|4.86e-8|进入多步对照|
|eager 原样重复|2.05e-8|噪声对照|

delta32 仍用 BF16 矩阵乘计算 dP，先将乘积转为 FP32 再求和。tiled 还改变了分块形状与梯度累加顺序。这两条都在返回 Q/K/V 梯度前转回 BF16。native_tiled 是对照，使用这版 Torch 的私有 softmax 反向入口。这三条候选和原生首步的 BF16 损失相同，但均未通过梯度门。相对 eager 漂移更小和相对高精度解析式误差更小是不同的问题。

编排说明：初轮脚本分别执行筛查与多步门控，公开入口合并了相同计算和计时协议。公开入口的默认首批模式在同一张卡复跑通过。下表是复跑值。第一次筛查中 checkpoint 的全量梯度相对差为 3.25e-8，原生重复为 1.03e-6；其余三个候选两次都在同一数量级。

**计时的准入。** 单卡全参更新，batch 与本地 microbatch 都为 8，BF16 autocast。种子 6101、6301，每个种子从同一初态按原生、重算、原生各 6 步。每一臂都重建优化器。与各自首臂比较训练损失序列最大相对差、留出损失相对差、首步全参数梯度相对 L2、终点参数更新相对 L2，四项都要有限且 ≤0.001。两个种子通过才进入下一阶段。重算对原生两轮的梯度差最大 1.062e-6，参数更新差最大 1.832e-7，损失差为 0。

**性能筛查。** 两个种子各做一次原生、重算、重算、原生四臂交错，每臂 12 步、前 2 步预热，余下 10 步按原脚本同步墙钟计时，首步梯度采集排除在计时之外。CSV 的 arm 0 是同种子对照，差异列留空。速度阶段 6 次配对复查全部通过，候选最大更新差 2.41e-7。聚合取四臂的样本吞吐算术均值，分段时间是各臂中位数再取均值。每种方法 40 个计时步，未检验长期收敛。

|策略|样本/秒|步时 ms|反向 ms|峰值 allocated MiB|
|---|---:|---:|---:|---:|
|原生|6.692|1186.11|610.67|23690.97|
|片段内重算|6.038|1318.25|746.72|23528.60|

重算吞吐约为原生的 90.2%，平均峰值只减少约 162 MiB。反向多花的时间与整步差额接近。保留作精度控制，默认训练继续使用原生路径。

实现对照：[DeepSeek FlashMLA 的反向行点积](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223/csrc/cuda_kernels/sm100/prefill/dense/kernel/sm100_fmha_bwd_kernel_tma_warpspecialized.hpp#L297) 和 [海光 aiter-das 的 MHA 反向接口](https://github.com/HYGON-AI/aiter-das/blob/56e7609f1/aiter/ops/mha.py#L77) 提供了高精度归约和前向保存量的检查入口。这里实测的是原生 Torch 复算和逐片手写反向。没有把其他硬件的内核数据移入本表。

### 从反向矩阵乘到词表损失

**单卡结论。** 当前 Qwen3-ASR 小样本全参实验，保留完整词表投影，先取有监督的位置再转 FP32 算交叉熵，平均少占 3.10 GiB 峰值 allocated。两个种子吞吐分别增加约 2.9% 和 0.1%。需要给显存留余量时可以复核这条路径。默认训练策略保留原值。

**反向分解。** 复用上节配对数据、同一张卡、batch 8、FP32 参数与 BF16 autocast。种子 6101，逐步取样。初次逐节点装事件时出现嵌套配对失败，整批排除。改为在 loss.backward 范围用 TorchDispatchMode 分轮截取算子族，计时事件紧贴调用前后，在整次反向末同步。按首参数元素数 ≥250000 筛选。对索引 3、6的矩阵族，算子事件累计如下（步号从 0 开始）：

|反向调用|第 3 步 ms|第 6 步 ms|
|---|---:|---:|
|二维矩阵乘 mm|192.69|190.93|
|其中词表两次矩阵乘|29.78|29.88|
|卷积反向|33.70|33.82|
|批矩阵乘 bmm|18.59|18.54|
|softmax 反向|12.22|12.08|

两轮 mm 包括音频、文本和词表。只按操作数布局可以辨认的词表两次分别以 2200×151936 和 151936×2200 为左矩阵。另两轮大张量类型拷贝为 77.2 和 75.6 ms。索引 1、8无插桩反向为 604 和 620 ms，装矩阵事件后约 907 和 882 ms。插桩引入主机开销，各族来自不同训练步，不加总成算力占比。计时对照全程移除探针。

[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) 提供不同布局的 GEMM 接口。[海光 aiter-das](https://github.com/HYGON-AI/aiter-das/blob/main/aiter/ops/batched_gemm_op_bf16.py) 的 BF16 BMM 按 B/M/N/K 选配置。本轮先按形状及调用次数排序，在本机用原生 BF16 矩阵乘改变有效行数。表中时间来自本机框架路径。

**如何区分投影和损失。** 在现有[单卡训练器](train.py) 的相同 batch 内，保留所有位置的音频编码和语言模型上下文。用下面的前向函数临时替换模型 forward，训练与留出评估同时生效。每臂退出即恢复。适用范围为本实验的未加权、右移一位、均值归约、非空监督标签，没有额外训练目标。

```python
def forward(labels, **inputs):
    hidden = net.model(**inputs).last_hidden_state
    target = labels[:, 1:]
    valid = target.ne(-100)
    # packed 的对照改为 net.lm_head(hidden[:, :-1][valid])
    logits = net.lm_head(hidden)[:, :-1][valid]
    return SimpleNamespace(loss=F.cross_entropy(logits.float(), target[valid]))
```

反向大矩阵乘简写为 dH = dZ W 和 dW = dZᵀ H。若在投影前筛行，矩阵乘形状也变了。只在投影后筛行，线性层反传仍接收完整形状的梯度，忽略位置由索引反向填零。这样省掉这些位置的 FP32 转换与交叉熵中间量，仍需完整的 BF16 投影与两次矩阵乘。索引收集和写回也计入成本。

**准入和计时。** 用上节的固定首批、种子、两次原生自复跑和全模型相对 L2 判据。四臂首批 loss 同为 0.6297705。投影前裁行的梯度相对差 9.740e−3，未进入多步和测速。保留完整投影为 2.615e−7，原生重复为 2.595e−7。首轮编排脚本在进入多步前出现同名变量遮蔽，修正后在新进程从头筛查。表中只采用后一次完整执行。

[门槛与计时逐臂汇总](loss_rows.csv)。复用 [六步数值对照](audio_rows.py) 的四项上限 1e−3。两种子各跑原生、候选、原生。候选最大全模型梯度相对 L2 为 2.60e−7，参数更新最大相对 L2 为 2.22e−7，训练序列和留出损失最大相对差分别为 1.94e−7、9.67e−8。四次比较通过后才开启计时。两个种子实测顺序**都是 ABBA**，反转回文顺序并没有对调首臂。每臂 12 步，去掉前 2 步，每方案计 40 步。各臂都恢复初始权重和优化器。计时阶段六次相对同种子首臂复核均过门。首臂差异列留空。

|四臂算术均值|样本/秒|步时 ms|前向 ms|反向 ms|优化器 ms|峰值 allocated MiB|
|---|---:|---:|---:|---:|---:|---:|
|原生|6.7848|1177.61|388.98|601.71|181.30|23691.50|
|只裁损失行|6.8861|1147.31|371.91|590.35|180.52|20521.38|

样本/秒用每臂 10 步的总墙钟，步时与分段列是每臂中位数后取均值。长步会拉低吞吐，不能用中位步时直接反推样本/秒。单卡显存取每臂重置后训练期的最大 PyTorch allocated。第二个种子有一臂候选吞吐较低，保留原记录；收尾时其他设备有占用，无法用现有记录断定原因。若目标只看速度，需要另做独立交错复测。短窗未验证收敛和跨模型收益。
