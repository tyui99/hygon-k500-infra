# K500SM_AI · DDP 跨拓扑数值差异

## 研究问题与实验协议

[固定全局 batch 实测](README.md) 在 batch 128 观察到双卡强扩展加速，但同种子单卡/双卡训练轨迹的最大相对差达 13.56%。本轮在同一节点的 K500SM_AI、DTK 26.04、DAS PyTorch 2.9、相同公开 FLEURS 频谱预测代理上，固定全局窗口序列、初始 FP32 参数、BF16 autocast、种子 6101/6301 与 128 次更新。依次检验：

1. 固定模型与第一步输入，比对整批 128 与等序拆批 64+64 的 Linear 输入/输出及反向 adjoint。
2. 在同一设备计算两半的梯度平均，再与跨卡 RCCL 和 DDP 的真实归约对照。
3. 对齐相同 microbatch 形状，复跑训练轨迹；另外测试 BF16 输入的 FP32 输出权重梯度算子。

每次对照保留相同全局 batch、样本、optimizer 设置与验证频率。性能指标使用完整训练周期和后 120 步墙钟中位数。阶段核对记录逐张量的最大绝对差、相对 L2 差（差的 L2 范数 / 基准的 L2 范数）、逐元素不同数及分母。GPU 内使用原始张量做检查，公开仅汇总标量。

## 首个训练步定位

两种子单卡与双卡首轮损失分别从第 2 步、第 1 步开始出现可见差异，最大训练相对差分别出现在第 118 步、第 103 步。先固定首步初始参数和完整窗口，广播检查两 rank 输入与参数逐元素相等。

诊断在 rank 0 的同一设备比较整批和两条拆批轨迹，另在 rank 1 计算第二半梯度。每个 Linear 捕捉真实输入、输出和输出梯度。比较局部损失梯度时按全局分母对局部 adjoint 乘 0.5。以两个种子的所有相关张量最大相对 L2 差汇总：

|对照|最大相对 L2 差|不同元素 / 元素总数|
|---|---:|---:|
|前向，含 Linear 输入/输出、最终输出|5.97348e-4|1,248,090 / 385,875,968|
|反向 Linear 输出 adjoint|7.65121e-4|2,465,489 / 234,881,024|
|整批 vs 拆批的原生权重梯度|2.05621e-3|25,732,514 / 37,748,736|
|整批 vs 拆批的 FP32 权重梯度参考|1.52923e-4|37,724,505 / 37,748,736|
|同形状第二半梯度，卡间比较|0|0 / 37,748,736|
|同卡拆批平均 vs 跨卡显式 FP32 RCCL|0|0 / 37,748,736|
|跨卡显式 FP32 RCCL vs 真正 DDP 梯度|0|0 / 37,748,736|

种子 6101 的第一个 Linear 输入完全相等，而其 BF16 输出有 4,206 / 50,331,648 个元素不同（相对 L2 差 2.649e-5）。继续经过门控和残差后，第二块 Linear 输出差异增大。固定同形状后，两张卡上的梯度相等，归约路径也相等。由此在当前固定形状、模型和设备上定位到跨 batch 形状的 BF16 GEMM 数值差异，并结合 BF16 输出的权重梯度舍入解释训练中的差异累积。此实验未追踪底层 BLAS 内核的具体指令或算法编号。

在同一 BF16 前向/反向操作数上，显式 FP32 matmul 作为参考。原生权重梯度与 FP32 参考的相对 L2 差约 0.00166；将参考舍入成 BF16 再转回 FP32 后，差约 6.46e-5–8.62e-5。舍入是量级更大的梯度差异来源，FP32 参考仍存在残余形状差异。详见 [84 项逐张量诊断数据](numerics.csv)。

## 对齐局部 microbatch 形状

单卡将全局 batch 128 拆成两个 microbatch 64，每次将相同 mean loss 除以 2 后累积 FP32 参数梯度，最后更新一次。双卡每 rank 本地 batch 64，保持原 25 MiB bucket 和融合 AdamW。单卡按 full、fixed64、fixed64、full 交错运行；双卡 fixed64 重复两次。训练脚本允许更小的可整除 microbatch，DDP 通过 `no_sync` 在最后一次局部反向执行梯度归约，本次实测仅为 batch64。

|配置|轮数|完整周期中位 ms|稳态步时中位 ms|
|---|---:|---:|---:|
|单卡 full128|4|3906.207|25.8292|
|单卡 fixed64|4|4390.649|29.6094|
|双卡 fixed64|4|3291.621|21.1441|

两种子、12 次计量的同拓扑复跑损失和更新相等。以单卡 fixed64 与双卡 fixed64 比较，两个种子的 128 步训练损失、8 次验证损失及最终参数更新差全部为零。单卡 full128 与双卡 fixed64 的差异重现以前的 13.56% 和 9.67%。对齐形状后的双卡强扩展加速比为 1.40×（29.61/21.14）；GPU 数乘时长为单卡的约 1.43×。原来双卡运行的本地形状未变，实测 21.13 至 21.14 ms/步。固定形状的单卡耗时上升约 14.6%，因此该方法适用于明确要求这个训练代理的拓扑数值一致性时。跨模型、任意设备数和其他 microbatch 尚未验证。

数据见 [逐轮训练](trajectories.csv) 和 [跨拓扑配对](trajectory_pairs.csv)。

## BF16 输入、FP32 输出权重梯度

[PyTorch 的 mm 文档](https://docs.pytorch.org/docs/main/generated/torch.mm.html) 提供 BF16/FP16 输入与 FP32 输出的 `out_dtype` API。厂商 PyTorch 2.9 在 K500SM_AI 上实际支持该 API。选取两个种子、首块 up/down 两个权重梯度形状、batch128 与 batch64 的真实激活和 adjoint。原生 BF16 输出再转 FP32、`torch.mm(..., out_dtype=torch.float32)` 及将两操作数转 FP32 后直接 matmul 三者使用同一输入。每种模式预热 3 次，正反序各两轮，每轮 10 次，取 GPU event 和墙钟每调用耗时中位数。此微基准在第三张卡运行，另两张卡有独立训练进程，共享主机负载可能影响计时。

|batch|Linear|原生 BF16 输出 ms|BF16 输入/FP32 输出 ms|FP32 输入/输出 ms|mixed 对 FP32 最大相对 L2 差|
|---:|---|---:|---:|---:|---:|
|128|up|1.9517|2.0274|7.8731|1.454e-6|
|128|down|1.0864|1.9142|4.1788|1.397e-6|
|64|up|1.1577|1.0526|3.9436|1.018e-6|
|64|down|0.5736|0.9751|2.1221|9.837e-7|

表内 GPU event 取两种子中位数，误差取两种子最大值。8 个形状/种子中 mixed 相对 FP32 参考的 L2 差均小于 1.5e-6，原生 BF16 输出约 1.66e-3。FP32 输出避免了权重梯度的低精度输出舍入，up 形状的速度接近原生，down 的开销较高。选择性启用或进一步调优应依据完整训练的精度与周期结果。详见 [24 项算子数据](wgrad.csv)。

### 完整训练对照

将当前无 bias 的 Linear 前向和输入梯度保留 BF16 路径，仅让权重梯度使用 `torch.mm(..., out_dtype=torch.float32)`。首次更新前，在单卡及两张 DDP 设备各做固定形状核验，候选模型的前向输出和损失全部逐元素相等，四层权重梯度与单独混合 GEMM 参考的最大相对 L2 差为零。随后在单卡和 DDP 各自按 full、fp32-wgrad、fp32-wgrad、full 运行两个种子，保持融合 AdamW、全局 batch128 和 25 MiB bucket。

|拓扑|更新|轮数|完整周期 ms|稳态步时 ms|
|---|---|---:|---:|---:|
|单卡|原生 BF16 权重梯度|4|3885.092|25.8165|
|单卡|FP32 输出权重梯度|4|4108.759|27.6052|
|双卡|原生 BF16 权重梯度|4|3286.366|21.1303|
|双卡|FP32 输出权重梯度|4|3220.491|20.5973|

单卡步时增加 6.9%，双卡减少 2.5%，为本节点该固定训练代理上的边际收益。双卡 rank 0 的 backward compute/communication/overlap 中位数分别为 10.053/8.487/4.474 ms 与 9.624/7.631/3.716 ms，两条路径的通信字节数与 bucket 设置相同，不能将步时变化直接归因于通信内核加速。16 次计量的同配置训练和参数更新重复一致。

|seed|权重梯度模式|跨拓扑训练损失最大相对差|最终验证损失相对差|最终更新相对 L2 差|
|---:|---|---:|---:|---:|
|6101|原生|13.5635%|0.9188%|4.3279%|
|6101|FP32 输出|6.4706%|2.5582%|1.6040%|
|6301|原生|9.6676%|0.5401%|3.4315%|
|6301|FP32 输出|6.0506%|4.3424%|2.8557%|

FP32 输出权重梯度减少了两种子的最大训练差与参数更新差，但最终验证相对差增大。此前第一层 BF16 前向已经随 GEMM 形状变化，单独增加权重梯度输出精度不足以建立跨拓扑数值等价。对当前训练代理，固定 microbatch64 是已经验证的跨拓扑一致性配置，FP32 权重梯度保留为独立实验候选。实际任务的精度、性能和其他形状需要继续验证。

## 复现命令

复用 [AdamW 音频准备与 DTK 环境](../adamw/README.md)，设置 `REPO` 为仓库绝对路径、`PUBLIC_AUDIO_DIR` 为准备好的公开 FLEURS 目录。在独立进程中确认物理卡已分配且空闲。设置 `SINGLE_GPU`、`TWO_GPUS` 为实际获配的单卡及两卡 ID（两卡包含单卡）。以下端口为本机回环 rendezvous 示例，保证互不占用。

```sh
cd "$PUBLIC_AUDIO_DIR"
export PYTHONPATH="$REPO/experiments/adamw:$PYTHONPATH"

# 首步诊断
HIP_VISIBLE_DEVICES="$TWO_GPUS" CUDA_VISIBLE_DEVICES="$TWO_GPUS" python -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=23943 \
  "$REPO/experiments/ddp/numerics.py"

# 固定 microbatch 的训练对照
HIP_VISIBLE_DEVICES="$SINGLE_GPU" CUDA_VISIBLE_DEVICES="$SINGLE_GPU" python \
  "$REPO/experiments/ddp/microbatch.py" --output single-fixed
HIP_VISIBLE_DEVICES="$TWO_GPUS" CUDA_VISIBLE_DEVICES="$TWO_GPUS" python -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=23944 \
  "$REPO/experiments/ddp/microbatch.py" --output ddp-fixed
HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python "$REPO/experiments/ddp/compare.py" \
  single-fixed/fixed64 ddp-fixed/fixed64

# 单卡算子测试
HIP_VISIBLE_DEVICES="$SINGLE_GPU" CUDA_VISIBLE_DEVICES="$SINGLE_GPU" python \
  "$REPO/experiments/ddp/wgrad.py"

# 完整 FP32 权重梯度对照
HIP_VISIBLE_DEVICES="$SINGLE_GPU" CUDA_VISIBLE_DEVICES="$SINGLE_GPU" python \
  "$REPO/experiments/ddp/microbatch.py" --wgrad --output single-wgrad
HIP_VISIBLE_DEVICES="$TWO_GPUS" CUDA_VISIBLE_DEVICES="$TWO_GPUS" python -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=23945 \
  "$REPO/experiments/ddp/microbatch.py" --wgrad --output ddp-wgrad
HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python "$REPO/experiments/ddp/compare.py" \
  single-wgrad/fp32-wgrad ddp-wgrad/fp32-wgrad
```

每个输出目录保存本次同种子损失与更新张量，供本机 compare.py 使用。公开仅提交脱敏聚合 CSV，不上传这些输出目录。所有候选实验使用现有厂商环境，运行结束释放设备。
