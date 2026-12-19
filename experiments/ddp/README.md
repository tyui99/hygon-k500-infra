# K500SM_AI · 固定全局 batch 的双卡 DDP

复用 [AdamW 频谱预测代理](../adamw/README.md) 的 Block、公开 FLEURS 频谱处理以及融合更新。DTK 26.04、DAS PyTorch 2.9.0、Triton；两张 64 GiB K500SM_AI PCIe 互联。FP32 参数与 BF16 autocast，AdamW learning rate 1e-4，其余为原生默认且与更新函数相符。

## 协议与复现

固定全局 batch 8、128 步、两个随机种子 6101、6301。每步相同的 8 个公开音频窗口在 DDP 两个 rank 间均分，初始参数由同一 CPU seed 建立，每 16 步在 rank 0 验证。原生 foreach、融合 AdamW 按 ABBA 顺序运行。另在 DDP 内以 128、25、25、128 MiB bucket 顺序比较融合方案。DDP 启用 gradient_as_bucket_view，并检查每次训练后两个 rank 的参数逐元素相同。

在仓库之外准备上一实验的 16 条公开 FLEURS 音频及 meta，使用厂商环境。先确认各物理卡获配且空闲。

```sh
cd "$PUBLIC_AUDIO_DIR"
export PYTHONPATH="$REPO/experiments/adamw:$PYTHONPATH"
HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 python "$REPO/experiments/ddp/train.py" --output single
HIP_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=23913 \
  "$REPO/experiments/ddp/train.py" --output ddp
```

物理卡编号按实际分配修改。实测单卡和 DDP 使用同一机器的不同设备（单卡设备也是 DDP 的一员）。单卡的初始化与独立模型的启动有时间重叠；DDP 在模型服务释放后进行。输出目录保存同种子基线损失和参数更新张量，仅供本地比较；公开结果只有 CSV。训练代理在完整周期计时中含入数据准备、模型创建、DDP 初始化、首次编译与验证；稳态计时取后 120 步，含验证、同步等待，以较慢 rank 为准。

## 数据

[24 次逐轮数据](results.csv)，表中取同设置各轮中位数。

|设备数|更新|bucket MiB|轮数|周期 ms|稳态步 ms|
|---|---|---:|---:|---:|---:|
|1|foreach|—|4|1432.82|7.49|
|1|融合|—|4|1145.75|5.08|
|2|foreach|25|4|2245.67|14.06|
|2|融合|25|8|1947.09|11.64|
|2|融合|128|4|2015.83|12.07|

每个拓扑内同 seed 的所有训练及验证损失、最终参数更新相对差为 0。双卡融合较双卡 foreach 稳态步时下降 17.2%。但全局 batch=8 时通信代价大于计算缩短，DDP 仍慢于单卡。两拓扑对照的最大差异如下：

|seed|训练损失最大相对差|验证损失最大相对差|最终验证损失相对差|最终更新相对 L2 差|
|---|---:|---:|---:|---:|
|6101|0.00010819|0.00002967|0.000000271|0.002184|
|6301|0.00102946|0.00051807|0.00003285|0.002573|

不同拓扑的 BF16 计算和梯度归约顺序不同。两组最终验证损失差异很小，不能宣称跨设备数逐元素不变；这里没有训练完整 ASR 模型。

DDP logging data（rank 0，跨 run 中位数；各 run 为 DDP 内部平均值）显示融合 25 MiB bucket 的 backward compute/comm/overlap 约 2.72 / 7.16 / 1.40 ms，128 MiB 则为 1.91 / 6.91 / 0.02 ms。25 MiB 相对 128 MiB 步时下降约 3.5%。与 GPU 事件逐层 trace 不等价。下一个值得验证的变量是全局 batch 扩大后的计算通信平衡；单卡/双卡之间始终保持相同 batch 与更新次数。
