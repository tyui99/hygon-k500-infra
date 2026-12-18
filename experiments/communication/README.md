# K500SM_AI · 单机双卡通信

两张 K500SM_AI（gfx928、120 CU、每卡 65520 MiB），DTK 26.04、DAS PyTorch 2.9.0+das.opt1.dtk2604。服务器第三张卡同时运行独立的模型初始化与诊断。另选两张空闲卡，不同进程串行执行下列通信实验，使用现有厂商镜像。拓扑检查中三卡两两可访问，均为 PCIe、3 跳，未测三卡集合通信。

## 复现

物理卡编号服从实际分配，下面只是双卡环境示例。运行前通过 hy-smi 确认两张卡空闲。

```sh
export HIP_VISIBLE_DEVICES=1,2 CUDA_VISIBLE_DEVICES=1,2
hy-smi --showtopoaccess --showtopohops --showtopotype
cd experiments/communication
python bench.py copy
python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 \
  --master-addr=127.0.0.1 --master-port=23911 bench.py collective
python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 \
  --master-addr=127.0.0.1 --master-port=23912 graph.py
python peer.py
```

实机使用本机 loopback rendezvous、两进程，未运行 TP2 模型。每个 CUDA 设备在 HIP 下映射为进程内部编号 0、1。图捕获需运行时支持通信图；遇到报错或挂起应退出隔离进程，不跳过正确性检查。

## 结果

[全量汇总数据](results.csv)。时间均为墙钟微秒，含同步。payload_gbs = 单个 payload 字节数 / 时间（秒）/ 1e9。不是 PCIe 物理链路计数器或所有 rank 流量的总和。

### P2P

一次操作前后两卡同步，5 次预热、20 次测量。device_copy 使用 torch Tensor.copy_，host_staged 使用固定 pinned 内存及两次拷贝。两个方向在变更输入后逐元素检查。HIP 检查 peer access 并用 hipMemcpyPeerAsync 在源设备当前流发射，另一个进程按 torch、HIP、HIP、torch 交错运行，当前表选进程内 0 → 1 方向。每条路径 40 个测量值。

|Payload|PyTorch μs|HIP μs|HIP Payload GB/s|
|---|---:|---:|---:|
|4 B|102.74|17.63|0.000227|
|64 KiB|106.18|21.96|2.98|
|1 MiB|159.92|92.02|11.40|
|16 MiB|1343.58|1246.32|13.46|
|64 MiB|5058.18|4881.65|13.75|

小消息有明显发射与同步成本，64 MiB 已接近连续数据传输平台。原生 HIP API 在此独立单流拷贝条件下更快，尚未验证任意流、多线程、和计算重叠或 PyTorch allocator 生命周期，不能直接替换框架的通用拷贝实现。

### RCCL AllReduce

torch.distributed 的 nccl 后端，2 rank、FP32 与 BF16，6 种 payload。每次 barrier 与输入初始化置于计时外，均检查数学结果。各 rank 单次耗时取最大值，再统计 20 次的中位数和 P95。64 MiB 的 FP32 / BF16 payload 吞吐分别为 11.12 / 8.74 GB/s。

静态图实验使用 BF16，图内包含静态缓冲区输入拷贝与 AllReduce。Eager、Graph、Graph、Eager 交错 5 轮，每个采样连续执行 20 次并同步，取慢 rank 的每操作均值。每条路径以 10 组均值计算中位数和 P95。捕获、预热、同步 barrier 不计入。两种不同输入分别检查 Eager、Graph 输出。

|Payload|Eager μs|Graph μs|耗时降低|
|---|---:|---:|---:|
|4 KiB|118.40|56.69|52.1%|
|64 KiB|117.38|76.01|35.2%|
|1 MiB|237.46|206.94|12.9%|

适用于探索 TP2 decode 小消息通信与训练中固定大小的集合通信。需要在模型同负载、同精度设置下测量 TP1/TP2，或在训练中测量通信与计算重叠、完整步时，才能确认系统收益。此处仅有两卡微基准，未测真实训练或推理加速。

另选第二对 K500SM_AI，沿用相同图重放协议复测（第三张卡运行独立参考模型）。4 KiB、64 KiB、1 MiB 的 Eager / Graph 分别为 119.94 / 56.97、139.47 / 76.47、238.32 / 207.31 μs。三组均通过不同输入正确性检查，对应首对数据中的收益方向一致。CSV 中记为 graph_replica；每次仍是两张卡的实验。
