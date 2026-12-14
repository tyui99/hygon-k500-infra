# 兼容补丁与未解决项

下表按应用顺序列出。当前只验收组合，未逐个撤除证明所有补丁均为必需。上游升级时先在新目录复查首个失败点。

| 归属 | 补丁 | 原因和处理 | 还需验证 |
|---|---|---|---|
| Omni | [load-plugins](../patches/omni/load-plugins.patch) | 在首次参数解析前加载通用插件，含顺序测试 | 多插件共存、其他平台 |
| Omni | [lazy-nemotron](../patches/omni/lazy-nemotron.patch) | 推迟无关模型的 flex attention 编译 | Nemotron 本身未测 |
| HCU | [lightop](../patches/hcu/lightop.patch) | 延后可选符号导入，兼容旧模块路径 | MoE、DSA、DeepEP、FP8 等分支未验收，不能推断其他模型可用 |
| HCU | [Qwen3](../patches/hcu/hcu-qwen3-srt.patch) | 补齐 QK norm 引用和构造参数，保持 prefill 融合关闭 | 未启用融合，不能宣称融合加速 |
| HCU | [srt1](../patches/hcu/srt1.patch) | 请求状态、缓存保护、状态槽预算和迭代绑定，附 12 个回归用例 | 真机非零槽、旧版、SWA 和跨卡 |
| SRT | [dual-gemm](../patches/srt/dual-gemm-hip.patch) | HIP 不进入相应 CUDA 专用路径 | 未验证所有 GEMM 形状 |
| SRT | [small-copy](../patches/srt/small-copy-hip.patch) | HIP 使用通用复制路径 | 未测复制带宽 |
| Triton | [gcvm17-gep](../patches/triton/gcvm17-gep.patch) | gfx928 上移除 GCVM 17 无法解析的 LLVM GEP 环绕标志 | 仅锁定编译器组合。新 DTK 先验证原生编译，勿跨版本套用 |

## 复现时最容易踩的坑

- **安装时找不到 kernels_data**。独立构建 Omni 和海光插件，显式锁定 kernels 与 kernels-data。不要对厂商 Torch 直接执行上游默认依赖升级。
- **首启像死循环**。发现 TVM 可选 Torch DLPack 编译进程反复拉起子进程。运行脚本仅对当前进程关闭该扩展。首次 AITER 编译仍需等待；遇到编译器探测报错要继续看是否有 finish build。
- **旧 FlashAttention 链接返回 410**。曾用的 2.8.4 构建已不可直接下载。当前锁定 2.8.3 的 2612082059.g5c7f24 构建，接口文件哈希与旧成功版本相同。其他同名 2.8.3 包未必支持 seqused_k。不能只看短版本号，也不要删除该参数绕过长度语义。
- **插件已执行却不能转录**。从 worker 内首次异常开始，依次查三处 hook、模型加载、音频编码、首个 prefill 和 decode。已弃用的禁用三个注册的补丁不在这里。
- **出现 triton.backends.hcu 缺失**。此环境使用 Triton AMD 后端，适配器的 PDL 扩展未加载。另有缺失 hook、原生 sgl_kernel 未注册和可选跨节点依赖告警。运行脚本显式设置 HCU_REQUIRE_NATIVE=0 和 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1，仅用于开发验证，严禁将其表述为全原生验证。
- **哈希不匹配**。停止安装，核对来源。若上游重打包或轮换 nightly，先用独立目录审阅、验证新构建，再更新锁文件。不要自动信任新的校验值。

## 分阶段改进

1. 固定现有样例，优先复核 native sgl_kernel、Triton PDL 及关停时可能出现的资源回收告警。一次只改变一个组件。
2. 拆分 HCU 的 LightOp 延迟导入和具体算子适配。再用有状态模型覆盖非零状态槽。两个上游仓库分别提交，不混入复现脚本。
3. 在许可允许的公开数据集上增加中文、英文和静音样例。先核对转录质量，再固定同卡同输入的冷启动、稳态延迟、RTF 和显存。RTF 取转录耗时除以音频时长，单独列出失败请求数。
