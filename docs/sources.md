# 来源、许可与协作

项目已收录于 [CNGPU K500SM_AI](https://cngpu.org/cards/dcu-k500sm-ai/)（[认领讨论](https://github.com/cngpu/cngpu-data/issues/3) · [独立卡片](https://github.com/cngpu/cngpu-data/pull/4)）。实测范围限于 K500SM_AI。具体 VCS 提交、模型修订及每个下载制品的 SHA-256 在 [artifacts.txt](../locks/artifacts.txt) 中。

| 参考项目 | 本项目使用的部分 |
|---|---|
| [CNGPU](https://github.com/cngpu) · [s5000-infra](https://github.com/cngpu/s5000-infra) · [zw810e-infra](https://github.com/cngpu/zw810e-infra) | 采用按实测环境、已有生态、补丁索引和验证材料说明支持范围的做法。没有移用其他卡的成绩。 |
| [cngpu-kit](https://github.com/cngpu/cngpu-kit) · [cngpu-data](https://github.com/cngpu/cngpu-data) | Kit 提供设备识别，社区数据维护卡片和复现命令，本地 [manifest](../cngpu.yaml) 补充源码位置。性能 guard 尚未标定。 |
| [Strata Qwen4 DCU 硬件记录](https://github.com/SonoL7/strata-qwen4-dcu/blob/main/data/hardware.zh-CN.md) | 区分 K500SM_AI 与 128 CU 的 K100-AI。系列归类参考社区，型号记录取自实机。 |
| [SGLang-Omni](https://github.com/sgl-project/sglang-omni/tree/35c366dede563250d52290402ada06dacb9932f1) · [SGLang](https://github.com/sgl-project/sglang/tree/v1.0.0) | 原有服务、请求调度、公开 WAV，由安装脚本获取。变更见 [Omni](../patches/omni/) 和 [SRT](../patches/srt/) 补丁。 |
| [海光插件](https://github.com/HYGON-AI/sglang-plugin-das/tree/92ba3409ddb1ca75c46027c04f96717ee3b2256b) · [adapter-das](https://github.com/HYGON-AI/adapter-das/tree/40400cc1415db869236809127d1a9e7179b6e8e1) | 已有 HCU 注册和平台适配。补充 [SRT 1.0 调用契约](../patches/hcu/)；参阅[第三方声明](https://github.com/HYGON-AI/sglang-plugin-das/blob/92ba3409ddb1ca75c46027c04f96717ee3b2256b/THIRD_PARTY_NOTICES.md)。 |
| [光合源](https://pypi.sourcefind.cn/) · [aiter-das](https://github.com/HYGON-AI/aiter-das) | 使用官方二进制及 AITER 源码，不随仓库分发。Triton 的局部修改见 [GEP 补丁](../patches/triton/gcvm17-gep.patch)。 |
| [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/tree/5eb144179a02acc5e5ba31e748d22b0cf3e303b0) | 仅按修订下载推理所需文件，不包含用户数据。 |

新增脚本与文档按 [Apache-2.0](../LICENSE) 提供。上游差异保留原有声明，参阅 [Omni](../licenses/LICENSE-omni)、[HCU](../licenses/LICENSE-hcu)、[SRT](../licenses/LICENSE-srt) 和 [Triton](../licenses/LICENSE-triton) 许可。安装前需核对厂商镜像、第三方软件和模型适用条款。

## 如果要贡献结果

公开时只写卡型、架构、软件版本、补丁版本、公开样例 ID、结果和未测项。不同型号分行记录。请勿提交原始日志、截图中的环境信息、账号、路径、连接配置、录音、第三方 wheel 或模型。复现失败可只摘录异常类型和首个失败阶段，先检查其余上下文。

## 仓库与发版边界

按 [CNGPU 贡献规则](https://github.com/cngpu/cngpu-data#how-to-contribute)，项目可由贡献者自行托管。建议按以下边界维护。

| 位置 | 维护内容 | 什么时候改 |
|---|---|---|
| 本仓库 | 安装入口、四层补丁、制品锁、实测记录 | 每个可复现版本同时固定这些内容。发布包只包含受版本管理的公开文件 |
| Omni 与海光插件各自的上游 | 可独立合并的最小修复、对应回归用例 | 分开提 PR。合入后更新对应锁文件，在新环境去掉补丁复跑，保留历史结果 |
| cngpu-data | 项目链接、方向、实测型号、证据链接 | 变更复现协议时链接对应的公开提交。其他型号由对应用户提供独立实测 |

只有当另一项工作能独立安装、有自己的用户和发版节奏时才考虑拆仓。例如多个模型共用的海光诊断工具可以独立发布，由本仓库固定其版本。仅仅新增一组 ASR 样例或一个编译补丁不需要拆仓。

公开前核对新增代码的授权、上游差异的再分发条款、署名与实际发布身份。检查将要发布的文件和提交历史。不要将私有工作目录整体推送到公开平台。
