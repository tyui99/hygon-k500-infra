# 海光 K500SM_AI 训推基础设施实验

在海光 DCU 上复现 SGLang-Omni 语音推理，定位并发引起的转写差异，开展确定性算子、双卡通信和小规模训练优化实验。首次部署请从下方 **Qwen3-ASR-0.6B 单请求** 开始。1.7B 和 MiniCPM-o 使用各自的实验配置。

**实测硬件**　[K500SM_AI](https://cngpu.org/cards/dcu-k500sm-ai/) · gfx928 · 120 CU · 64 GiB 级 · 单卡推理、双卡通信与全参数训练。部分兼容环境变量保留早期 K100 标识，部署前确认实际卡型。K100-AI、BW1000 未验证。

## 用 CNGPU 查找 K500 实验

[cngpu-kit 已合入 K500 识别](https://github.com/cngpu/cngpu-kit/pull/1)，[社区数据目录已收录双卡训练](https://github.com/cngpu/cngpu-data/pull/14)。使用包含该后端的 [Kit](https://github.com/cngpu/cngpu-kit)，在本仓库根目录执行以下查询。显式选卡只指定查询范围，查目录无需占用设备。

```sh
export REPO="$(pwd -P)"
cngpu --card dcu-k500sm-ai cap search ddp --manifest-dir "$REPO" --json
cngpu --card dcu-k500sm-ai cap search whisper --manifest-dir "$REPO" --json
cngpu --card dcu-k500sm-ai cap search attention --manifest-dir "$REPO" --json
cngpu --card dcu-k500sm-ai cap show k500-qwen3-asr-full-sft --manifest-dir "$REPO" --json
```

搜索结果中，`experiments/ddp` 是频谱代理实验，`experiments/asr_ddp` 是真实模型训练。Kit 优先用[本地清单](cngpu.yaml)补充社区数据。新条目的 `snippet` 可离线读取记录，`verify_cmd` 需按实验说明准备设备和依赖。若能找到条目却缺少 `snippet` 或 `verify_cmd`，先用 `cngpu --card dcu-k500sm-ai data status --json` 查看来源。默认缓存可用 `cngpu --card dcu-k500sm-ai data update --json` 更新；设置了 `CNGPU_DATA_DIR` 时优先读取该目录。

### 离线复算训练与推理结果

用 Python 3 读取[公开训练汇总](experiments/asr_ddp/README.md#离线复算)，比较两种单卡基线、双卡步时和最终参数更新差异。同一命令还会复算 MiniCPM-o 冻结编码器四遍总耗时，包含首遍建缓存。

```sh
python3 experiments/asr_ddp/summary.py
```

**双卡训练**　Qwen3-ASR-0.6B 全参数训练，全局 batch 8。两个种子反序复测，替换 AdamW 后步时从 998.89 降至 905.87 ms（缩短 9.31%）。[配对更正、复跑命令与数值差异](experiments/asr_ddp/README.md)

|单卡场景|复现入口|结果与限制|
|---|---|---|
|MiniCPM-o 4.5 冻结音频骨干|[四遍 ABBA 数据](experiments/asr_ddp/frozen_reuse.csv) · [单卡命令](experiments/asr_ddp/README.md#冻结音频骨干后重复四遍能省多少计算)|12 条固定输入，四遍编码调用 24 → 6。分类头训练 3.880×，语种分类 3.977×。更换音频、增强、顺序或权重须重算。|
|SGLang 解码注意力|[免权重入口](experiments/decode_graph/README.md#one-row-split-replay-on-k500) · [逐次记录](experiments/decode_graph/split_replay.csv)|合成输入，只改一行的 KV 分段。1 → 3 段时 606/2048 个 BF16 值改变，回到 1 段完全恢复。内核数值差异与转写错误率要分开测。|

**单卡推理**　[语音转写与跨模型解码](experiments/decode_graph/README.md) · Qwen3-ASR-0.6B 在 4 条公开音频上做热态交错对照，模型请求中位 1.63 → 0.80 秒，16/16 次与原生生成逐 token 一致。

**MiniCPM-o 4.5 双卡推理**　[TP2 与独立双副本](experiments/replicas/README.md)对照了相同容量下的转写和文本生成。

## 从问题找到实验

| 想验证什么 | 入口与实测结论 |
|---|---|
| 能否完成第一条转录 | [环境预检与安装](docs/reproduction.md) · [分层补丁](docs/patches.md) · [0.6B 真机记录](results/README.md) |
| 相同并发复测，哪些句子变了 | [1.7B SeedTTS 复测与配对命令](experiments/qkv/paired.md) · 英文同配置复测 1,088 对，2 对归一化文本变化 |
| 确定性推理能否保住吞吐 | [QKV 最小复现](experiments/qkv/README.md) · [双模型对照](experiments/qkv/selective.md) · 尚未同时满足吞吐保留 95% 和错误率不升 |
| BMM 资源不足怎么复现 | [三种精度与布局](experiments/bmm/README.md) · 确定性内核默认通过 29/36，调整后 36/36。普通推理仍优先原生 |
| 训练更新能否更快 | [AdamW 频谱预测代理](experiments/adamw/README.md) · [固定全局 batch 双卡 DDP](experiments/ddp/README.md) · [跨拓扑数值定位与固定 microbatch](experiments/ddp/numerics.md) · [真实 Qwen3-ASR 全参数双卡训练](experiments/asr_ddp/README.md) |
| 两张卡如何通信 | [PCIe、P2P、RCCL 与图重放](experiments/communication/README.md) · 双卡微基准；[MiniCPM-o TP1/TP2](experiments/tp2/README.md) · [双副本与 TP2 部署对照](experiments/replicas/README.md) |
| MiniCPM-o 为什么漏答 | [服务适配](experiments/minicpm_o/README.md) · [轻声问候与反事实重放](experiments/greetings/README.md) · 当前 Mel 的位置敏感性已实测；[上游评测 PR](https://github.com/sgl-project/sglang-omni/pull/5413) |

### Qwen3-ASR-1.7B · SeedTTS

海光适配服务，DTK 26.04、SGLang 1.0.0、Omni 35c366d。官方 benchmark 客户端，warm、并发 32，同一服务依次运行。请求含重复音频。

| 语言 | 已评分 / 请求 | 不同音频 | 语料错误率 | 请求/秒 | P95 请求耗时 |
|---|---:|---:|---:|---:|---:|
| 英文 | 1088/1088 | 666 | WER 1.2107% | 34.13 | 1.184 s |
| 中文 | 2020/2020 | 1010 | CER 0.6173% | 37.02 | 1.127 s |
| 英文复测 | 1088/1088 | 666 | WER 1.2031% | 33.85 | 1.190 s |

WER/CER 采用 Omni 官方评分器对归一化文本的语料级编辑错误率，即所有已评分请求的替换、插入、删除次数之和除以参考词（英文）或字符（中文）总数。三次运行均无失败或漏评，重复音频按请求计入；[归一化规则、固定模型与数据修订、复现命令](experiments/qkv/paired.md#官方-asr-cli-结果复验--qwen3-asr-17b)。

[配对工具](tools/omni_asr_pairs.py) 可直接读取已有结果。接入官方 CLI 的版本见 [Omni #5384](https://github.com/sgl-project/sglang-omni/pull/5384)。复测差异不能解释为优化收益。

[架构走读](docs/architecture.md) · [参考与许可](docs/sources.md) · [独立实验：AdamW](experiments/adamw/README.md)

## Qwen3-ASR-0.6B 单请求复现

### 先确认你有合适的基础镜像

| 前提 | 已验证的组合 |
|---|---|
| 系统 | Linux x86_64，Python 3.11.9，DTK 26.04，厂商驱动与开发工具可用 |
| 厂商组件 | 系统 Python 已有 torch 2.9.0+das.opt1.dtk2604，hy-smi 可读取设备，/opt/dtk 与 /opt/hyhal 可用 |
| 工具 | Bash、Git、GNU tar、curl、g++、Python venv、uv 0.9.26 |
| 资源 | 独占或获配的空闲 64 GiB 级卡；建议本地盘至少留 15 GiB，需可执行、支持符号链接 |
| 联网 | GitHub codeload、PyPI、光合源、Hugging Face。只下载公开资源，无需向项目提交密钥 |

适用于已有海光开发环境的用户。脚本不安装驱动或改系统 Torch。在新 shell 中退出旧虚拟环境，保留厂商镜像的编译器与动态库设置。不要用 sudo 运行，不要在已有项目或共享写目录中解包。

## 获取项目

```bash
git clone https://github.com/tyui99/hygon-k500-infra.git
cd hygon-k500-infra
```

## 从仓库根目录开始

如果镜像没有 uv，可将其单独安装到一个新工具环境。已有对应版本可跳过。

```bash
TOOLS=$(mktemp -d)
python3.11 -m venv "$TOOLS/bootstrap"
"$TOOLS/bootstrap/bin/python" -m pip install uv==0.9.26
mkdir "$TOOLS/bin"
ln -s "$TOOLS/bootstrap/bin/uv" "$TOOLS/bin/uv"
export PATH="$TOOLS/bin:$PATH"
```

以下示例假定你获配了物理卡 0。先确认编号和调度器授权。若容器已经重映射设备编号，不要直接套用可见性设置。

```bash
export K100_CARD=0
export K100_WORK="$(mktemp -d)"
export K100_PORT=23695
python3.11 scripts/doctor.py
bash scripts/setup.sh
bash scripts/smoke.sh
```

工作目录必须在仓库外。上例使用系统临时盘，重启后可能消失。要长期复用，可把 K100_WORK 设为本地持久盘上新建的私有绝对路径。保留此变量方便后续复跑。预检拒绝正忙或显存占用达到 500 MiB 的卡，这只是检查时的快照，不提供调度锁。

**成功时应看到**

```text
HTTP 200 | How many cars are there in the picture?
```

首次编译可能需要几分钟。脚本仅绑定本机回环地址，检查 HCU 插件与三个 hook、模型身份、上游 WAV 的校验值以及转录文本，最后关闭自己启动的服务。检查进程退出码和本次私有目录中的 summary.json，失败时阅读同目录 server.log。不要直接公开日志。

- **再次验证**　保持相同工作目录并重新运行 `bash scripts/smoke.sh`。每次验证有独立运行目录。
- **长期调试**　先运行 `python3.11 scripts/doctor.py`，再在前台执行 `bash scripts/runtime.sh`。通过本机 `/v1/audio/transcriptions` 请求，模型名为 `qwen3-asr`。手动模式不自动退出，不要在同卡同时跑 smoke。
- **重建**　新建工作目录。可将原 downloads 目录中的精确制品预置到新目录，运行 `bash scripts/setup.sh --cache-only-artifacts`。仍需 PyPI 安装 Python 包和构建工具。校验失败会中止。已开始建 venv 的目录不会被覆盖。
- **其他 K100 标识**　仅对确认是 gfx928 的 K100、K100-AI 或 K100_AI 可显式设置 `K100_ALLOW_UNVERIFIED=1` 试验。不要据此跨卡宣称验证完成。

## 复跑单卡基准

4.62 秒英语样例，默认缓存与关闭前缀缓存各 10 次文本完全匹配，中位请求耗时分别为 559.527 ms 和 551.195 ms。仅限重复样例。用 [prefill.py](tools/prefill.py) 从私有日志提取每次请求新增和命中的 token 数。

```bash
K100_DISABLE_RADIX=0 bash scripts/smoke.sh --benchmark
K100_DISABLE_RADIX=1 bash scripts/smoke.sh --benchmark
```

两条命令分别启动服务，第一组保留默认前缀缓存，第二组向 ASR 引擎传入 `disable_radix_cache=true`。每组通过一次预热转录后，按并发 1 连续请求十次。每条都核对文本，结果放入私有运行目录的 benchmark.json。单条失败计入分母，整轮返回非零。重复音频可能受缓存影响，不能代表不同输入的生产吞吐。详见[数据与复算方法](results/README.md)。

## 为什么需要这个项目

Omni 已有 ASR 接口和音频编码器，海光已有 SRT 插件与平台适配器。本项目解决这几层衔接处的加载顺序、请求协议、二进制构建选择和编译器兼容问题。补丁只修改工作目录里的源码及新装的 Python 包。厂商 Torch 和配套模块通过符号链接提供，请勿原地编辑这些链接目标，也不要对该环境执行批量升级或卸载 Torch。

| 位置 | 作用 |
|---|---|
| [locks/](locks/) | 20 个带哈希的代码、wheel 和模型制品。普通 Python 依赖按版本锁定，未锁定所有构建工具或 PyPI 文件哈希 |
| [scripts/](scripts/) | 设备检查、下载、安装、启动、单样本验证和基准 |
| [patches/](patches/) | Omni、HCU、SRT、Triton 四层差异 |
| [并发对照](results/encoder/README.md) | 可选的音频图实验，首次运行保留单请求默认值 |
| [results/](results/) | 脱敏真机证据和未验证项 |
| [docs/](docs/) | 上游职责、排错方法和后续迭代 |

这是开发兼容配置。原生 sgl_kernel、Triton PDL、跨节点传输、图模式、投机解码、多请求并发和多样本性能均不在通过范围。服务只用于本地验证，不要直接对公网开放。
