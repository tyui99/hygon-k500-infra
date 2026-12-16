# K100 Omni ASR

**把语音识别模型搬上海光 DCU，最费时间的往往是找出哪一层出了问题。** 例如，明明只想转录一段音频，服务却可能在启动时就卡在另一个模型的编译上。

这里用 SGLang-Omni 在海光单卡上跑通了 Qwen3-ASR-0.6B。你可以先对照设备和依赖版本，再按报错找到对应的补丁，最后用同一段公开音频核对转录结果。换环境时，也能从第一个出现差异的地方查起。

**实测范围**　海光 K500SM_AI · gfx928 · 120 CU · 64 GiB 级 · 单卡单请求。社区已[单独收录 K500SM_AI](https://cngpu.org/cards/dcu-k500sm-ai/)。128 CU 的 K100-AI、BW1000 和其他 DTK 组合未验证。

[真机记录](results/README.md) · [安装细节](docs/reproduction.md) · [架构走读](docs/architecture.md) · [故障与补丁清单](docs/patches.md) · [参考与许可](docs/sources.md)

[独立实验：BF16 QKV 最小复现](experiments/qkv/README.md) · 无需模型或音频。

## 先确认你有合适的基础镜像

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
git clone https://github.com/tyui99/k100-omni-asr.git
cd k100-omni-asr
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
