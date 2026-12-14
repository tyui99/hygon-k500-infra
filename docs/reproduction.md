# 安装和复核细节

## 什么叫干净

新建的工作目录有自己的 venv、uv 下载缓存、源码、PyTorch 扩展目录、AITER 构建目录、Triton 缓存与运行日志。主路径关闭 system-site-packages。只将基础镜像里的 torch、torchgen、functorch 和匹配的 torch 发行元数据链接到 venv，不修改原文件。驱动、DTK、编译器、系统动态库和 Python 仍由镜像提供。虚拟环境不等于从裸机重建操作系统。

安装顺序见 [setup.sh](../scripts/setup.sh)。先对锁定制品逐个校验，再创建环境。普通 Python 包按两张精确版本表安装，第二张表记录从首次联调发现的镜像侧 Python 依赖。通过 --no-deps 避免解析器替换 DAS Torch。因此本组合只承诺当前 ASR 路径，不具备上游所有可选功能。构建后不要直接执行 pip install -U。

## 分层查错

| 最早失败位置 | 先看什么 | 处理方式 |
|---|---|---|
| doctor | Python 和 Torch 是否属于同一厂商镜像，物理卡编号是否获配 | 切回正确镜像和空闲卡。不要自行终止其他作业 |
| fetch | URL、精确包名和哈希 | 可从可信缓存按 locks/artifacts.txt 第二列预置到 downloads，校验仍执行 |
| uv 安装 | PyPI 连通性、Python ABI、是否使用指定 uv | 保持原工作目录用于诊断，换新目录，复用已校验下载文件 |
| git apply | 补丁路径及首个失败块 | 对照固定版本，不能拿最新版目录强套旧补丁 |
| AITER 编译 | 第一条真实编译失败和后续 finish build | 检查 DTK 开发头、编译器和磁盘，单条 flag probe 失败不等于构建失败 |
| 插件与模型 | 先查插件执行和三个 hook，再查首个 worker 异常 | 区分可选 relay 告警和导致 worker 退出的错误 |
| 转录与退出 | 本次 server.log 的 POST 状态、summary.json、退出状态 | 首次失败不要将后续缓存命中算作冷启动。关停后检查设备占用 |

工作目录不应与他人共用。只有下载物已放在正确位置时才使用 --cache-only-artifacts，它不禁止 uv 访问 Python 包索引。调试时可单独运行下面的命令，仅下载并校验 20 个制品，不启动模型。

```bash
python3.11 scripts/fetch.py
```

## 迁移时保持可比

先固定模型修订、样例哈希、英语提示、并发 1 和图模式关闭。每次只换一个组件。记录第一次失败、真实请求和退出是否正常。若更换 DTK，应重新确认 Torch ABI、Triton 与 FlashAttention，不能把这批 wheel 当成跨版本通用包。只做文档展示时引用脱敏结果，原始工作目录不得上传。
