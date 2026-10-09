# 🍊 Orange BliveClip

<img src="assets/logo-256.png" width="160" alt="Orange BliveClip logo" />

**Bilibili 直播录制与精彩片段制作工具**

把一场直播录下来，边录边收弹幕，自动给出候选精彩区间，你在审核表里逐条确认，
最后直接导出切片（MP4 + SRT）或者 Premiere 交换文件（OTIO JSON / FCPXML）。

- 版本 **v1.0.0**，Windows 桌面程序（PySide6 + Fluent 风格界面，中/英双语）
- 许可 **GPL-3.0-or-later**（见 [`LICENSE`](LICENSE) 与 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）
- 本仓库只含源码、测试与文档：**不含任何真实录制内容、Cookie、账号凭据，也不含模型权重**
- 联系 **<sorangecc@gmail.com>**（功能请求与反馈）。安全问题请按 `SECURITY.md` 私下报告，任何通道都不要贴 Cookie

> 这不是"AI 一键出切片"的工具。机器打分只负责把候选区间排个序，**每一段最终都由人确认**——
> 这是有意的设计，理由写在 [`docs/M4.md`](docs/M4.md)。

---

## 它现在能做什么（都在本机实机跑通过）

| 环节 | 实际行为 |
| --- | --- |
| 录制 | 输入房间号点一次「开始录制」：FFmpeg 拉流并按分段长度切成 `segment_000000.mkv` …，同时写会话清单 |
| 弹幕 | 同一次录制里连 B 站聊天 WebSocket，只存文本 + 时间戳（不落发送者身份） |
| 分析 | 每关掉一个分段自动推过 `analyze-danmaku → analyze-highlights`，产出候选区间；自动线不含语音 |
| 语音 | 分析页单独的卡：本地 Qwen3-ASR 权重 + CPU 推理，出区间级转录（可选手动触发） |
| 审核 | 覆盖**整场**的时间表，机器命中只是标记；可改起止时间、逐条勾选，播放器内置 |
| 导出 | 按人工决定切出 MP4 + SRT（支持跨多分段的片段），或导出 OTIO / FCPXML 时间线 |
| 命令行 | `blive-clip` 十个子命令，同一套逻辑不用界面也能跑 |

打包版 exe 上实测跑通过：1 分钟真实直播录制 + 236 条弹幕收集 + 队列自动分析 + CPU 转录到字幕 + 导出
`clip_001.srt`。详见 [`docs/USAGE.md`](docs/USAGE.md) 第 12 节。

## 它还不能保证什么（诚实清单）

以下都是**代码写完但没有实机验证**，或者是**环境决定的硬边界**。踩到之前请先看这一节：

- **CUDA 语音识别未实测。** 设备下拉里选 CUDA 会把 `--asr-device cuda` 传给子进程；这台机给不了
  CUDA 时按退出码 4 失败并原话报错，**不会偷偷降级成 CPU**。文档里的转录数据全部来自 CPU。
- **1080P（原画）未实测。** 匿名 `playurl` 的实测上限是 1280x720 @1.17 Mbps，请求更高只是照样回
  `current_qn 250`；要原画需要你自己的登录 Cookie，而这条路径本机没跑过。
- **Cookie 换 token 的官方弹幕路线未实测**，当前实测走的是匿名第三方 conn-info worker。
- **音频到文本的强制对齐未实现/未验证**，时间来自录制侧的真实墙钟，字幕粒度是区间级、不是逐句。
- **播放器跟随系统默认音频设备**（插拔耳机自动切）已在源码修好，但没有实机听测过插拔过程；
  这一处修复目前**只在源码里**，不在任何已打包的 exe 里。对应的自动化用例需要两个音频输出设备
  才有得可切，单输出机器和 CI runner 上它是 SKIPPED。
- **导入外部回放**（`导入外部回放` 卡）已实现并已打进包里，但从未对着一份真实回放存档 + 弹幕存档跑过。
- **小时级长录 + 长时间 WebSocket 稳定性未验证**（有过一次 56 分钟真实会话跑通，但那是人工盯着的单次样本）。
- **Premiere 里"导入成功"这一步未验证**：交换文件生成过、字段核对过，但没有在真实 Premiere 里点过导入。
- **没有默认项目文件夹**：不打开项目时产物落在进程当前工作目录（打包版就是 exe 旁边）。
- 历史弹幕整场回补依赖第三方镜像接口，可用性不由本项目保证；不在服务上时实时收集不受影响。

---

## 环境要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Windows 10/11 x64（其它系统未测试，界面依赖 Windows 无边框窗口实现） |
| Python | **3.14**（`requires-python = ">=3.14,<3.15"`：3.14 是本项目唯一实际跑过的解释器。这个上界不是被依赖卡住的——PySide6 6.12 的 wheel 写的是 `<3.16,>=3.10`——只是 3.15 在这里从未跑过，所以不写进范围 |
| FFmpeg | 需要，且**不随仓库分发**。装好后放进 `PATH`，或在设置页填写可执行文件路径 |
| 磁盘 | 一场两小时直播的原始分段以 GB 计；语音识别权重另有 ~4 GB，需自行下载 |
| GPU | 可选，且未验证。CPU 转录用得到 |

## 从源码安装并启动

```powershell
git clone <本仓库地址>
cd blive-clip
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -e ".[gui]"        # 桌面程序本体（PySide6 + Fluent 组件）
python -m app.gui              # 启动窗口
```

不想开窗口也能确认装好了（无显示环境下建窗口再退出）：

```powershell
python -m app.gui --selftest --offscreen
```

这条安装路径在 2026-10-09 用一个全新的临时虚拟环境重测过：`pip install -e ".[gui,dev]"`
成功构建出 `blive_clip-1.0.0-0.editable` 轮子，装到的是 PySide6 6.12.0（比开发机的 6.11.2 新，
许可表达式相同，见 `THIRD_PARTY_NOTICES.md`），随后 `python -m app.gui --selftest --offscreen`
正常建出窗口并以 0 退出，`tests/test_danmaku_ws.py` + `tests/test_cli.py` 在那个环境里也全部通过。

界面启动失败并提示缺 `PySide6`，就是漏了 `.[gui]` 这个 extra：仓库根目录的
`pip install .` 只装标准库部分（命令行与核心分析），不含任何第三方运行时依赖。

需要语音识别再装：

```powershell
pip install -e ".[gui,asr]"    # numpy / torch / transformers
```

权重不在仓库里，也**不由程序下载**：界面只接受本地模型**目录**（设置项 `asr.model_path`，
启动子进程时作为 `BLIVE_ASR_MODEL` 传下去，并且带 `HF_HUB_OFFLINE=1`）。
命令行直接跑 `--asr-backend qwen3-asr` 之前请先设好 `BLIVE_ASR_MODEL` 指向本地目录——不设时
`app/asr/qwen_backend.py` 会退回 Hugging Face 的模型 id，那就是一次几 GB 的下载。

## 打包成 exe

```powershell
pip install pyinstaller
pyinstaller packaging/OrangeBliveClip.spec --distpath dist_publish
```

产物是文件夹分发（`dist_publish\OrangeBliveClip\OrangeBliveClip.exe`），体积主要来自 PySide6。
版本号只有一个来源：`app/__init__.py` 里的 `__version__`，spec 会读它并同时生成窗口底部文案和
Windows 文件属性，改版本不需要动第二处。

## 命令行

```powershell
pip install -e .                # 只装核心，标准库即可运行
blive-clip --help
```

子命令按流水线排：`fetch`（历史弹幕）、`analyze-danmaku`、`build-asr-ranges`、`transcribe`、
`extract-asr-audio`、`analyze-highlights`、`prepare-review`、`apply-review`、`cut-clips`、
`run-pipeline`（一把梭）。

一个容易踩的口径：`transcribe` 是 M3A 时代留下的，`--backend` 只有 `fake`；**真实转录走
`run-pipeline --asr-backend qwen3-asr --asr-device cpu`**（界面分析页里那张卡拼的就是这条命令，
见 `app/gui/core/asr_runtime.py::build_command`）。每阶段的输入输出契约写在
[`docs/M4.md`](docs/M4.md)、[`docs/M5.md`](docs/M5.md)、[`docs/M6.md`](docs/M6.md)。

## 测试

```powershell
python -m pytest -q -rs                              # 全量（默认不碰真实直播间、不需要 GPU/FFmpeg）
python -m pytest tests/test_gui_smoke.py -v          # 界面冒烟（offscreen 平台）
python -m compileall -q app tests                    # 字节码编译
```

本轮重测（2026-10-09，Python 3.14.7 / pytest 9.1.1 / PySide6 6.11.2，`QT_QPA_PLATFORM=offscreen`，
本机 FFmpeg 在 `PATH` 上，未安装 `asr` 那组依赖，因此语音相关用例只跑命令构建与磁盘契约）：

| 命令 | 结果 |
| --- | --- |
| `python -m pytest -q -rs` | **1063 passed, 5 skipped**，约 403 s |
| `python -m pytest tests/test_gui_smoke.py tests/test_gui_recording.py` | **69 passed, 2 skipped**，225 s |
| `python -m pytest tests/test_danmaku_ws.py tests/test_danmaku_collection.py tests/test_recording_control.py tests/test_bilibili_resolver.py` | **144 passed**，14 s |
| `python -m compileall -q app tests` | 退出码 0 |

5 个 skip 都带具体原因、由 `-rs` 逐条打印：4 个是环境变量门控（见下面一段），1 个是硬件能力门控——
`test_the_player_follows_the_system_default_output_device` 要验证「换默认输出后播放器跟着切」，
机器上必须同时存在两个音频输出设备；本机只剩一个扬声器时它报 SKIPPED，而不是空跑一遍算通过。
没有删除任何用例，也没有用 `xfail` 掩盖失败。

需要真实网络/真实媒体的测试都靠环境变量门控，不设就跳过，一共九个：
`BLIVE_RECORD_ROOM`、`BLIVE_RECORD_SECONDS`、`BLIVE_RECORD_KEEP`、`BLIVE_GUI_TEST_VIDEO`、`BLIVE_GUI_TEST_DURATION`、`BLIVE_GUI_TEST_SECONDS`、`BLIVE_QWEN_ASR_MODEL`、`BLIVE_QWEN_FORCED_ALIGNER_MODEL`、`BLIVE_VALIDATE_PREMIERE`。
**请勿把带真实房间的用例接进 CI。**

---

## 目录结构

```
blive-clip/
├─ app/
│  ├─ api/          # HTTP 客户端：房间信息、playurl、弹幕 conn-info
│  ├─ analysis/     # 弹幕信号统计
│  ├─ asr/          # Qwen3-ASR 推理与转录产物
│  ├─ cli/          # argparse 子命令
│  ├─ clips/        # 切片写入
│  ├─ config/       # 全部业务默认值（接口地址、超时、分段长度……）
│  ├─ danmaku/      # 数据模型、解析、历史采集、实时 WebSocket
│  ├─ export/       # MP4/SRT 导出与 Premiere 交换（OTIO / FCPXML）
│  ├─ gui/          # core/（不依赖 Qt 的应用核心）+ qt/（PySide6 界面）
│  ├─ highlights/   # 候选区间打分
│  ├─ i18n/         # zh_CN / en_US 语言资源
│  ├─ pipeline/     # 阶段编排
│  ├─ recording/    # 录制后端、控制器、队列、会话视图、外部回放导入
│  └─ storage/      # 原子写、分页存储、进度
├─ assets/          # 提交进仓库的图像资产（logo 预览）
├─ docs/            # USAGE / GUI / RECORDING / M4 / M5 / M6
├─ packaging/       # PyInstaller spec、入口脚本、.ico
├─ scripts/         # 开发者的一次性验证脚本（ASR 计时基准、语音段扫描取样）
└─ tests/           # pytest 套件与离线 fixture
```

运行时生成的东西**不进仓库**（`.gitignore` 已覆盖并逐条验证过）：`recordings/`、`data/`、
`.blive-gui/`（含本机 Cookie 的界面设置）、`dist*/`、`build*/`、`.venv*/`。

## 界面用到的外部服务

| 服务 | 用途 | 需要凭据吗 |
| --- | --- | --- |
| `api.live.bilibili.com` | 房间信息、`playurl` 取流地址、聊天 conn-info | 匿名可取 720p 流；conn-info 匿名被拒（`-352`），Cookie 可选 |
| B 站聊天 WebSocket | 录制期间的实时弹幕 | 用 conn-info 返回的 token |
| 第三方镜像（Danmakus） | 历史弹幕分页回补 | 否；可用性不保证 |
| 第三方 conn-info worker | 匿名拿 chat token 的兜底 | 否；**非官方、无契约** |

程序不会向除上表以外的地址发送任何数据，也不会上传录制内容。

## 文档

- [`docs/USAGE.md`](docs/USAGE.md) — 每个页面、每个按钮的真实行为，以及"当前版本的真实边界"
- [`docs/GUI.md`](docs/GUI.md) — 界面设计约定与 i18n 规则
- [`docs/RECORDING.md`](docs/RECORDING.md) — 录制/弹幕收集的验证记录（含失败与踩坑）
- [`docs/M4.md`](docs/M4.md) / [`docs/M5.md`](docs/M5.md) / [`docs/M6.md`](docs/M6.md) — 内部流水线阶段
  （M1–M6 是内部阶段标识，不是产品名，保留是为了对得上代码与产物）

## 贡献与安全

改代码前请读 [`CONTRIBUTING.md`](CONTRIBUTING.md)（有一条硬规则：流水线阶段的行为是冻结的，
测试不许为了变绿而删掉）。发现安全问题请按 [`SECURITY.md`](SECURITY.md) 私下报告，
**不要在公开 issue 里贴 Cookie、`SESSDATA`、`bili_jct`、token 或真实录制文件。**

功能请求、使用问题和反馈欢迎直接写信到 **<sorangecc@gmail.com>**，或者开 issue。
涉及 Cookie、token 或真实录制内容的话题**不要写信正文**：走 `SECURITY.md` 里的私下报告通道，或先开一个只写标题的 issue 再由维护者私下跟进。

## 许可与第三方

Orange BliveClip 是 GPL-3.0-or-later 的自由软件，因为它的界面依赖 QFluentWidgets（GPL v3）。
`LICENSE` 是 GPL v3 原文，未作改写。各依赖的真实许可、以及它们如何到达用户（随 pip 安装 /
在 `PATH` 上 / 用户自行下载 / 仅开发者），逐项记录在 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
**模型权重不在本仓库中**：它是 `Qwen/Qwen3-ASR-1.7B-hf`，上游模型卡声明 `apache-2.0`，包内那份的
`model.safetensors` 与 `tokenizer.json` 已按哈希核对到上游同一修订（见 `THIRD_PARTY_NOTICES.md`）。

完整发行包（GUI + 转录运行时 + 权重 + FFmpeg）另外随包带上三份材料：
`asr-runtime/LICENSE-Apache-2.0.txt`（tokenizers 的 wheel 自己不带许可原文）、
`models/Qwen3-ASR-1.7B-hf/LICENSE`（权重上游仓库也没有许可文件，只有模型卡上那一个字段），以及
`THIRD_PARTY_NOTICES.md` 里就包内 FFmpeg 二进制作出的 GPL-3 §6b 书面要约。从源码运行不涉及这些：
那条路线的 FFmpeg 来自你自己的 `PATH`。

## Roadmap（只有真实计划）

1. 把上面"未实测"清单逐条做实机验证，并把结论写回 `docs/USAGE.md`（优先：Cookie 原画路线、GPU 转录、
   Premiere 真实导入、外部回放导入）。
2. 关键词/事件触发选段（目前完全没开始，也没有任何实现）。
3. 逐句字幕与更细的时间对齐（需要先解决对齐依据）。

任何一项完成后才会进 `CHANGELOG.md`。
