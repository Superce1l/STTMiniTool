## v2.5.4 — 自选外部 GGUF 模型 + 加载失败显式报错

本版两件事：模型页新增**「自定义外部 GGUF」**——主模型 GGUF 与时间轴对齐器随心配，模型作者
不必等目录收录即可测试新微调／合并版／新量化档（issue #12）；模型**加载失败不再静默换引擎**，
原因直接显示在界面上，证书被拒的下载可「仅此一次」继续（issue #13）。识别、字幕、队列的行为不变。

### 🧩 自选外部 GGUF（issue #12）

「模型」页的模型下拉多了一项**「自定义外部 GGUF (CRISPASR)」**，选中后出现面板：

| 面板项 | 说明 |
|--------|------|
| **主模型 GGUF** | 任意路径的 `.gguf`；「浏览…」走原生文件对话框，也可直接粘贴路径 |
| **模型架构** | 对应 `crispasr --backend`：`qwen3-1.7b` / `qwen3` / `cohere_v2` / `firered-asr`；「自动」按文件名推断（`qwen3`／`cohere`／`firered` 关键字），推不出就要求手选 |
| **时间轴对齐器** | **默认**＝目录里的 qwen3 ForcedAligner（缺则自动下载，精度档沿用设置页）；**自选**＝任意对齐器 GGUF；**不使用**＝只用模型自带时间戳 |

点「套用自选模型」后，再点「下载并加载模型」即热切换。文件**原位加载**——不下载、不拷贝、
不改名，CrispASR 核心与加速版本照旧复用。

要知道的几件事：

- **架构受限于 CrispASR**：只跑得上表四种架构或其微调版（Whisper 系与 FireRedASR2-LLM 不支持）；
  架构选错要到**开始转录时**才由核心报错（界面转述核心输出），换对架构重新加载即可。
- **对齐器兼容性由使用者把关**：qwen3 ForcedAligner 的类别表按**简体**输出建立，微调模型若原生
  输出繁体等文字（如 TEA-ASR），请选「不使用」，否则字级时间轴会出私用区乱码；「自选」对齐器会
  无视文件名上的兼容性判断，强制挂上。
- **FireRedASR2-AED 不能关对齐器**（它原生不输出 token 时间戳），套用时直接报错；标点仍自动配
  FireRedPunc。
- **换文件＝换模型**：主模型路径、架构、对齐器任一改动都算新身份，需要重新「下载并加载模型」。
  系统自检会多出「自选外部 GGUF」「自选时间轴对齐器」两行；外部文件缺了是**红灯**（不会自动
  下载），「缺哪些文件」明细直接给出路径。
- **中文路径**：模型落在含中文的目录且卷上没有 8.3 短名时，程序会为其建一个纯 ASCII 别名
  （目录联接／硬链接，放在纯 ASCII 临时目录下，退出即清）再交给 crispasr，原文件不动。
- **命令行**同样可用（只影响这一次执行）：
  `STTMiniTool.exe transcribe a.wav --gguf D:\m\my-ft-q8_0.gguf --backend qwen3-1.7b --aligner D:\m\aligner.gguf`
  （`--aligner off`＝不挂；留空＝默认对齐器；`--backend` 留空＝按文件名推断）。

### 🚨 加载失败显式报错（issue #13）

此前 CrispASR 加速器 zip 因证书不受信任被拒后，加载的兜底会改下 1.2–4.3 GB 的 OpenVINO 模型，
退回成功又被当成「模型已就绪」——失败原因只在日志里。现在：

- **下载阶段失败只报错**：不换引擎、不改下另一套模型（下载调用统一包成带文件标签的
  `ModelDownloadError`）。
- **引擎本身起不来**：有旧引擎退回旧引擎；没有旧引擎时仅当 OpenVINO 模型已在本地才退回 CPU 核心，
  否则报错并说明「那需要下载另一套模型」。
- **原因留在模型页**：琥珀横幅写完整原因，离开再回来原样重放；状态点悬停带「上次加载失败」；
  加载成功但有退路（如对齐器没下到、改用后端自带时间轴）同样留在模型页说明。
- **证书被拒 →「仅此一次：不验证证书继续下载」**：只对这一趟加载生效、不写设置、留日志；
  旁边给「打开设置」。
- **版本查询**：查询失败得来的版本缓存可作废重查（显式加载按 5 分钟节流，「仅此一次」或打开
  开关时立即重查）；界面提示「未能查到最新版本」。保底版本 0.8.33 → 0.8.60（0.8.58 起才有
  FireRedASR2 后端）。
- 退回 CPU 核心后，状态点报的是 OpenVINO 的标签（旧实现报成设置里选的 CrispASR）。

### 🔧 其它

- CI 的单元测试改为只在 Windows 上跑（去掉 Ubuntu 矩阵）；版本重试用例改用相对时间——
  刚开机的 Windows runner 上 `time.monotonic()` 可能还不到节流窗口。

### 🧪 测试

- 全套 431 例（1 例因本机卷未启用 8.3 短名而跳过）：新增 `tests/test_load_fallback.py`、
  `tests/test_custom_model.py`（含「目录模型仍各自解析到量化档文件」的回归）与
  `/api/custom-model`、`/api/browse-file`、`/api/load` 端点用例。
- `ruff check .`、`mypy` 通过。

### 验证范围

- 本机 431 例单测、ruff、mypy 全过。
- 自选外部 GGUF（GTX 1660 SUPER / CUDA 13 / 核心 0.8.58，源码版命令行）：把 Qwen3-ASR-1.7B Q4
  复制成文件名推不出架构的 `my-finetune-v2.gguf`，`--gguf … --backend qwen3-1.7b --aligner
  <自选对齐器>` 转一段 TTS 语音——文字逐字正确、字级时间戳完整；`--aligner off` 同样成功
  （只有段级时间轴）；不给 `--backend` 退出码 2 并说明「无法按文件名推断模型架构」。
- 模型页面板在无头 Edge 里对真实后端走完整流程（选目录项 → 填路径 → 指向不存在的文件时
  报「找不到主模型文件」→ 套用 → 系统自检出现「自选外部 GGUF」「自选时间轴对齐器」两行 →
  切回目录模型时面板收起 → 切换英文界面），无 JS 异常。
- PyInstaller 冻结包（`build_webview.bat`，onedir 176.9 MB / onefile 173.8 MB；隔离目录运行，
  不碰开发目录的设置与模型；包由 `014b998` 的代码构建，其后的提交只改测试与文档）：
  - 命令行：onedir 与 onefile 的 `--version` 均报 2.5.4；onedir `status --json` 正常（1.9 秒，
    模型下拉含「自定义外部 GGUF」目录项）；
  - **真实转录**（onedir 与 onefile 各一遍，GTX 1660 SUPER / CUDA 13）：主模型放在**含中文的
    目录**里（`外部模型\my-finetune-v2.gguf`，Qwen3-ASR-1.7B Q4 复制成文件名推不出架构的名字），
    `--gguf … --backend qwen3-1.7b --aligner <自选对齐器>`——两包都逐字正确、字级时间戳完整
    （SRT 落盘、`ok: true`）；中文路径经纯 ASCII 别名（`%TEMP%\stt_alias\` 下的目录联接）交给
    crispasr；
  - onedir 那一遍顺带走了核心升级：本地核心 0.8.58、上游最新 0.8.61 → 加载时经新的下载善后
    自动下载并替换（约 7.6 MB/s，下载 + 加载 + 转录全程 70.6 秒），`crispasr_build.json` 记为
    0.8.61；onefile 复用这份核心，9.3 秒（含解压）完成转录；
  - onefile 的 `_MEI` 解压目录已清理；两包跑完无残留 `STTMiniTool.exe` / `crispasr.exe`；程序
    目录只多出 `logs\`、`subtitles\`、`queue-archive\`（onefile 另有 `settings.json`）。
- **未实测**：冻结包的图形界面（窗口实例未启动；面板在源码版 + 无头 Edge 里验过，冻结包内
  的界面资源与源码版一致）；Cohere／FireRed 架构的自选文件做真实推理；原生输出繁体的真实
  微调模型（对齐器「不使用」只用 TTS 样本验过）；Vulkan／CPU 核心上的自选模型；真实证书被
  劫持的网络（「仅此一次」只在单测与模拟里验过）；Windows 11。

### 校验

| 文件 | 大小 | SHA256 |
|------|------|--------|
| `STTMiniTool-v2.5.4-windows.zip`（onedir） | 176.9 MB | `A06EDD84DDBAC034FB1140616AE703434C458CCB709EAB4913024BBA9B19598B` |
| `STTMiniTool-v2.5.4-onefile-windows.zip`（onefile） | 173.8 MB | `792D993FD38CE9498B1D7D3701DB760C9CF983A76560886CBEA1AAD5E9E0E5D3` |

### 升级说明

- onedir 覆盖安装即可；onefile 解压替换 exe。`settings.json`、模型、队列归档沿用，无需迁移。
- 自选外部 GGUF 的三项设置（`crisp_custom_model` / `crisp_custom_backend` /
  `crisp_custom_aligner`）是新键；不选它时行为与 2.5.3 一致。
