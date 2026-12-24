# STTMiniTool（语音识别小工具）

本地语音识别字幕生成工具 —— **数据不离开你的电脑**。以 Qwen3-ASR / Cohere Transcribe / FireRedASR2 为核心，
音频、视频、麦克风录音都能转成 SRT 字幕。**WebView 界面**（原生 WebView2 窗口），
支持纯 CPU（OpenVINO INT8）与 GPU 加速（CrispASR：CUDA / Vulkan，NVIDIA / AMD / Intel）。

> **上游项目**：本仓库是 [dseditor/QwenASRMiniTool](https://github.com/dseditor/QwenASRMiniTool)
> 的本地改进分支（fork 起点 v2.0.0）。上游的繁体中文界面、批量识别、端点服务等内容在本分支中
> 已按需移除或替换。本仓库地址：https://github.com/Superce1l/STTMiniTool
>
> 当前版本 **v2.5.4** · [下载最新版](https://github.com/Superce1l/STTMiniTool/releases/latest) · [版本历史](#版本历史)

---

## 界面预览

窗口顶栏由界面自绘（空白处拖动、双击最大化，右侧最小化 / 最大化 / 关闭），深浅主题下都没有系统标题栏；
应用图标与顶栏品牌标记是同一几何。

**音频转字幕** —— 拖入音频（或视频），设置语言、说话者分离、时间轴对齐即可开始：

<p align="center">
  <img src="readme/audio-tab.png" width="720" alt="音频转字幕界面">
</p>

**识别结果**（实机截图）—— 真实波形、播放头与分段刻度钉在顶部；下方为逐行台账，说话者以色条与标签区分，点行即选中区间、悬停出「编辑 / 拆分」：

<p align="center">
  <img src="readme/audio-result.png" width="720" alt="识别结果：真实波形、分段刻度与逐行字幕台账">
</p>

**录制转换**（含实时出字延迟提示）与 **模型与设备**（系统自检 / 设备 / 推理引擎）：

<p align="center">
  <img src="readme/record-tab.png" width="48%" alt="录制转换界面（含实时延迟提示）">
  <img src="readme/models-tab.png" width="48%" alt="模型与设备：系统自检、设备检测、推理引擎选择">
</p>

**模型选择与推理加速版本** 与 **设置**：

<p align="center">
  <img src="readme/accel-tab.png" width="48%" alt="模型选择与推理加速版本（CUDA / Vulkan / CPU，按显卡给出推荐）">
  <img src="readme/settings-tab.png" width="48%" alt="设置界面">
</p>

---

## 主要特色

- 🎧 **音频 / 视频 → SRT 字幕**：MP3・WAV・FLAC・M4A・OGG 等音频，及 MP4・MKV・MOV 等视频（自动用 ffmpeg 抽音轨）
- 🎙️ **麦克风录制转换**：检测说话停顿自动分段识别（非逐字流式），可实时存档；CrispASR 录音期间走**常驻识别**（模型只加载一次）
- 🌊 **真实波形 + 播放头 + 分段标注**：点字幕行即选中该句区间，播放键**循环播放**当前片段（点波形移动播放头）；结果可逐行校对、**拆分**（光标处一分为二）与**合并**（相邻同说话者多段）
- 🎤 **卡拉OK逐字模式**：字级时间轴贯通，播放时逐字高亮歌词
- 🌏 **多语言识别**：中文、日文、英文等常用语言，可自动检测或锁定语言
- 🇯🇵 **日语强化**：内置 **Qwen3-ASR-1.7B 日语动漫**特化模型；日语输出保留原生汉字
- 🌐 **Cohere Transcribe 2**：2.15B／0.45B Nano 两档（Q4／Q8／F16 可选），14 语＋原生词级时间戳＋自动语言检测；中英混说识别佳（需 CrispASR 0.8.57+，加载时自动升级核心）
- 👥 **说话者分离**：可指定人数，SRT 自动标记「说话者1／2…」；识别结果里点标签可**逐行切换说话者**（可新增说话者手工纠错）或**自定义改名**（导出同步）
- 💬 **识别提示（参考文字）**：贴入歌词、关键字或背景说明，提升识别准确度
- 🧩 **多推理核心 + 热切换**：CrispASR（GPU：CUDA／Vulkan 可选）／OpenVINO（纯 CPU），模型页切换免重启、就地热切换
- 🧪 **自选外部 GGUF**：主模型 GGUF、模型架构、时间轴对齐器三样自选，文件原位加载、不下载——模型作者不必等目录收录即可测试新微调／新量化档；命令行 `--gguf` 同样可用
- 🚨 **加载失败看得见**：下载失败只报错、不静默换引擎去改下另一套模型；原因留在模型页，证书被拒的下载可「仅此一次」继续
- 📜 **运行日志**：转录／加载／下载事件自动记录到 `logs/`，问题可回溯
- ✂️ **长音频切片**：>2 小时自动 FFmpeg 切片转录，切片时长依可用内存自适应，稳定不爆内存
- 🎨 **深浅色主题 + 界面缩放 + 双语界面**（简体／English）
- ✍️ **字幕校对**：撤销/重做（Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z）、搜索替换（大小写不敏感，逐处/全部替换、Enter 循环跳转）、点字幕行选中区间循环播放
- 💾 **多种导出格式**：SRT 字幕／ASS 卡拉OK（字级 `\k` 逐字拍点）／LRC 歌词／VTT／纯文本
- ⏹️ **转录取消**：转换进行中一键取消（立即终止子进程 / 段间生效），不必等跑完；**界面断开／关窗即自动停止**，不会空烧 GPU
- 🛡️ **双开保护**：第二个实例会提示「打开已有窗口／仍要并行／退出」；并行时输出与日志自动隔离，不会互相覆盖
- 🧵 **批量队列**：拖入多个文件即入队、串行执行（空闲自动跑、运行中只排队）；音频页实时显示状态/进度，可取消、查看、清空已完成——**不会顶掉当前正在看的结果**
- ⚡ **大字幕流畅编辑**：>400 段自动窗口化渲染 + 事件委托 + 编辑脏区更新；卡拉OK游标式增量渲染，数千段也不卡
- ⚡ **录音免重复加载**：CrispASR 录音期间常驻 `--server` 复用同一份模型，逐段出字不再付「每段重新上显存」的固定开销（实测 2.35s → 约 0.2s/段）
- ⏱️ **实时延迟可见**：录制页按当前引擎提示每段出字延迟预期（CrispASR 常驻识别约 0.3-0.8 秒/段，CPU 无冷启动）
- 📦 **按需下载**：VAD 与界面随包附带；CrispASR 核心（首次使用自动取**上游最新版**）、各模型／ffmpeg 首次使用时下载

---

## 界面导览

### 音频转字幕

主画面。拖入或选择音频（视频亦可）后：

1. 上方可设置 **语言**（默认自动）、**说话者分离**（可选人数）、**时间轴对齐**（字级时间轴）
2. 可在「**识别提示**」贴入歌词／关键字，或「读入 TXT」加载参考文字
3. 点「**▶ 开始转换**」，进度条实时显示，**转换中可点「取消转换」立即中止**；完成后可「**打开输出文件夹**」或「**保存字幕**」
4. 保存时可选格式：**SRT / ASS 卡拉OK / LRC / VTT / 纯文本**
5. 下方呈现**真实波形 + 播放头 + 分段标注**，点波形、字幕条或区块都能跳播

**批量队列**（拖入文件即入队，串行执行）：

| 行为 | 说明 |
|---|---|
| 拖入 / 多选多个文件 | 直接入队；当前正在看的结果与正在跑的任务**不会被顶掉**（旧版会串台） |
| 空闲 / 运行中 | 空闲自动开跑；运行中只排队，队列面板显示「运行中 1 · 排队 n」 |
| 队列面板 | 每行：序号、文件名、状态（排队/识别中/已暂停/已完成/失败/已取消）、进度条；可**取消**、**查看**结果、**移除**已结束项。音频页只保留队列行的进度条（原先另有一条全局进度条，重复已移除） |
| 取消反馈 | 点「取消」立刻转为「正在取消…」（按钮置灰），实际停下通常 1–3 秒——先给反馈再等引擎收尾 |
| 结果展示 | 新任务完成时若结果区为空则自动展示；否则只标「查看」，不打断你正在校对的结果 |
| 刷新 / 断连 | 自动**暂停**（运行中转「已暂停」、排队保留），回到页面点「**继续**」接着跑 |
| 关窗 / 重启 | **保留**：未完成任务开机后自动恢复为「排队中（已暂停）」；已完成任务连输入音轨一起归档，重启后仍能「查看」与回放 |
| 失败 / 取消 | 行上「**重试**」直接用归档里的输入文件重排一次（不必重新拖入）；归档保留最近 10 条 / 7 天 |
| 调整顺序 | 直接**拖动**「排队中」的行（仅排队态可拖，运行中/已暂停不可） |

> 队列任务的**输入文件会随任务归档**（`queue-archive/`），所以刷新、关窗、重启后再点「查看」仍能播放原音轨；只有单文件超过 300 MB 时只显示字幕与时间轴（避免整档读进内存）。

结果区工具条提供完整校对能力（图中为结果页面）：

| 功能 | 操作 |
|---|---|
| **选中区间循环播放** | 点字幕卡或波形区块 → 选中该句，播放键循环播放片段 |
| **搜索替换** | 工具条搜索框输入即搜，`n/m` 计数 + ↑↓（Enter/Shift+Enter）循环跳转，逐处替换或全部替换 |
| **撤销 / 重做** | 工具条 ↶ ↷ 按钮，或 Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z（拆分、合并、改字、换说话者、重命名、替换均可撤销） |
| **拆分** | 剪刀进入拆分模式 → 点文本放光标 → √ 或 Ctrl+Enter 在光标处一分为二（切点吸附最近字边界） |
| **合并** | 「合并段落」选择模式多选 → 仅允许相邻且同一说话者 |
| **说话者** | 点字幕卡的说话者标签即点即换（含「＋新说话者」「重命名…」） |

> 字幕超过 400 段自动切换**窗口化渲染**（只挂载可视区附近的卡片），数千段列表滚动与编辑依然流畅；卡拉OK逐字高亮为增量更新，长句播放不掉帧。

### 录制转换

切到「**录制**」标签页，选择麦克风后按下中央麦克风钮开始。**系统在检测到说话停顿时才识别**
（句中短暂停顿不会中断），结果逐段出现在下方「实时字幕」。可开「**实时保存**」边录边存，
或录完按「**保存字幕**」。再按一次麦克风钮结束并完成最后一段。

麦克风钮下方会显示**实时出字延迟提示**（依当前引擎动态变化，可点 × 关闭）：

| 当前引擎/模型 | 每段出字延迟 | 说明 |
|---|---|---|
| CrispASR + Qwen3 大模型 | 约 **0.3-0.8 秒** | 录音期间模型常驻、只上显存一次，延迟主要在推理本身 |
| CrispASR + Cohere Transcribe | 约 **0.3-0.8 秒** | 常驻识别（同上）；不支持流式，按段走 HTTP 请求，实测可用 |
| CrispASR + FireRedASR2-AED | 约 **0.3-1.8 秒** | 常驻识别（同上）；自回归解码约 30ms/字，实测 1 秒段 0.34 秒、5 秒段 1.8 秒（GTX 1660 SUPER） |
| OpenVINO（CPU） | **无冷启动延迟** | 进程内推理，适合追求即时出字 |

> 若上游核心不支持 `--server`（旧版）或常驻服务起不来，会自动退回「每段启动一次」
> 的旧路径——结果不变，只是出字延迟回到秒级。

### 模型与设备

切到「**模型**」标签页：

- **系统自检**：逐核心 × 逐能力列出文件就绪状况（绿＝已备、黄＝启用时自动下载、红＝需处理）；
  「共享组件」另列 FFmpeg 与说话者分离模型（两核心共用）
- **检测到的设备**：CPU 与各显卡（含显存大小与可用量）
- **推理引擎二选一**：OpenVINO（纯 CPU，2 种模型）／CrispASR（GPU，14 种目录模型 + 自选外部 GGUF），选择后进入模型下拉
- **选择模型 + 检查明细**：所选模型的就绪状态一目了然——程序检查的模型目录、CrispASR 核心目录、
  缺哪些文件（「明明有模型却说未下载」时的自查依据）
- **自选外部 GGUF**：模型下拉选「自定义外部 GGUF」后出现面板——主模型 GGUF、模型架构（`--backend`）、
  时间轴对齐器三样自选，文件原位加载、不下载不拷贝；点「套用自选模型」后再「下载并加载模型」
  即热切换（详见下文「自选外部 GGUF」）
- **推理加速版本**：检测显卡后推荐 CrispASR 的 CUDA／Vulkan／CPU build，可自行改选（加载时自动下载切换）
  - **NVIDIA → 默认 CUDA**（驱动 ≥580 选 CUDA 13，否则 CUDA 12；自带 runtime，免装 Toolkit）
  - **AMD / Intel → Vulkan**（Windows 无 ROCm/SYCL，Vulkan 即最佳解）
- **「下载并加载模型」按钮**：所选模型/加速器有缺失或版本不符时，点它会一并下载并就地热切换
  （与上方提示条口径一致）；全部就绪后才变为「前往语音转文字」

### 设置

| 设置项 | 说明 |
|--------|------|
| **界面缩放** | 调整文字与控件大小 |
| **输出格式** | 全局默认 SRT 字幕／纯文本 |
| **模型下载位置** | Qwen / Cohere / FireRedASR2 模型的存储目录；留空=程序目录下的ov_models(重启后生效)|
| **HuggingFace 镜像站** | 下载较慢时可改用镜像（如 hf-mirror.com）|
| **FFmpeg 路径** | 处理视频音轨用；留空＝自动检测／需要时下载 |
| **时间轴对齐精度** | 卡拉OK逐字对齐模型（Qwen3-ForcedAligner-0.6B）的量化档：Q4／Q5 默认／Q8／F16；切换后重新「下载并加载模型」生效 |
| **外观主题** | 深色（默认）／浅色／跟随系统 |
| **界面语言** | 简体中文／English |

> VAD 灵敏度与每段最长秒数已自动化（无设置项）：前者在默认阈值未检出人声时
> 自动降灵敏度重试（真静音/纯音乐不重试）；后者依任务决定——开「时间轴对齐」
> 用短段抑制字级漂移，关闭则用模型上限优先吞吐。

---

## 推理核心与模型

本工具「模型驱动核心」—— 在「模型」页选哪颗模型，就自动用对应的推理后端。

### CRISPASR（GPU）— 主力核心

以 [CrispASR](https://github.com/CrispStrobe/CrispASR)（ggml C++ 实现的多后端 runtime）
加速推理。核心（`crispasr.exe` + dll）**不随包附带**：首次使用 GPU 核心时自动下载上游最新 release
（Vulkan／CUDA／CPU 由「推理加速版本」决定），版本始终跟得上上游。

录音实时出字走**常驻服务**：录音开始后在后台起一个 `crispasr --server`（仅绑
127.0.0.1、端口动态分配），模型只上显存一次，每段音频用 `/v1/audio/transcriptions`
请求复用同一份模型；录音结束／切换模型／开始批量转录时自动停止，不会与批量任务
各占一份显存。核心不支持该模式时自动退回逐段启动的旧路径。

| 模型 | 用途 |
|------|------|
| **Qwen3-ASR-1.7B Q4 / Q8 / F16** | 通用高识别率，中文断句佳；F16 为全精度参考档 |
| **Qwen3-ASR-1.7B 日语动漫 Q4 / Q8** | 日语／动漫特化，日文歌词・台词识别明显较佳 |
| **Cohere Transcribe 2 Q4 / Q8 / F16** | 2.15B 多语大模型：14 语＋自动语言检测＋原生词级时间戳，中英混说佳（详见下文） |
| **Cohere Transcribe 2 Nano Q4 / Q8 / F16** | 0.45B 轻量版：同架构同能力，284 MB 起步，显存小／机器弱时首选 |
| **FireRedASR2-AED Q4 / Q8 / F16** | 1.1B Conformer+CTC：普通话／英语／20+ 中文方言与中英混说，Mandarin CER 3.05%；标点靠 FireRedPunc、时间轴靠对齐器（详见下文） |
| **qwen3 ForcedAligner GGUF（Q4 / Q5 / Q8 / F16）** | 字级时间轴对齐（卡拉OK逐字、精准字幕）；存于**模型目录** `ov_models/`，与其它模型同层；精度档在设置页「时间轴对齐精度」选择 |

### Cohere Transcribe 2（`cohere_v2` 后端）

[CohereLabs](https://huggingface.co/CohereLabs) 官方开源（Apache-2.0）的语音识别模型
（conformer 编码器 + LLM 解码器），GGUF 取自 `cstr/cohere-transcribe-2.0[-nano]-GGUF`，
下载带 SHA256 校验。**需 CrispASR 核心 0.8.57+**——核心本来就自动追上游最新 release，
联网加载时即自动升级，无需手动操作。

| 量化档 | Transcribe 2（2.15B） | Transcribe 2 Nano（0.45B） | 说明 |
|--------|----------------------|---------------------------|------|
| Q4     | ~1.25 GB             | ~284 MB                   | 轻量 |
| Q8     | ~2.3 GB              | ~504 MB                   | **推荐**（WER 与 fp32 持平，基本无损） |
| F16    | ~4.3 GB              | ~919 MB                   | 全精度参考档 |

能力与特性：

- **14 种语言**：中、英、日、韩、德、法、西、葡、意、荷、波兰、希腊、越南、阿拉伯，
  内置**自动语言检测**（模型原生 LID，无需外部识别模型）与原生标点；
- **模型原生词级时间戳（10 ms）**：模型自带 timestamp heads，所有量化档中保持
  全精度——词级时间轴不因量化降级；挂 FA 对齐器时仍可按现有链路覆盖；
- **中英混说识别佳**：单段音频里中英文自由切换无需指定语言；
- **按语言过滤**：选择模型不支持的语言（粤语／俄语／泰语等）时自动降级为
  **模型自动检测**，不会让整段转录报错无输出；
- **不支持流式**：录音实时出字按段走常驻服务的 HTTP 请求（与文件转录同一机制），
  实测可用——9 秒音频 CPU 单段约 0.5 秒（≈19× 实时，GTX 1660 SUPER 验证）。

与 Qwen3-ASR 的取舍：Cohere 胜在**多语覆盖广、自动语言检测省心、原生词级时间戳**；
Qwen3-ASR 胜在中文断句与「识别提示（hint）」偏置。两者都在 CrispASR 核心上运行，
可随时热切换对比。

### FireRedASR2-AED（`firered-asr` 后端）

[FireRedTeam](https://huggingface.co/FireRedTeam/FireRedASR2-AED) 开源（Apache-2.0）的
1.1B 模型（Conformer 编码器 + 自回归解码器，即 FireRedASR2S 的 AED 变体），GGUF 取自
[`cstr/firered-asr2-aed-GGUF`](https://huggingface.co/cstr/firered-asr2-aed-GGUF)，下载带 SHA256 校验。
**需 CrispASR 核心 0.8.58+**——核心本来就自动追上游最新 release，联网加载时即自动升级。
CrispASR 只实现了 AED 这一变体；8B 的 FireRedASR2-LLM 不在其中。

| 量化档 | 大小 | 说明 |
|--------|------|------|
| Q4     | ~919 MB            | **推荐**（上游标注最佳体积／精度比，三档实测转写一致） |
| Q8     | ~1.4 GB            | 高精度 |
| F16    | ~2.3 GB            | 全精度参考档 |

能力与特性：

- **普通话／英语／20+ 中文方言与中英混说**：Mandarin 四大公开基准平均 CER 3.05%，
  方言 11.67%（官方评测，优于 Qwen3-ASR-1.7B 的 3.76%／11.85%）；不支持其它语言；
- **语言选择对它无效**：模型自动处理中英混说，界面里选什么语言都一样；
- **字级时间轴靠对齐器**：该后端原生不输出 token 时间戳（0.8.58 实测），本工具强制挂
  Qwen3 ForcedAligner（随模型自动下载，不可关闭），时间轴精度与 Qwen 路径一致；
- **标点靠 FireRedPunc**：模型输出原生无标点，本工具自动下载 FireRedPunc（约 104 MB，
  Q8 档）补回「，。？！」；**英文全大写输出自动还原为常规大小写**（上游以大写英文语料训练）；
- **长音频切片**：模型输入上限 60 秒，本工具显式 `-ck 30 --chunk-overlap 0 --lcs-dedup off`
  ——切点由核心落在窗尾的安静处，接缝不重复不丢字（默认 3 秒重叠 + LCS 去重会在接缝
  留下重复短语，0.8.58 实测 63 秒样本多出 35 个重复 token）；
- **速度**（GTX 1660 SUPER / CUDA）：文件转录约 0.28× 实时（250 秒音频 70 秒），约为
  Qwen3-ASR-1.7B Q4 同机耗时（33 秒）的两倍——编码器的相对位置注意力有一部分留在
  CPU 上算。录音实时出字走常驻 server，1 秒段约 0.34 秒、5 秒段约 1.8 秒；
- **进度按时长估算**：该后端解码期间不输出任何内容（qwen3 每片都会印行），进度条按
  「已用时 ÷ 估算耗时」推进并封顶 95%；「无输出即挂死」的看门狗对它按时长放宽
  （否则 10 分钟以上的音频会被误杀）；
- **无「识别提示」**：CrispASR 的 `--prompt` 只接到 qwen3 等后端，hint 对它无效。

与 Qwen3-ASR 的取舍：FireRedASR2 胜在**中文（尤其方言）识别准确率**、模型小（Q4
不到 1 GB、显存占用低）；Qwen3-ASR 胜在多语覆盖、速度（约快一倍）、原生标点与
「识别提示」偏置。

### 自选外部 GGUF（`custom`，issue #12）

主模型与时间轴对齐器**随心配**：模型作者不必等目录收录，即可用本工具测试新的微调版／
合并版／新量化档。文件**原位加载**（不下载、不拷贝、不改名），CrispASR 核心与加速版本
照旧复用。

| 面板项 | 说明 |
|--------|------|
| **主模型 GGUF** | 任意路径的 `.gguf`；「浏览…」走原生文件对话框，也可直接粘贴路径 |
| **模型架构** | 对应 `crispasr --backend`：`qwen3-1.7b` / `qwen3` / `cohere_v2` / `firered-asr`；「自动」按文件名推断（`qwen3`／`cohere`／`firered` 关键字），推不出就要求手选 |
| **时间轴对齐器** | **默认**＝目录里的 qwen3 ForcedAligner（缺则自动下载，精度档沿用设置页）；**自选**＝任意对齐器 GGUF；**不使用**＝只用模型自带时间戳 |

约束与行为：

- **架构受限于 CrispASR**：只跑得上表四种架构或其微调版（Whisper 系与 FireRedASR2-LLM 不支持）；
  架构选错要到**开始转录时**才由核心报错（工具转述核心输出），换对架构重新加载即可。
- **对齐器兼容性由使用者把关**：qwen3 ForcedAligner 的类别表按**简体**输出建立，微调模型若原生
  输出繁体等文字（如 TEA-ASR），请选「不使用」，否则字级时间轴会出私用区乱码；「自选」对齐器
  会无视文件名上的兼容性判断，强制挂上。
- **FireRedASR2-AED 不能关对齐器**（它原生不输出 token 时间戳），套用时直接报错；标点仍自动配
  FireRedPunc。
- **换文件＝换模型**：主模型路径、架构、对齐器任一改动都算新身份，需重新「下载并加载模型」；
  系统自检会多出「自选外部 GGUF」「自选时间轴对齐器」两行，外部文件缺了是**红灯**（不会自动下载）。
- **中文路径**：模型落在含中文的目录且卷上没有 8.3 短名时，工具会为其建一个纯 ASCII 别名
  （目录联接／硬链接，临时目录下、退出即清）再交给 crispasr，原文件不动。
- **命令行**同样可用（只影响这一次执行）：
  `STTMiniTool.exe transcribe a.wav --gguf D:\m\my-ft-q8_0.gguf --backend qwen3-1.7b --aligner D:\m\aligner.gguf`
  （`--aligner off`＝不挂；留空＝默认对齐器；`--backend` 留空＝按文件名推断）。

### Qwen · OpenVINO（纯 CPU）

免显卡、免驱动，纯 CPU 即可执行。**0.6B**（轻量，开箱即用）与 **1.7B INT8 KV-Cache**（更准，按需下载）。

---

## 命令行模式（给 Agent／脚本）

`STTMiniTool.exe` **带子命令执行时是无头 CLI**：不开窗口、执行完即退出。
不带子命令则照旧开图形界面。

```bash
STTMiniTool.exe status --json                  # 核心／模型／加速版本状态
STTMiniTool.exe profiles --json                # 可用模型（含硬件判断）
STTMiniTool.exe transcribe audio.mp3 --json    # 转录 → 干净 JSON
STTMiniTool.exe apply fixed.json --base work.json -o final.srt
```

常用选项：`-l Chinese`（指定语言）、`--profile zh|ja`（依用途换模型，
**只影响这次执行**）、`--hint "人名、术语"`、`--diarize [--speakers N]`、
`-o out.srt -f srt|txt|json|ass|vtt`（ass 有字级数据时自动带 `\k` 卡拉OK）、
`--gguf 主模型.gguf [--backend 架构] [--aligner 对齐器.gguf|off]`（自选外部 GGUF，见上文）。
退出码 `0` 成功／`1` 转录失败／`2` 参数错误。输入文件**全部不存在**时直接回 `2`，
不建后端、不加载模型；部分不存在时其余照常转录，回 `1`。

---

## 版本历史

当前版本 **v2.5.4**（[发行说明](docs/release-notes-v2.5.4.md) ·
[GitHub Release](https://github.com/Superce1l/STTMiniTool/releases/tag/v2.5.4)）：
自选外部 GGUF 模型 + 加载失败显式报错。

- 🧩 **自选外部 GGUF（issue #12）**：模型页新增「自定义外部 GGUF」——主模型 GGUF、模型架构
  （`crispasr --backend`）、时间轴对齐器（默认／自选／不使用）三样自选，文件原位加载、不下载
  不拷贝；架构须是 CrispASR 已支持的 Qwen3-ASR / Cohere Transcribe 2 / FireRedASR2-AED 或其
  微调版；换文件即换模型，系统自检多出「自选外部 GGUF」「自选时间轴对齐器」两行；命令行
  `transcribe --gguf <主模型> [--backend 架构] [--aligner 对齐器.gguf|off]`；
- 🚨 **加载失败显式报错（issue #13）**：下载失败只报错、不再静默换引擎去改下另一套模型；引擎
  起不来时有旧引擎退回旧引擎，否则仅当 OpenVINO 模型已在本地才退回 CPU 核心；原因留在模型页，
  证书被拒的下载可「仅此一次：不验证证书继续下载」；查询失败得来的 CrispASR 版本缓存可作废
  重查，保底版本 0.8.33 → 0.8.60；
- 🛠 **非 ASCII 路径**：8.3 短名取不到时，exe／模型／对齐器改走纯 ASCII 别名（目录联接／硬链接，
  临时目录下、退出即清）再交给 crispasr——含中文目录里的自选模型此前只能报「找不到文件」；
- 🔧 **CI**：单元测试改为只在 Windows 上跑；
- 🧪 **测试** 全套 431 例；源码版自选模型真实转录（外部文件 + 自选对齐器 / 对齐器 off）、模型页
  面板无头 Edge 全流程、冻结包 onedir / onefile 以自选模型（主模型放含中文的目录）真实转录
  均已实测（范围与未测项见发行说明）。

更早的版本见 [GitHub Releases](https://github.com/Superce1l/STTMiniTool/releases)
与 `docs/` 下各版的 `release-notes-*.md`。

---

## 项目结构

```
app_webview.py          # 唯一入口：原生 WebView2 窗口（去系统标题栏、程序图标、最大化不盖任务栏）+ 本机 HTTP server（关闭确认/屏幕适配）
webview_server.py       # 本机 stdlib HTTP server（serve webview/ + /api，SSE 推送，请求校验）
webview_backend.py      # WebView 后端逻辑（模型目录、热切换加载、设置、历史、队列协调、窗口动作）
webview/                # 前端（HTML / CSS / ESM，i18n：简中 / English，宽度自适应）
  index.html            #   bridge.js / i18n.js 经典脚本 + <script type="module" src="js/main.js">
  js/main.js            #   ESM 入口：import 编排（state → util → views → appCore）+ boot()
  js/state.js           #   跨视图共享可变状态容器（curSegs / speakerNames / REC / 搜索 / 合并…）
  js/util.js            #   纯工具（DOM 简写 / 字幕时间格式 / 撤销栈 / 虚拟窗口 / 卡拉OK游标）
  js/appCore.js         #   应用核心：音频页、字幕编辑与渲染、波形、录制、设置、历史
  js/windowControls.js  #   自绘标题栏：顶栏拖动 / 双击最大化 / 最小化·最大化·关闭按钮（仅原生窗口）
  js/views/modelView.js #   模型页视图（自检 / 引擎与模型选择 / 加速版本 / 加载协调）
  js/bridge.js          #   QwenAPI 桥（web 回溯 HTTP+SSE / mock 展示模式；含请求超时）
  js/i18n.js            #   双语词典与 data-i18n 应用
  css/fonts.css         #   界面字体样式表（由 scripts/fetch_fonts.py 生成，勿手改）
  fonts/                #   内置字体 woff2（Space Grotesk / Noto Sans SC / Space Mono）+ OFL 许可文本
app.py                  # ASR 引擎层（OpenVINO ASREngine / VAD / 常量），无 GUI
crisp_engine.py         # CrispASR（CUDA / Vulkan）推理引擎：Qwen3 / Cohere / FireRedASR2 GGUF
applog.py               # 运行日志（转录/加载/下载事件 → logs/app-年月.log；并行实例按 PID 分文件）
instance_lock.py        # 跨进程锁与单实例守卫（msvcrt/flock；state 落 %LOCALAPPDATA%）
chatllm_engine.py       # ASR 输出诊断辅助（VAD 诊断／退化输出检测，原 chatllm 后端）
subtitle_lines.py       # 全引擎共享字幕分行（字级时间轴 → 字幕行）+ SRT/ASS/VTT/TXT 写出
engine_types.py         # 引擎共享结果类型与常数（SAMPLE_RATE/VAD 阈值/FA 文件名/子进程样板）
settings_store.py       # settings.json 单点读写（锁 + 原子替换 + mtime 缓存）
slicing.py              # 长音频切片纯函数层（切片计划/合并去重/SRT 解析/跨片说话者匹配/指派）
model_catalog.py        # 模型目录元数据（引擎→模型→settings patch；含「自定义外部 GGUF」目录项；CLI --profile 同源）
transcription_service.py# 转录编排 mixin（WebBackend 继承：单片/切片/ffmpeg 就绪）
transcription_queue.py  # 转录队列（单 worker FIFO；暂停/恢复、进度、结果；事件经 SSE 推送）
tests/                  # 单元测试 431 例（unittest；python -m unittest discover -s tests）
fa_aligner.py           # ForcedAligner 字级时间轴（OpenVINO 卡拉OK逐字用，调 chatllm main.exe）
diarize.py              # 说话者分离引擎（外部 ONNX，不依赖 torch）
audio_io.py             # 音频读取（16k mono，零 librosa/numba）
processor_numpy.py      # 纯 numpy Mel / BPE 处理器
downloader.py           # 模型检查与按需下载（SHA256 清单校验 / TLS 可信主机名单 / TOFU pin / HF 镜像）
ffmpeg_utils.py         # ffmpeg 检测与音轨提取
cli_mode.py             # 无头 CLI（transcribe / apply / status / profiles）
proc_guard.py           # Windows Job Object：主进程退出连带终止子进程
version.py              # 版本单一事实来源
build_webview.bat       # PyInstaller 双格式打包（onedir + onefile，各自出发行 zip；不同捆 CrispASR）
motw_unblock.py         # 启动自清 Mark-of-the-Web（onedir 发行版必需）
assets/make_icon.py     # 图标生成（纯 Pillow：assets/icon.ico / icon.png 与 webview/favicon.*，品牌四竖条）
scripts/fetch_fonts.py  # 取界面字体到本地（webview/fonts/ + css/fonts.css；需联网，仅标准库）
pyproject.toml          # ruff / mypy 工具链配置（CI 分级门禁）
requirements-lock.txt   # 依赖锁定版本（可复现构建）
.github/workflows/ci.yml# CI：unittest（Windows）/ ruff / mypy
docs/                   # 发行说明等文档
```


---

## 安装与运行

### 源码执行

```bash
git clone https://github.com/Superce1l/STTMiniTool.git
cd STTMiniTool
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt        # 或 requirements-lock.txt（精确锁定版本，CI 同款）
python app_webview.py          # 启动 WebView 界面
```

运行测试（431 例，无需模型即可跑绝大部分）：

```bash
python -m unittest discover -s tests
```

### 打包 EXE

```bash
build_webview.bat              # 一次产出两种包：
                               #   dist2\STTMiniTool\STTMiniTool.exe + _internal\   (onedir)
                               #   dist2\onefile\STTMiniTool.exe                    (onefile)
                               # 与两个发行 zip：
                               #   dist2\STTMiniTool-v版本-windows.zip          (onedir)
                               #   dist2\STTMiniTool-v版本-onefile-windows.zip  (onefile)
```

| 发行格式 | 内容 | 适合 |
|----------|------|------|
| **onedir**（推荐） | `STTMiniTool\` 文件夹：EXE + `_internal\` | 零解压、启动快、不占 C 盘临时目录（默认选它） |
| **onefile** | 单个 `STTMiniTool.exe` | 想要一个文件带走；每次启动会把运行时解压到 `%TEMP%\_MEIxxxx`，首次启动较慢、需 C 盘余量 |

> ⚠️ 安装路径请使用**全英文**（例如 `C:\STTMiniTool`），含中文字符可能无法正常运行。
>
> 📦 两种包都**不同捆 CrispASR 核心**：首次使用 GPU 核心时自动下载上游最新版到 `crispasr/`（由使用者在模型页选定加速版本，Vulkan／CUDA／CPU）。模型与 ffmpeg 同样按需下载到模型目录。
>
> 首次运行若 SmartScreen 提示，点「更多信息 → 仍要运行」即可——程序启动时会自动解除锁定（清掉解压带来的 MOTW 标记），之后直接双击运行。

---

## 系统需求

| 项目 | CPU 模式（OpenVINO）| GPU 模式（CrispASR / CUDA·Vulkan）|
|------|--------------------|----------------------------------|
| 操作系统 | Windows 10 / 11（64-bit）| Windows 10 / 11（64-bit）|
| RAM | 6 GB（峰值约 4.8 GB）| 8 GB 以上 |
| 硬盘 | 2 GB（0.6B 约 1.2 GB）| 依模型：Qwen3-ASR-1.7B F16 约 4.4 GB |
| GPU | 不需要 | NVIDIA（CUDA 13 需驱动 ≥580）或 Vulkan 1.2+（NVIDIA / AMD / Intel）|
| WebView2 | Windows 11 内建；Windows 10 需安装 Edge WebView2 Runtime | 同左 |

---

## 模型来源

| 项目 | 链接 |
|------|------|
| Qwen3-ASR-1.7B GGUF（CrispASR）| [cstr/qwen3-asr-1.7b-GGUF](https://huggingface.co/cstr/qwen3-asr-1.7b-GGUF) |
| **Qwen3-ASR-1.7B 日语动漫 GGUF** | [cstr/qwen3-asr-1.7b-ja-anime-GGUF](https://huggingface.co/cstr/qwen3-asr-1.7b-ja-anime-GGUF) |
| **Cohere Transcribe 2 GGUF（CrispASR）** | [cstr/cohere-transcribe-2.0-GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF)（Q4 / Q8 / F16） |
| **Cohere Transcribe 2 Nano GGUF（CrispASR）** | [cstr/cohere-transcribe-2.0-nano-GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF)（Q4 / Q8 / F16） |
| **Cohere Transcribe 2 原始模型** | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) ／ [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)（Apache-2.0） |
| **FireRedASR2-AED GGUF（CrispASR）** | [cstr/firered-asr2-aed-GGUF](https://huggingface.co/cstr/firered-asr2-aed-GGUF)（Q4 / Q8 / F16） |
| **FireRedASR2-AED 原始模型** | [FireRedTeam/FireRedASR2-AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED)（Apache-2.0，[FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S)） |
| FireRedPunc GGUF（FireRedASR2 标点恢复） | [cstr/fireredpunc-GGUF](https://huggingface.co/cstr/fireredpunc-GGUF)（Q8） |
| qwen3 ForcedAligner GGUF（存**模型目录** `ov_models/`）| [cstr/qwen3-forced-aligner-0.6b-GGUF](https://huggingface.co/cstr/qwen3-forced-aligner-0.6b-GGUF) |
| 0.6B OpenVINO INT8 | [dseditor](https://huggingface.co/dseditor/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO) ／ [Echo9Zulu](https://huggingface.co/Echo9Zulu/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO) |
| 1.7B OpenVINO INT8 KV-Cache | [dseditor/Qwen3-ASR-1.7B-INT8_OpenVINO](https://huggingface.co/dseditor/Qwen3-ASR-1.7B-INT8_OpenVINO) |
| 原始 PyTorch 模型 | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) ／ [1.7B](https://huggingface.co/Qwen3-ASR-1.7B) |
| VAD 模型 | [snakers4/silero-vad v4.0](https://github.com/snakers4/silero-vad) |
| 说话者分离模型 | [altunenes/speaker-diarization-community-1-onnx](https://huggingface.co/altunenes/speaker-diarization-community-1-onnx) |

---

## 授权与致谢

本分支基于 [dseditor/QwenASRMiniTool](https://github.com/dseditor/QwenASRMiniTool)
（MIT 授权）修改而成，原项目的设计与实现是本分支的基础。本项目代码继续以 **MIT** 授权释出。
模型权重与第三方预编译二进制依各自来源的授权条款。

---

## 相关链接
[Linux.do](https://linux.do/): 连接开发者与 AI 爱好者的社区。
