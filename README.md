# STTMiniTool（语音识别小工具）

本地语音识别字幕生成工具 —— **数据不离开你的电脑**。以 Qwen3-ASR / Cohere Transcribe / FireRedASR2 为核心，
音频、视频、麦克风录音都能转成 SRT 字幕。**WebView 界面**（原生 WebView2 窗口），
支持纯 CPU（OpenVINO INT8）与 GPU 加速（CrispASR：CUDA / Vulkan，NVIDIA / AMD / Intel）。

> **上游项目**：本仓库是 [dseditor/QwenASRMiniTool](https://github.com/dseditor/QwenASRMiniTool)
> 的本地改进分支（fork 起点 v2.0.0）。上游的繁体中文界面、批量识别、端点服务等内容在本分支中
> 已按需移除或替换。本仓库地址：https://github.com/Superce1l/STTMiniTool
>
> 当前版本 **v2.5.2** · [下载最新版](https://github.com/Superce1l/STTMiniTool/releases/latest) · [版本历史](#版本历史)

---

## 界面预览

**音频转字幕** —— 拖入音频（或视频），设置语言、说话者分离、时间轴对齐即可开始：

<p align="center">
  <img src="readme/audio-tab.png" width="720" alt="音频转字幕界面">
</p>

**录制转换**（含实时出字延迟提示）与 **模型与设备**（系统自检 / 设备 / 推理引擎）：

<p align="center">
  <img src="readme/record-tab.png" width="48%" alt="录制转换界面（含实时延迟提示）">
  <img src="readme/models-tab.png" width="48%" alt="模型与设备：系统自检、设备检测、推理引擎选择">
</p>

**模型选择与推理加速版本** 与 **设置**：

<p align="center">
  <img src="readme/accel-tab.png" width="48%" alt="模型选择、检查明细与推理加速版本（CUDA/Vulkan/CPU）">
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
- **推理引擎二选一**：OpenVINO（纯 CPU，2 种模型）／CrispASR（GPU，14 种模型），选择后进入模型下拉
- **选择模型 + 检查明细**：所选模型的就绪状态一目了然——程序检查的模型目录、CrispASR 核心目录、
  缺哪些文件（「明明有模型却说未下载」时的自查依据）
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
| **外观主题** | 浅色／深色／跟随系统 |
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
`-o out.srt -f srt|txt|json|ass|vtt`（ass 有字级数据时自动带 `\k` 卡拉OK）。
退出码 `0` 成功／`1` 转录失败／`2` 参数错误。输入文件**全部不存在**时直接回 `2`，
不建后端、不加载模型；部分不存在时其余照常转录，回 `1`。

---

## 版本历史

- **v2.5.2（当前）**：新增 FireRedASR2-AED + 移除 OpenAI Whisper 系列
  （详见 [发行说明](docs/release-notes-v2.5.2.md)）——
  - 🆕 **FireRedASR2-AED**（CrispASR 核心的新模型，Q4／Q8／F16）：普通话／英语／
    20+ 中文方言与中英混说，Mandarin CER 3.05%（官方评测优于 Qwen3-ASR-1.7B）；
    字级时间轴靠对齐器、标点靠 FireRedPunc，二者随模型自动下载；英文全大写输出
    自动还原大小写；速度约为 Qwen3-ASR 的一半（250 秒音频 70 秒 vs 33 秒）；
  - 🗑️ **移除 OpenAI Whisper 系列**：停在 Whisper 的设置启动时自动改选
    Qwen3-ASR-1.7B（量化沿用，没有则 Q4）；CLI `--profile whisper` 去掉；
  - ⏱️ **长音频不再被看门狗误杀**：FireRedASR2 解码期间不输出任何内容，原先
    「180 秒无输出即挂死」会终止约 10 分钟以上的转录——上限改为按时长放宽，
    进度条改按时长估算（740 秒音频实测 197 秒跑完）；
  - 🧪 341 → 361 例。
- **v2.5.1**：全量代码审查修复 + 界面字体随程序内置 + 实机测试后的修复
  （详见 [发行说明](docs/release-notes-v2.5.1.md)）——
  - 🔒 **下载**：未下完的只落 `.part`，长度与哈希都通过才成为正式文件（残档不再被
    当成「已下载」）；证书验证失败时**没有哈希保护的下载不再自动降级**——设置页
    新增「允许证书不受信任时继续下载」（默认关）；
  - 📤 **上传**：上传中途断开明确报错（此前写了前半段的文件被当成完整上传，拿到
    「只到一半」的字幕）；文件名含分号不再被截断；超限／被拒时能收到错误提示而
    不是网络错误；音轨拖到接近末尾不再跳回开头；
  - ⏱️ **不再卡死**：ffmpeg 抽音轨／切片／转码加 30 分钟超时；CrispASR **取消立即
    生效**；「找不到音频文件」不再让之后的转录全报「已有识别任务进行中」；队列
    暂停不再空转占满一个核；
  - 🎙️ **录音**：授权弹窗期间连点不再开两路麦克风；「停止后立刻再按开始」不再丢
    收尾段；队列暂停时面板保持可见（有「继续」入口）；实时存档写失败时开关拨回；
    没有麦克风／被占用／设备被拔时提示改为中文说明，不再夹英文原文；
  - 🖥️ **实机测试后的修复**：模型页设备行显示 CPU 真实名称，「使用中」标在实际
    使用的核心上（用 GPU 核心时不再显示 CPU 在干活）；浏览器窗口模式关窗
    （`/api/shutdown`）清掉状态文件、OK 响应不再被截断；独立启动的调试服务器退出后
    不再留下孤儿 `crispasr.exe`；CLI `transcribe` 输入全不存在时不再白等一次模型
    加载；证书开关对读屏软件有名称；
  - 🔤 **字体随程序内置**：不再每次启动连 `fonts.googleapis.com`——被墙／断网时
    首屏秒开、离线可用（SIL OFL 1.1，许可文本随附）；
  - 🐍 **发行版真正进入 UTF-8 模式**：`--python-option "X utf8"`（此前运行时钩子
    设环境变量的时机太晚，发行版一直没生效）；关窗硬退出不再被「没有标准流」
    挡住；
  - 🧪 **测试与 CI**：205 → 336 例，测试不再写进真实运行目录；CI 最小权限、
    ruff／mypy 钉版本、补跑此前被静默跳过的 VAD 用例；`kaldi_native_fbank` 补进
    依赖清单。
- **v2.5.0**：新引擎模型 **Cohere Transcribe 2 系列** + 全精度档——
  - 🌐 **Cohere Transcribe 2（2.15B）/ Nano（0.45B）**：各配 Q4／Q8／F16 三档量化，
    14 语（含中文）＋自动语言检测＋原生标点；**模型原生词级时间戳（10ms）**，与
    卡拉OK逐字链路兼容；需 CrispASR 0.8.57+（加载时自动升级核心）；不支持流式，
    录音实时出字走常驻 server 逐段识别（实测可用）；
  - 🎚️ **全精度 F16 档**：Qwen3-ASR-1.7B（~4.38 GB）与时间轴对齐器
    Qwen3-ForcedAligner-0.6B（~1.84 GB）新增 F16 下载档；设置页新增
    「**时间轴对齐精度**」下拉（Q4／Q5／Q8／F16，此前只是隐藏设置）；
  - 🛠️ **修复**：SHA256 清单同步上游重传的 qwen3-asr q4_k（旧清单会让新下载
    校验失败）；核心 zip 临时档清理遇杀软锁文件不再让安装报错；状态条启动时
    被静态 i18n 属性覆盖回「尚未加载模型」；
  - 🧪 **CI 三门禁恢复全绿**：修 2 例 Linux 独有队列竞态、重复测试类（F811）、
    3 处 mypy 告警；完整性测试补 8 个 URL 覆盖。
- **v2.4.2**：录音实时出字改用**常驻识别**——
  - ⚡ **免重复加载**：录音期间起一个 `crispasr --server`（仅绑 127.0.0.1、端口动态分配），
    模型只上显存一次，逐段出字不再付「每段重新上显存」的固定开销：实测 **2.35s → 0.17-0.23s/段**
    （Whisper Base 温请求）；qwen3 的冷启动只在开录时付一次（预热线程提前付）；
  - 🧠 **显存让位**：开录预热服务、停录后宽限 20 秒（收尾段还要上传），换模型／批量转录前立即停，
    不会与批量任务各占一份显存；
  - 🧹 **不再产垃圾**：实时分段不再往 `subtitles/` 每段落一个字幕文件（时间轴由录音时钟给出）；
  - 🔁 **自动回退**：核心不带 `--server` 时退回逐段启动，结果不变、只是慢；
  - 🗑️ **文档清理**：删除失效的 `requirements-gpu.txt` 与上游 feature request 草稿
    （后者「上游无 server 模式」的前提经 0.8.54 实测证伪）；
  - 🧪 新增 22 例实时分段回归。
- **v2.4.1**：断行与等待提示（对齐上游 2.0.1 / 2.1.0 的同类修正）——
  - ✍️ **中英混排**：不再逐字加空格，「我们 play golf 吧」→「我们play golf吧」；
  - 🇰🇷 **韩文**：保留词间空格（拼行/按词计数/孤儿行/纯文字行间拼接），Whisper 挂 `-sow` 按词切段；
  - ⏸️ **长静音**：≥2 秒的字间停顿一律断行，字幕不再横跨静音；
  - 🇯🇵 **日文长句**：无标点时在助词后换行（仅含假名的行），不再词中硬切；
  - ⏱️ **等待计时**：运行中任务与模型加载显示「已等待 N 秒/分」。
- **v2.4.0**：发行整理（issue #7）——
  - 📁 **对齐器归位**：qwen3 ForcedAligner GGUF（q5 约 643 MB）改存**模型目录**（默认 `ov_models/`），
    与 Whisper／Qwen3-ASR 等模型同层，不再写进 `crispasr/` 核心目录（换加速版本／升版会清该目录的
    exe/dll，「卸载重装保留配置」也容易把这个大档误删）。旧位置已下载的档仍**照用不重下**；
  - 🧲 **核心不同捆**：CrispASR 核心（crispasr.exe + dll）不再随包附带，首次使用（选 GPU 核心并
    加载模型）时自动下载**上游最新 release** 的对应加速版本——同捆 0.8.53、上游已 0.8.54 一联网就
    判「版本不符 → 重新下载」的问题不再存在；
  - 📦 **双格式发行**：一次构建同时产出 **onedir**（EXE + `_internal/`，零解压、启动快、不留临时
    垃圾）与 **onefile**（单一 EXE，每次启动解压到 `%TEMP%`）两个 zip，用户按需自选；
  - 🧵 **转录队列 + 展示不再被顶替**：转录改走任务队列——拖入文件只入队，不再替换/清除当前展示的
    结果（旧实现结果渲染回头读全局选中文件，运行中换文件会把 A 的字幕配上 B 的音轨）；音频页新增队列
    面板（状态/进度/取消/查看/清空已完成）；空闲自动跑、运行中只排队；刷新/断连自动暂停（点「继续」
    接着跑）；任务输入随归档保留，关窗/重启后已完成任务仍可查看与回放、未完成任务恢复排队，失败可一键重试、
    排队顺序可拖动调整；顺带修掉「拖到页面空白处 → WebView 导航到该视频、前端被替换」。
- **v2.3.1**：双开稳定 + 长视频不再误报「请求超时」（反馈 #4 / #5 / #6）——
  - ⏱️ **超时**：转录不再硬限 30 分钟。53 分钟素材单跑约 25 分钟，两个实例并行时被 GPU 争用拖过
    30 分钟线 → 前端 abort、后端仍在跑、界面报「请求超时」且拿不到产物。改为 SSE 进度 +
    取消按钮做控制面，只留 6 小时兜底；
  - 🔌 **断连即停**：浏览器 abort／关标签页／关窗后 1 秒内取消转录（服务端探测连接 EOF）并记
    日志，不再跑完整档；
  - 🛡️ **单实例守卫**：第二个实例不再静默双开，弹窗三选一「打开已有窗口／仍要并行／退出」；
    并行时日志按 PID 分文件、启动横幅记录 pid／端口／日志路径；
  - 🔒 **并发隔离**：CrispASR 核心与 ffmpeg 解压、同一目标文件下载各持跨进程锁；同一份字幕
    两个实例只许一个写（后者自动「(2)」）；原子写临时名唯一 + Windows replace 短重试，杜绝
    「转完最后一步写盘失败」；
  - 🧪 测试 151 → 165 例（跨进程锁、持有者崩溃后自动释放、产物唯一化、并发原子写、断连探测）。
- **v2.3.0**：安全、性能、结构与体验的全面升级（九批改进）——
  - 🔐 **下载安全**：模型/可执行件下载补 SHA256 清单校验、TLS 降级只允许固定可信主机、
    CrispASR 核心 zip 首次下载记录 TOFU pin 防替换；
  - 🧱 **结构**：webview_backend 1982→1343 行并拆出 slicing / model_catalog /
    transcription_service / transcription_queue / engine_types（共享常数收敛）；
    前端迁移 ES modules（main 入口 + state 容器 + views/modelView），工具函数下沉 util.js；
  - ⚡ **性能**：模型四路并行加载（启动 ~20s）、推理锁粒度缩小、切点吸附向量化、
    字幕列表 >400 段自动窗口化渲染 + 事件委托 + 编辑脏区更新、卡拉OK游标式增量渲染；
  - ✍️ **体验**：字幕撤销/重做（Ctrl+Z/Y）、搜索替换、转录取消按钮、录制页延迟提示、
    CLI 与 GUI 字幕写出统一（补说话者前缀）；
  - 🧰 **功能**：批量转录任务队列（/api/queue）、ASS/VTT 后端导出（CLI `-f ass|vtt`）、
    服务端请求校验（坏 JSON 400、上传上限、临时目录全路径清理、SSE 丢事件告警）、
    字幕原子落盘；
  - 🧪 **工程**：GitHub Actions CI（unittest + ruff + mypy）、requirements-lock.txt、
    测试 98→151 例（下载断点续传/TOFU、转录编排、队列、semver 预发布比较等）；
  - 📋 修复：CLI 丢弃说话者前缀、semver 预发布版误判更新、模型页按钮文案与
    加速器提示矛盾、.venv 指针、连开两卡编辑卡死等。
- **v2.2.8～v2.2.10**：OCR 代码审查修复（15 条意见采纳 14 条）——说话者分离输出段界重叠导致**字幕重复**（high，重叠区被转录两遍）；模型加载期间改选会被**误报为已加载**；拆分泄漏监听器、卡拉OK词界与文字切点**脱节**；合并模式下编辑入口**写坏别的行**等 6 处交互/正确性修复；长字幕重绘性能减半（详见 GitHub Releases 分版说明）
- **v2.2.7**：说话者工作台——「自动」人数判定修复（群心距离搜索，真实对唱实测正确，此前恒判 1 人）；结果页逐行**切换说话者**（可新增说话者手工纠错）与标签**改名**；单句**拆分**（光标处切开）+ 同说话者相邻**合并**（双模式互斥编辑）；点字幕行**选中区间**、播放键**循环播放片段**（校对不再突然出声）；左下角状态点五态；最近转录可删除（移入回收站）；随包 CrispASR 核心 0.8.44；测试增至 98 例
- **v2.2.6**：正确性三连修复（OpenVINO 转录可中途取消、长音频切片说话者标签跨片一致、CrispASR 识别提示生效）；设置页精简——VAD 灵敏度与每段最长秒数改自动判断（未检出自动降灵敏度重试；段长依「是否字级对齐」自适应）；新增 ASS 卡拉OK / LRC 导出、最近转录列表、真实更新检查；录制时间轴改真实秒数；VAD 长音频批量提速、大文件上传流式落盘、卡拉OK逐字弹跳补完；settings.json 原子写 + 单点读写；新增 75 例单元测试
- **v2.2.5**：模型下载「加载失败：CERTIFICATE_VERIFY_FAILED」修复——企业／校园代理重签 TLS 导致证书验证失败，下载自动降级重试；下载提示的 ⚠✅ 字符在简中 GBK 控制台崩溃并掩盖原始错误，改安全输出
- **v2.2.4**：CrispASR（Qwen3-ASR）转录「进度卡 0%」修复——qwen3 后端不输出进度行，改以行活跃度回报；消除 qwen3 启动的 44 秒静默等待（LID 模型联网下载失败）；新增停滞看门狗；GitHub 限流时不再重复下载核心
- **v2.2.3**：断句质量修复——以字级时间轴的声学停顿补位句界，解决「一行字幕混有上一句尾＋下一句头」；长语音段按停顿切分不再劈字；切片重叠区按完整度去重
- **v2.2.2**：长音频切片转录可靠性修复——切片 SRT 写出崩溃、ffmpeg 切片参数语义错误；转录取消即时生效（子进程可随时终止）；上传数据截断修复；错误处理改进（结构化 500、日志附调用栈）
- **v2.2.1**：三批代码审查健壮性修复（加载失败回退、并发保护、非 ASCII 路径等 19 项）
- **v2.2.0**：模型热切换免重启、字幕文件名带引擎标注、运行日志、下载完整性校验
- **v2.1.x**：全面简体化、新增 OpenAI Whisper 官方模型、CUDA 优先推荐、长音频切片转录、界面自适应

<details>
<summary>各版本变更明细（点击展开）</summary>

### 2.2.8

| 项目 | 说明 |
|------|------|
| 🔴 **分离输出段界重叠（high）** | 重叠声纹子窗原样流入输出段界——同段相邻不同人窗重叠 1.5s，逐段切片转录把重叠区转两遍（字幕重复）。重叠只用于提声纹，输出前窗终点收敛到下一窗起点；端到端实测对唱 32 段 0 重叠 |
| 🧭 **模型状态快照** | 加载（含下载）期间改选模型，完成时会把新选误报为「已加载」且「待切换」不亮——改为加载开始时快照选择，状态字段反映真正加载的模型 |
| ✂️ **拆分词界同步** | 文字按光标切、时间按字界吸附导致两半的 text 与 words 不一致（卡拉OK/ASS \k 串行）——words 顺序对齐原文后文字切点跟到同一字边界、按边界精确分派；过短段吸附退化时拒绝拆分并提示 |
| 🛡️ **合并模式守卫** | 合并选择模式点笔/剪刀仍进编辑（stopPropagation 挡住卡片分支），应用合并会以过期索引写坏别的行；改名中的 chip 点开重新弹菜单销毁改名——均已守卫 |
| 🩹 **拆分监听器泄漏** | 拆分成功后卡片带焦点被移除不触发 blur → 泄漏 document 级 selectionchange 监听与 MutationObserver——成功路径显式 finish() |
| ⚡ **重绘减半** | setMergeMode 状态未变早退 + 合并应用路径单次重绘；clearSel 摘除遮罩（border-box 下 0 宽仍画 2px 残线） |
| ♿ **可访问性** | 历史删除键补 Enter/Space 键盘激活与 aria-label；.sub-split 补 :focus-visible 显形 |
| 🌐 **杂项** | i18n.js/bridge.js 缓存版本同步 v5；bridge 历史删除/加载失败透传真实错误（不再误报「mock 模式」）；贴尾窗平移保覆盖；全碎群切割跳过 |

### 2.2.7

| 项目 | 说明 |
|------|------|
| 👥 **自动人数判定修复** | 「人数 自动」此前在真实音频上恒判 1 人（特征值间隙被「全局公共成分」带偏 + silhouette 门槛误杀带伴奏音频）。改为层次树自深而浅搜索：碎群（间奏/换气残留窗）吸收后，所有群心两两 cosine 距离 ≥0.38 的最深切割即人数；无一切割达标 → 1 人。真实男女对唱实测自动=2（与指定 2 人逐秒一致）、TTS 单人=1、双人=2 |
| 🔁 **逐行切换说话者** | 点字幕卡的说话者标签弹菜单：现有说话者即点即换（卡片色条/波形区块/标签栏/导出/合并判定同步）；「＋新说话者」供分离并错一人时手工补救；「重命名…」一步改名 |
| ✂️ **单句拆分** | 剪刀进拆分模式：点文本放光标，点亮的 √ 或 Ctrl+Enter 在光标处一分为二（切点吸附最近字边界）；文字锁定不可编辑 |
| 🔗 **同说话者合并** | 「合并段落」选择模式点卡片多选，一键合并文本与时间轴；仅允许**相邻且同一说话者**（跨说话者/不相邻明确拒绝）；按钮与操作栏并入波形面板随滚动钉顶 |
| 🎯 **选中区间 + 循环播放** | 点字幕行/时间轴区块不再跳播出声，改为选中该句区间（波形亮遮罩）；播放键从片段头起**循环播放**，停止键回片段头，点波形仅移动播放头 |
| 🚦 **状态点五态** | 左下角状态点对齐模型下载/热切换语义——「已选≠已加载」显示琥珀「待切换」（此前仍绿灯「已就绪」，转录实际跑旧模型）、「模型未下载」与「尚未加载」区分、加载失败回退琥珀提醒；tooltip 显示实际加载/已选模型，点击直达「模型」页 |
| 🗑️ **最近转录删除** | 历史条目 hover 显形垃圾桶按钮，确认后字幕文件移入回收站（可恢复）；路径防穿越 |
| 🧩 **随包 CrispASR 0.8.44** | 核心二进制随包更新（exe+dll），首启即有硬件诊断与 Vulkan 路径 |
| ✅ **测试 98 例** | 合成声纹改用真实相似度量级（旧「近正交中心」太干净放过两版缺陷）；新增同人子群不拆、碎群吸收等回归 |

### 2.2.6

| 项目 | 说明 |
|------|------|
| ✋ **OpenVINO 取消即时生效** | `process_file` 段间检查取消事件（与 CrispASR 同契约）——CPU 核心转录长音频点取消立即返回，不再跑完全程后丢弃 |
| 👥 **切片说话者标签跨片一致** | >2h 音频 + 分离：不再让引擎逐片各自聚类（同一人片 1 是「说话者1」、片 2 变「说话者2」），改由调度层统一——每片取声纹中心，按 cosine 相似度（≥0.70）映射到全局编号后合并指派 |
| 💬 **CrispASR 识别提示生效** | GPU 引擎此前静默忽略 hint；现 whisper/qwen3 后端统一传 `--prompt`（截 500 字，两后端实测接受不回显） |
| ⏱️ **录制真实时间轴** | 录制转换的段起止取录音内真实秒数（此前固定 5s 顺排，SRT 无法同步）；静音间隔如实留白 |
| 💾 **导出 ASS / LRC** | 保存菜单新增四种格式：SRT／ASS 卡拉OK（字级 words → `\k` 逐字拍点）／LRC 歌词／纯文本 |
| 🕘 **最近转录列表** | 首页列出 subtitles/ 最近产出（50 条），点击回填波形视图再编辑、另存（2.2.7 起支持删除到回收站） |
| 🔄 **真实更新检查** | GitHub API 比对最新 release 与当前版本，有新版直接打开下载页（此前仅开浏览器）；补上缺失的 flash 反馈函数 |
| 🎤 **卡拉OK弹跳曲线** | 补完逐字「放大跳动」：唱到的瞬间弹起二次缓出回落、开唱前 0.12s 微抬蓄力 |
| ⚡ **VAD 批量推理** | v4 模型长音频：时间轴连续分 8 段沿 batch 维并行（60s 音频 0.37s→0.11s），阈值判定与顺序一致；v5／短音频保持原行为 |
| 📤 **上传流式落盘** | /api/transcribe 增量解析 multipart（含伪边界校验），几 GB 视频不再整份读进内存（此前峰值 ≥2 倍文件大小） |
| 🖥️ **前端去 O(n) 扫描** | 播放/卡拉OK循环改元素数组缓存 + 二分定位当前段，数千段字幕不再每帧全量遍历 DOM |
| 🌐 **i18n 补全** | 健康检查/录制提示/日志行/拖放区等动态文案接入词典，English 模式不再大片中文 |
| ⚙️ **SettingsStore** | settings.json 全部读写收敛单点：线程锁 + mtime/size 缓存 + 临时文件原子替换——修复并发写丢更新、进程被杀留半截文件 |
| 🧱 **结构化转录结果** | 引擎 `process_file` 返回 `TranscribeResult`（output/segments_rich/diag/cancelled/degenerate），取代实例属性侧通道，消除「残留清理」类时序 bug 根源 |
| ✅ **测试套件** | 新增 `tests/`（unittest 66 例）：字幕分行、切片合并、SRT 解析、SettingsStore、流式 multipart、跨片说话者映射、VAD 批量等价性、引擎取消契约 |
| 🎛️ **设置精简** | 「语音检测灵敏度」「每段最长秒数」移出设置页改自动判断——VAD 未检出人声且最高概率达可信下限时自动降阈值重试（真静音不浪费重试）；段长依任务自适应（开字级对齐→10s 抗漂移，关闭→模型上限吞吐优先）；settings.json 旧键忽略不读 |
| 🏷️ **杂项修复** | 「说话者」判断条件重复（补回繁体分支）；fallback 断句剥 `</asr_text>` 闭合标签 |

### 2.2.5

| 项目 | 说明 |
|------|------|
| 🔐 **SSL 证书验证降级** | 企业／校园网络（深信服等 HTTPS 代理）用自己的根证书重签 TLS，Python 不认 → 模型下载全部 `CERTIFICATE_VERIFY_FAILED`。遇证书错误自动降级不验证重试（来源全为固定可信主机，`log_warn` 留痕）；超时／DNS 等其他网络错误不受影响 |
| 🖥️ **GBK 控制台安全输出** | 下载备援提示里的 `⚠✅❌` 在简体中文 Windows 的 GBK 控制台抛 `UnicodeEncodeError`，报错 print 反而取代原始网络错误（界面「加载失败」显示的正是它）。改 `_safe_print`：编码不了的字符替换输出 |

### 2.2.4

| 项目 | 说明 |
|------|------|
| 📊 **qwen3 进度回报修复** | CrispASR 的 `-pp` 进度输出仅 whisper 后端实现，qwen3 后端完全没有（0.8.38/0.8.42 实测）——转录全程进度恒 0%，使用者误以为卡死。现以「行活跃度」推进模拟进度（状态注明暂无精确进度）；whisper 后端真实进度不受影响 |
| ⏱️ **qwen3 启动提速** | qwen3 后端需 ggml-tiny.bin 做 LID，缺失时 crispasr 联网下载失败要干等 ~44 秒。构建命令自动 `--lid-model` 指向本地 whisper ggml，静默等待消除 |
| 🐕 **停滞看门狗** | 流式读取 180 秒无任何输出才判挂死，杀子进程并给出可读错误，不再无限持有引擎锁 |
| 🚫 **限流降级修复** | CrispASR 版本查询 403 时回退到本机已安装版本（crispasr_build.json），而非硬编码 0.8.33——此前已装新版核心每次加载都被判「过期」重下 35MB zip |

### 2.2.2

| 项目 | 说明 |
|------|------|
| ✂️ **切片 SRT 写出修复** | 修复切片合并后写出字幕时对 dict 按四元组解包崩溃（`too many values to unpack`）——超 2 小时音频转录最后一步必挂 |
| 🎬 **ffmpeg 切片参数修复** | `-ss` 放 `-i` 前时输入时间戳重置，`-to <全局终点>` 被误读——第 2 片起每片严重超长、重叠去重失效。改用 `-t <片长>` |
| ✋ **取消即时生效** | CrispASR 子进程可随时终止（watch 线程杀进程），不再只能等切片边界；取消事件每次运行后自动复位 |
| 📤 **上传截断修复** | multipart 解析不再剥掉文件内容尾部的 `\r\n`（音频数据静默截断 2 字节） |
| 🧨 **错误处理** | 转录失败回结构化 500 JSON（此前断连）；日志 ERROR 附完整调用栈；切片全静音时给出明确诊断 |
| 🧹 **清理** | 删除已被共享断句模块取代的旧实现（约 150 行）及死导入 |

### 2.2.1

> 三批代码审查（30 条意见、采纳修复 19 项）——健壮性修复为主。

| 项目 | 说明 |
|------|------|
| 🔁 **热切换回退真正可用** | 修复加载失败时旧引擎被提前释放、回退分支不可达的问题——现在新引擎就绪才释放旧的，失败自动换回原引擎继续转录 |
| 🔒 **并发保护** | 模型加载与转录的忙碌判定改原子 check-and-set：并发请求不再双通过守卫（此前会导致双加载线程、转录忙碌状态被错误清除、关窗确认失效） |
| 🏷️ **字幕标签修正** | 文件名标签改用「实际加载」的引擎与模型；标签内 `.` 换 `·`，无扩展名文件不再产生残缺文件名 |
| ⬇️ **下载修复** | 断点续传遇忽略 Range 的服务器时不再误删完整文件；GGUF / ForcedAligner 的下载跳过 guard 补大小下限，残档不再被当「已存在」 |
| 🎵 **非 ASCII 路径三连修** | 临时副本异常路径泄漏、只检查文件名未检查目录、临时目录含非 ASCII；说话者分离改用原路径（此前静默失效） |
| 🖥️ **多显示器修正** | 工作区原点非 (0,0)（外接主屏/任务栏停靠左上）时窗口不再开到错误屏幕 |
| 🧰 **CLI** | 显卡探测失败不再误报为「没有显卡」；`profiles` 命令 WMI 探测 4 次 → 1 次 |
| 🧹 **状态卫生** | 模型成功加载后清空上次失败的错误残留 |

### 2.2.0

| 项目 | 说明 |
|------|------|
| 🔁 **模型热切换** | 引擎／模型／加速版本切换**不再需要重启**——选好后点「下载并加载模型」就地生效（转录进行中禁切换）；加载失败自动回退原引擎 |
| 🏷️ **字幕文件名带引擎** | 输出字幕自动拼接所用引擎与模型，如 `唯一 [CrispASR · Whisper Base].srt`，多模型对比不混淆 |
| 📜 **运行日志** | 新增 `logs/app-年月.log`：转录开始/完成（耗时、段数）、模型加载、下载完成与完整性失败全程留痕 |
| ✅ **下载完整性校验** | 下载完成即对账 Content-Length，中断残档即删即重下；GGUF 模型加 100MB 下限，杜绝残档被当完整模型（此前会静默加载失败） |
| 🎛️ **模型页改版** | 移除「基础/高级」双模式：检测到的设备 → 推理引擎（OpenVINO / CrispASR 两列并排）→ 选择模型，直选直达 |
| 🐛 **修复一批** | CrispASR 打不开含中文的音频路径（自动转 ASCII 临时副本转录）；OpenVINO 路径 VAD 崩溃（silero v4 sr 输入）；crispasr.exe 崩溃时错误消息带上真实原因；打包补齐缺失的 scipy（说话者分离必需） |
| 🧹 **精简** | 删除闲置的 OpenCC 简繁转换链路；说话者分离归入自检「共享组件」 |

### 2.1.1

| 项目 | 说明 |
|------|------|
| 🖥️ **界面宽度自适应** | 主内容区窄窗撑满、宽窗居中封顶；设置页与各视图控件不再写死像素宽度，窄窗自动换行不溢出 |
| 🚪 **关闭流程保护** | 关窗时如有任务进行中（识别／下载加载模型／录音）弹原生确认框；确认后所有后台子进程随 Job Object 一并终止，无残留 |
| 📐 **窗口屏幕适配** | 启动时按屏幕工作区（SPI_GETWORKAREA）收敛窗口尺寸并居中，正确避开任务栏（贴底／靠侧／自动隐藏），小屏不溢出 |
| 🔎 **CrispASR 动态版本** | 核心下载不再固定 v0.8.33，自动获取 GitHub 最新 release（离线回退 0.8.33）；旧版安装下次加载时自动升级 |
| ✂️ **切片时长自适应** | 长音频切片时长依可用物理内存智能收缩（5–30 分钟），小内存机器不再有 OOM 风险；内存充裕行为不变 |
| 🐛 **修复** | 长视频（.mov 等 >2 小时）转录报 `TypeError: missing 1 required positional argument: 'msg'` —— 切片进度回调签名不匹配 |

### 2.1.X 主要变更

| 项目 | 说明 |
|------|------|
| 🈶 **全面简体化** | 界面与全部提示改为简体中文；字库换用 Noto Sans SC；识别输出默认简体（不再默认繁化，可在设置切换简繁词汇转换） |
| 🗑️ **移除批量识别与端点服务** | 批量识别标签页、LAN 转录 API、手机扫码上传、Cloudflare 对外通道全部删除，界面与代码更精简 |
| 🎙️ **模型目录调整** | 移除 TEA-ASR-1.1（台湾国语）与 Whisper Breeze-ASR-26；新增 **OpenAI Whisper 官方模型**（Base / Small / Medium / Large / Large-Turbo） |
| ⚡ **核心升级** | CrispASR v0.8.32 → **CrispASR仓库最新版**；OpenVINO 依赖 → **2026.4** |
| 🟢 **CUDA 优先** | NVIDIA 显卡用户默认推荐 **CUDA**（依驱动版本自动选 CUDA 13 / CUDA 12，自带 runtime 免装 Toolkit）；AMD / Intel 仍走 Vulkan |
| ✂️ **长音频切片转录** | 超过 2 小时的音频自动用 FFmpeg 切片（相邻片 15 秒重叠防切点截字），逐片转录后时间轴平移合并 —— 内存峰值大幅降低 |
| 🎨 **全新图标** | Streamline「语音转文字」（麦克风→A）彩色图标，由 SVG 生成（`assets/make_icon.py`） |
| 🐛 **Bug 修复** | 语言下拉 title 误绑说话者分离、模型页 500（误删 `_persist_setting`）、默认界面语言等 |

</details>

---

## 项目结构

```
app_webview.py          # 唯一入口：原生 WebView2 窗口 + 本机 HTTP server（关闭确认/屏幕适配）
webview_server.py       # 本机 stdlib HTTP server（serve webview/ + /api，SSE 推送，请求校验）
webview_backend.py      # WebView 后端逻辑（模型目录、热切换加载、设置、历史、队列协调）
webview/                # 前端（HTML / CSS / ESM，i18n：简中 / English，宽度自适应）
  index.html            #   bridge.js / i18n.js 经典脚本 + <script type="module" src="js/main.js">
  js/main.js            #   ESM 入口：import 编排（state → util → views → appCore）+ boot()
  js/state.js           #   跨视图共享可变状态容器（curSegs / speakerNames / REC / 搜索 / 合并…）
  js/util.js            #   纯工具（DOM 简写 / 字幕时间格式 / 撤销栈 / 虚拟窗口 / 卡拉OK游标）
  js/appCore.js         #   应用核心：音频页、字幕编辑与渲染、波形、录制、设置、历史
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
model_catalog.py        # 模型目录元数据（引擎→模型→settings patch；CLI --profile 同源）
transcription_service.py# 转录编排 mixin（WebBackend 继承：单片/切片/ffmpeg 就绪）
transcription_queue.py  # 转录队列（单 worker FIFO；暂停/恢复、进度、结果；事件经 SSE 推送）
tests/                  # 单元测试 361 例（unittest；python -m unittest discover -s tests）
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
assets/make_icon.py     # 图标生成（SVG → PNG/ICO，语音转文字图标）
scripts/fetch_fonts.py  # 取界面字体到本地（webview/fonts/ + css/fonts.css；需联网，仅标准库）
pyproject.toml          # ruff / mypy 工具链配置（CI 分级门禁）
requirements-lock.txt   # 依赖锁定版本（可复现构建）
.github/workflows/ci.yml# CI：unittest（Windows+Ubuntu）/ ruff / mypy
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

运行测试（361 例，无需模型即可跑绝大部分）：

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
