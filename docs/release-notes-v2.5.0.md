## v2.5.0 — Cohere Transcribe 2 系列模型 + 全精度档

新增两组推理模型与全精度下载档；转录链路、打包方式与 v2.4.2 相同。

### 🌐 Cohere Transcribe 2 / Transcribe 2 Nano（6 个新模型选项）

- 接入 **Cohere Transcribe 2**（2.15B）与 **Transcribe 2 Nano**（0.45B），各配
  **Q4 / Q8 / F16** 三档量化，模型下拉直接选择（CrispASR 核心）。
- 14 种语言（含中文、日英韩德法西葡阿越等）＋**自动语言检测**＋原生标点；
  中英混说识别佳。
- **模型原生词级时间戳**（10 ms 精度，timestamp heads 在所有量化档保持全精度），
  与现有卡拉OK逐字／时间轴对齐链路兼容（挂 FA 对齐器时仍可覆盖）。
- 需 CrispASR 核心 **0.8.57+**：核心本来就自动追上游最新 release，联网加载时
  即自动升级，无需手动操作。
- GGUF 来自 `cstr/cohere-transcribe-2.0-GGUF` / `-nano-GGUF`（Apache-2.0），
  下载带 SHA256 校验；体积：Nano Q4 284 MB ～ 2B F16 4.3 GB（Q8 为推荐档）。
- 不支持流式：录音实时出字走常驻 `--server` 逐段识别，实测可用（9 s 音频
  CPU 0.47 s ≈ 19× 实时，GTX 1660 SUPER + GTX 4070 均验证）。
- 语言码按模型支持清单过滤：选择模型不支持的语言（粤语／俄语／泰语等）时
  自动降级为**模型自动检测**，不再让 crispasr 直接报错整段无输出。

### 🎚️ 全精度（F16）下载档

- **Qwen3-ASR-1.7B** 新增 F16 档（~4.38 GB）。
- **时间轴对齐器 Qwen3-ForcedAligner-0.6B** 新增 F16 档（~1.84 GB）；
  设置页新增「**时间轴对齐精度**」下拉（轻量 Q4 / 标准 Q5 默认 / 精确 Q8 /
  全精度 F16）——此前量化档只是隐藏设置，现在 UI 可选，切换后重新
  「下载并加载模型」生效。
- 上游 BF16 权重转 GGUF 后以 F16 存储与加载（数值等效），故全精度档名为 F16。

### 🛠️ 修复

- SHA256 清单同步上游重传的 `qwen3-asr-1.7b-q4_k.gguf`（LFS oid 变更；
  旧清单会让新下载在完成后校验失败）。已下载的旧文件不受影响。
- CrispASR 核心 zip 解压后清理临时档遇 Windows 杀软短暂锁文件时，
  不再让已完成的安装整个报错（临时档留给系统清理）。
- 左下角状态条的静态 `data-i18n` 属性会在启动时把「模型已就绪」覆盖回
  「尚未加载模型」——去掉属性，动态文字由状态机本地化写入。

### 🧪 测试与 CI

- 修复 2 例 Linux 独有的队列竞态（进度快照测试的 started 重置窗口、
  重启恢复测试的归档 meta 写入窗口）；清理重复测试类（ruff F811）与
  3 处 mypy 类型告警——**CI 三门禁（ruff / mypy / unittest 双平台）恢复全绿**。
- 完整性测试补 8 个下载 URL 覆盖（Cohere 6 + 对齐器 F16 + Qwen F16）。
- 本机 205 例全过；Cohere nano 端到端验证（加载 / 文件转录含中文字级时间轴 /
  实时出字 / FA 对齐兼容 / Vulkan 与 CUDA GPU）与 UI 级冒烟全通。

### 升级说明

- onedir 覆盖安装即可；onefile 解压替换 exe。`settings.json`、模型、队列归档沿用。
- 新增的 `crisp_cohere_quant` / `crisp_fa_quant` 设置键无需手动配置，选模型时自动写入。
- 首次选用 Cohere 模型时按所选量化档下载（联网）；CrispASR 核心自动升级到 0.8.57+。
