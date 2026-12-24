"""model_catalog.py — 模型目录元数据（webview_backend 拆分，2026-11）

引擎 → 模型 → (backend, settings patch) 的中央目录，以及模型标签、
下载分派等纯元数据。与 GUI/CLI 共享（cli_mode --profile 同源）。

从 webview_backend 原样搬移；webview_backend 仍兼容再导出全部符号。
"""
from __future__ import annotations

# ── 模型目录：引擎 → 模型 → (backend, settings patch)。──────────────────
#   引擎即推理核心（两组）：OpenVINO（纯 CPU 的 Qwen）与 CrispASR（GPU 加速，
#   跑 Qwen3-ASR / Cohere Transcribe 2 / FireRedASR2-AED GGUF）。settings 键与
#   app.py 兼容：
#     openvino → cpu_model_size("0.6B"/"1.7B")
#     crispasr → crisp_model("qwen3"/"qwen3-ja"/"cohere2"/"cohere2-nano"/"firered2")
#                + 各系量化键（crisp_qwen_quant / crisp_cohere_quant / crisp_firered_quant）
#   每个 entry：(引擎标签, 模型标签, backend, settings patch)
_ENGINE_OV  = "OpenVINO"
_ENGINE_CASR = "CrispASR"
# 自选外部 GGUF（issue #12）的目录项标签：主模型与时间轴对齐器都由使用者指定本地
# 文件，模型作者不必等目录收录即可测试新微调／新量化档。三项路径／架构存在
# settings 的 crisp_custom_model / crisp_custom_backend / crisp_custom_aligner。
_CUSTOM_CASR_LABEL = "自定义外部 GGUF (CRISPASR)"
_MODEL_CATALOG = [
    (_ENGINE_OV, "Qwen3-ASR-0.6B",      "openvino", {"cpu_model_size": "0.6B"}),
    (_ENGINE_OV, "Qwen3-ASR-1.7B INT8", "openvino", {"cpu_model_size": "1.7B"}),
    (_ENGINE_CASR, "Qwen3-ASR-1.7B Q4 (CRISPASR)", "crispasr", {"crisp_model": "qwen3", "crisp_qwen_quant": "q4"}),
    (_ENGINE_CASR, "Qwen3-ASR-1.7B Q8 (CRISPASR)", "crispasr", {"crisp_model": "qwen3", "crisp_qwen_quant": "q8"}),
    (_ENGINE_CASR, "Qwen3-ASR-1.7B F16 (CRISPASR)", "crispasr", {"crisp_model": "qwen3", "crisp_qwen_quant": "f16"}),
    # 日语动漫特化（cstr/qwen3-asr-1.7b-ja-anime）：同架构、针对日语微调，日文歌词/台词识别较佳。
    (_ENGINE_CASR, "Qwen3-ASR-1.7B 日语动漫 Q4 (CRISPASR)", "crispasr", {"crisp_model": "qwen3-ja", "crisp_qwen_quant": "q4"}),
    (_ENGINE_CASR, "Qwen3-ASR-1.7B 日语动漫 Q8 (CRISPASR)", "crispasr", {"crisp_model": "qwen3-ja", "crisp_qwen_quant": "q8"}),
    # Cohere Transcribe 2（crispasr --backend cohere_v2，需核心 0.8.57+，加载时自动升级）：
    # 14 语（含中文）＋原生 word timestamps（10ms）＋自动语言检测；Q4 轻量／Q8 推荐／F16 全精度。
    (_ENGINE_CASR, "Cohere Transcribe 2 Nano Q4 (CRISPASR)", "crispasr", {"crisp_model": "cohere2-nano", "crisp_cohere_quant": "q4"}),
    (_ENGINE_CASR, "Cohere Transcribe 2 Nano Q8 (CRISPASR)", "crispasr", {"crisp_model": "cohere2-nano", "crisp_cohere_quant": "q8"}),
    (_ENGINE_CASR, "Cohere Transcribe 2 Nano F16 (CRISPASR)", "crispasr", {"crisp_model": "cohere2-nano", "crisp_cohere_quant": "f16"}),
    (_ENGINE_CASR, "Cohere Transcribe 2 Q4 (CRISPASR)", "crispasr", {"crisp_model": "cohere2", "crisp_cohere_quant": "q4"}),
    (_ENGINE_CASR, "Cohere Transcribe 2 Q8 (CRISPASR)", "crispasr", {"crisp_model": "cohere2", "crisp_cohere_quant": "q8"}),
    (_ENGINE_CASR, "Cohere Transcribe 2 F16 (CRISPASR)", "crispasr", {"crisp_model": "cohere2", "crisp_cohere_quant": "f16"}),
    # FireRedASR2-AED（crispasr --backend firered-asr，需核心 0.8.58+）：FireRedTeam 开源
    # 1.1B（Conformer 编码器 + 自回归解码器），普通话／英语／20+ 中文方言与中英混说，
    # Mandarin CER 3.05%；字级时间轴靠 qwen3 对齐器、标点靠 FireRedPunc（二者随模型
    # 自动下载）。Q4 轻量／Q8 精确／F16 全精度。
    (_ENGINE_CASR, "FireRedASR2-AED Q4 (CRISPASR)", "crispasr", {"crisp_model": "firered2", "crisp_firered_quant": "q4"}),
    (_ENGINE_CASR, "FireRedASR2-AED Q8 (CRISPASR)", "crispasr", {"crisp_model": "firered2", "crisp_firered_quant": "q8"}),
    (_ENGINE_CASR, "FireRedASR2-AED F16 (CRISPASR)", "crispasr", {"crisp_model": "firered2", "crisp_firered_quant": "f16"}),
    # 自选外部 GGUF（issue #12）：主模型原位加载（不下载、不拷贝），架构须是
    # CrispASR 已支持的几种（Qwen3-ASR / Cohere Transcribe 2 / FireRedASR2-AED）或
    # 其微调版——--backend 在模型页「自选外部 GGUF」面板指定，缺省按文件名推断；
    # 对齐器可选默认（自动下载的 qwen3 ForcedAligner）、自选 GGUF 或不挂。
    (_ENGINE_CASR, _CUSTOM_CASR_LABEL, "crispasr", {"crisp_model": "custom"}),
]
_QWEN_CASR_QUANT_LABEL = {"q4": "Qwen3-ASR-1.7B Q4 (CRISPASR)",
                          "q8": "Qwen3-ASR-1.7B Q8 (CRISPASR)",
                          "f16": "Qwen3-ASR-1.7B F16 (CRISPASR)"}
_QWEN_JA_CASR_QUANT_LABEL = {"q4": "Qwen3-ASR-1.7B 日语动漫 Q4 (CRISPASR)",
                             "q8": "Qwen3-ASR-1.7B 日语动漫 Q8 (CRISPASR)"}
_COHERE2_QUANT_LABEL = {"q4": "Cohere Transcribe 2 Q4 (CRISPASR)",
                        "q8": "Cohere Transcribe 2 Q8 (CRISPASR)",
                        "f16": "Cohere Transcribe 2 F16 (CRISPASR)"}
_COHERE2_NANO_QUANT_LABEL = {"q4": "Cohere Transcribe 2 Nano Q4 (CRISPASR)",
                             "q8": "Cohere Transcribe 2 Nano Q8 (CRISPASR)",
                             "f16": "Cohere Transcribe 2 Nano F16 (CRISPASR)"}
_FIRERED2_QUANT_LABEL = {"q4": "FireRedASR2-AED Q4 (CRISPASR)",
                         "q8": "FireRedASR2-AED Q8 (CRISPASR)",
                         "f16": "FireRedASR2-AED F16 (CRISPASR)"}
# Cohere Transcribe 2 提示（模型标签 → 提醒文字）
_COHERE_MODEL_NOTES = {
    "Cohere Transcribe 2 Nano Q4 (CRISPASR)": "0.45B：14 语＋原生词级时间戳＋自动语言检测，"
                                              "284 MB 轻量档；需 CrispASR 0.8.57+（加载时自动升级核心）。",
    "Cohere Transcribe 2 Nano Q8 (CRISPASR)": "0.45B：基本无损推荐档；"
                                              "需 CrispASR 0.8.57+（加载时自动升级核心）。",
    "Cohere Transcribe 2 Nano F16 (CRISPASR)": "0.45B：全精度参考档；"
                                               "需 CrispASR 0.8.57+（加载时自动升级核心）。",
    "Cohere Transcribe 2 Q4 (CRISPASR)":      "2.15B：精度最高的 Cohere 档，1.25 GB；"
                                              "需 CrispASR 0.8.57+（加载时自动升级核心）。",
    "Cohere Transcribe 2 Q8 (CRISPASR)":      "2.15B：基本无损推荐档（WER 与 fp32 持平）；"
                                              "需 CrispASR 0.8.57+（加载时自动升级核心）。",
    "Cohere Transcribe 2 F16 (CRISPASR)":     "2.15B：全精度参考档，4.3 GB；"
                                              "需 CrispASR 0.8.57+（加载时自动升级核心）。",
}
# FireRedASR2-AED 提示（模型标签 → 提醒文字）
_FIRERED_MODEL_NOTES = {
    "FireRedASR2-AED Q4 (CRISPASR)":  "1.1B：普通话／英语／20+ 中文方言与中英混说"
                                       "（Mandarin CER 3.05%，官方评测优于 Qwen3-ASR-1.7B），"
                                       "919 MB 轻量档（上游推荐）；字级时间轴靠对齐器、标点靠 "
                                       "FireRedPunc（随模型自动下载）；语言选择对它无效；"
                                       "速度约为 Qwen3-ASR 的一半；"
                                       "需 CrispASR 0.8.58+（加载时自动升级核心）。",
    "FireRedASR2-AED Q8 (CRISPASR)":  "1.1B：同上，基本无损推荐档，1.4 GB；"
                                       "需 CrispASR 0.8.58+（加载时自动升级核心）。",
    "FireRedASR2-AED F16 (CRISPASR)": "1.1B：同上，全精度参考档，2.3 GB；"
                                       "需 CrispASR 0.8.58+（加载时自动升级核心）。",
}
# 自选外部 GGUF 的提示（标签 → 提醒文字）
_CUSTOM_MODEL_NOTES = {
    _CUSTOM_CASR_LABEL: "主模型与时间轴对齐器自选本地 GGUF 文件（原位加载、不下载）；"
                        "架构须为 CrispASR 已支持的 Qwen3-ASR / Cohere Transcribe 2 / "
                        "FireRedASR2-AED 或其微调版。微调模型若原生输出繁体等非简体文字，"
                        "请把对齐器设为「不使用」，否则字级时间轴会出乱码。",
}
# 模型标签 → 提醒文字（Cohere + FireRedASR2 + 自选 GGUF 提示）
_MODEL_NOTES = {**_COHERE_MODEL_NOTES, **_FIRERED_MODEL_NOTES, **_CUSTOM_MODEL_NOTES}

# 识别语言：crispasr 使用的常用语言清单（OpenVINO 改用 processor 的）
_COMMON_LANGS = [
    "Chinese", "English", "Japanese", "Korean", "Cantonese", "French", "German",
    "Spanish", "Portuguese", "Russian", "Arabic", "Thai", "Vietnamese",
    "Indonesian", "Malay",
]


def _sanitize_tag(tag: str) -> str:
    """引擎/模型标签 → 文件名安全片段（供输出字幕文件名拼接）。

    去除 Windows 文件名非法字符与路径分隔符、压掉多余空白；空串回 "model"。
    """
    for ch in '<>:"/\\\\|?*':
        tag = tag.replace(ch, " ")
    tag = " ".join(tag.split())
    return tag or "model"

# crispasr-Qwen 系列的 crisp_model 值（皆走 --backend qwen3-1.7b、同置 ov_models/、
# 共享 crisp_qwen_quant，差别只在权重与下载来源）。
_QWEN_CASR_MODELS = ("qwen3", "qwen3-ja")
# 各 crispasr-Qwen 模型在下载消息中的中文注记
_QWEN_CASR_NOTE = {"qwen3-ja": "（日语动漫）"}


def _qwen_casr_dl(crisp_model: str):
    """依 crisp_model 返回对应的 (文件名, 存在检查, 下载) 三个下载器函数。

    qwen3     → 标准 Qwen3-ASR-1.7B（cstr/qwen3-asr-1.7b-GGUF）
    qwen3-ja  → 日语动漫特化（cstr/qwen3-asr-1.7b-ja-anime-GGUF）
    让所有「crispasr-Qwen」路径共享一处分派，避免各模型分支散落各方法。
    """
    from downloader import (qwen3_asr_gguf_filename, quick_check_qwen3_asr_gguf,
                            download_qwen3_asr_gguf, qwen3_asr_ja_gguf_filename,
                            quick_check_qwen3_asr_ja_gguf, download_qwen3_asr_ja_gguf)
    if crisp_model == "qwen3-ja":
        return (qwen3_asr_ja_gguf_filename, quick_check_qwen3_asr_ja_gguf,
                download_qwen3_asr_ja_gguf)
    return (qwen3_asr_gguf_filename, quick_check_qwen3_asr_gguf,
            download_qwen3_asr_gguf)


# Cohere Transcribe 2 系的 crisp_model 值（--backend cohere_v2，见 downloader）。
_COHERE_CASR_MODELS = ("cohere2", "cohere2-nano")
# 各 crispasr-Cohere 模型在下载消息中的中文注记
_COHERE_CASR_NOTE = {"cohere2-nano": " Nano"}


def _cohere2_dl(crisp_model: str):
    """依 crisp_model 返回 Cohere 的 (文件名, 存在检查, 下载) 三个下载器函数。

    downloader 的 Cohere API 签名是 (model_dir, model, quant)；这里用 lambda
    固化 model、重排成与 _qwen_casr_dl 相同的「(model_dir, quant, …)」签名，
    调用端（_load_crispasr 等）两系分派写法保持一致。
    """
    from downloader import (cohere2_gguf_filename, quick_check_cohere2_gguf,
                            download_cohere2_gguf)
    m = crisp_model if crisp_model in _COHERE_CASR_MODELS else "cohere2"
    return (lambda quant: cohere2_gguf_filename(m, quant),
            lambda d, quant: quick_check_cohere2_gguf(d, m, quant),
            lambda d, quant, progress_cb=None: download_cohere2_gguf(
                d, m, quant, progress_cb=progress_cb))


# 自选外部 GGUF 的 crisp_model 值（issue #12；后端由设置 crisp_custom_backend 指定，
# 文件与对齐器路径见 webview_backend._custom_model_info）。
_CUSTOM_CASR_MODELS = ("custom",)

# FireRedASR2 系的 crisp_model 值（--backend firered-asr，见 downloader）。
_FIRERED_CASR_MODELS = ("firered2",)
# 各 crispasr-FireRedASR2 模型在下载消息中的中文注记
_FIRERED_CASR_NOTE: dict[str, str] = {}


def _firered2_dl(crisp_model: str):
    """返回 FireRedASR2-AED 的 (文件名, 存在检查, 下载) 三个下载器函数。

    downloader 的 FireRedASR2 API 签名本身就是 (model_dir, quant, …)，无需重排；
    与 _qwen_casr_dl / _cohere2_dl 同一调用写法。
    """
    from downloader import (firered_asr2_gguf_filename, quick_check_firered_asr2_gguf,
                            download_firered_asr2_gguf)
    return (firered_asr2_gguf_filename, quick_check_firered_asr2_gguf,
            download_firered_asr2_gguf)
