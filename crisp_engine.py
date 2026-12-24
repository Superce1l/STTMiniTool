"""
crisp_engine.py — CrispASR (ggml / Vulkan) 推理后端

定位：把 CrispASR 当作本项目的 GPU 推理引擎（与 ASREngine[OpenVINO] 并列），
用来加载 Qwen3-ASR GGUF（qwen3 / qwen3-ja）、Cohere Transcribe 2 GGUF
（cohere2 / cohere2-nano）与 FireRedASR2-AED GGUF（firered2）。

设计重点：
  • CrispASR 是多后端 runtime（ggml C++），crispasr.exe 自己会输出 SRT（含分段
    时间轴），因此本引擎不需重造 VAD/chunk/FA，本质是「调用 crispasr.exe → 读
    SRT → 写回」。
  • GPU 后端由 load(gpu_backend=) 决定，对应「使用者选的 CrispASR 加速版本」
    （downloader.crispasr_gpu_backend）：
      - vulkan（默认）：Windows 通吃 Intel/AMD 核显与 NVIDIA 独显，体积最小。
      - cuda：NVIDIA 专用，需下载 CUDA build（0.8.32 起在 Blackwell 实测正常；
        早期 0.7.1 的 fattn crash 为 nemotron 后端专属问题）。
      - None：CPU build，改挂 -ng（该 build 没有 ggml-vulkan/cuda DLL）。
  • 界面对齐 app.py 既有引擎契约：load / ready / transcribe / process_file /
    processor / diar_engine / use_aligner / aligner / _lock。

对外界面（webview_backend._load_crispasr 会这样调用）：
    eng = CrispAsrEngine()
    eng.load(model_path=..., crispasr_dir=..., device_id=0, cb=set_status)
    srt = eng.process_file(audio_path, progress_cb=..., language=..., ...)
"""
from __future__ import annotations

import atexit
import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from pathlib import Path

import numpy as np

# 与 Qwen 路径统一的字幕分行（字级时间轴 → 字幕行，全引擎共享）
from subtitle_lines import (_ts_chatllm_to_subtitle_lines, _srt_ts, write_transcript,
                            _ZH_CLAUSE_END, _EN_SENT_END)
from slicing import assign_speaker_by_overlap as _assign_speaker_by_overlap
from engine_types import (TranscribeResult, SAMPLE_RATE, CREATE_NO_WINDOW,
                          base_dir, startup_info)

# 中文/英文标点集合（与断句器一致）：Qwen 模式下标点只当切点、不进 items
_PUNCT = _ZH_CLAUSE_END | _EN_SENT_END

# ── 共享常数（SAMPLE_RATE 等收敛于 common.py；保留模块级别名供旧引用）──
BASE_DIR = base_dir()

# Windows：隐藏子程序控制台窗口（避免识别时画面闪烁）
_CREATE_NO_WINDOW = CREATE_NO_WINDOW
_STARTUP_INFO: "subprocess.STARTUPINFO | None" = startup_info()

# 实时/单段转录子进程超时：单段音频通常 <30s，crispasr 处理应在几分钟内完成。
# 超时即认为挂死（Vulkan 初始化卡死等），杀进程并抛错，避免永久持有 self._lock。
_RT_PROC_TIMEOUT_SECS = 600
# 流式模式收尾宽限：正常退出等待上限（秒）；超时强杀。
_PROC_SHUTDOWN_GRACE_SECS = 30
# 实时分段：常驻 server（crispasr --server）的三条时间线。
# 启动上限给足：首次要加载模型上显存（qwen3 Q8 2.5GB），慢盘/小显存机器
# 可能十几秒；超时即判失败，本进程后续改走一次性 spawn，不再反复等待。
_SERVER_START_TIMEOUT_SECS = 180.0
# 单段请求上限（录音段通常 1–30s；推理本身 ~0.2s，余量给解码/排队）。
_SERVER_REQ_TIMEOUT_SECS = 300.0
# 停服务宽限：先 terminate，超时才 kill（Vulkan 下 take 一点时间收尾）。
_SERVER_STOP_GRACE_SECS = 5.0

# 流式模式输出停滞上限（秒）：超过此时长没有任何新输出行才判挂死。
# 注意不能太小：qwen3 后端可能先做 LID 初始化与音频扫描（几十秒无输出），
# 且上游对 qwen3 / cohere_v2 后端不输出 progress 行，进度只能靠
# 「行活跃度」近似回报，停滞看门狗是唯一的挂死防线。
_PROC_STALL_TIMEOUT_SECS = 180

# 默认 crispasr 目录
_DEFAULT_CRISPASR_DIR = BASE_DIR / "crispasr"
# qwen3 ForcedAligner GGUF（FA 对齐器）文件名样式；与 app.py 的 _DEFAULT_MODEL_DIR
# 同口径放在模型目录，crispasr_dir 只作旧版兼容备援（issue #7）。
_ALIGNER_GLOB = "qwen3-forced-aligner-0.6b-*.gguf"
_DEFAULT_OV_MODEL_DIR = BASE_DIR / "ov_models"
# FireRedPunc（FireRedASR2 路径的标点恢复模型）文件名样式，与对齐器同置模型目录。
_FIRERED_PUNC_GLOB = "fireredpunc-*.gguf"
# 完整档大小下限（略低于上游字节数；q8_0 = 108,664,800 B），其它档按 50 MB 兜底
_FIRERED_PUNC_MIN_BYTES = {"fireredpunc-q8_0.gguf": 108_000_000}

# ── FireRedASR2-AED（--backend firered-asr）专用参数 ──────────────────────
# FireRedASR2-AED（FireRedTeam，1.1B）：Conformer 编码器 + 自回归解码器（核心
# 0.8.58 运行日志：decoder layers=16、beam=3、约 30ms/token），英文以大写语料
# 训练 → 输出全大写。与 Qwen／Cohere 路径的差异（0.8.58 实测）：
#   ① 原生不出标点 → 挂 FireRedPunc（--punc-model <gguf>）恢复；不显式指定时
#      crispasr 会自行联网拉取 fireredpunc 到 ~/.cache/crispasr，失败要等
#      WinHTTP/curl/wget 三路超时（实测白等 40 秒），故一律显式给路径或 none。
#   ② 无语言检测且 -l 缺省视为 auto → 会探测 ggml-tiny.bin；模型本身中英混说
#      免切换，直接 --lid-backend off，省掉探测。
#   ③ 模型输入上限 60 秒。实测核心默认也按 30 秒切片，这里仍显式 -ck 30 固定
#      下来（不依赖核心版本的默认值）；关键是 overlap=0 ＋ lcs-dedup=off：默认
#      3 秒重叠 + LCS 去重会在接缝留下重复短语（63 秒样本多出 35 个重复
#      token），零重叠时切点由核心落在窗尾的安静处（实测两次切点都落在语音
#      间隙），token 数与原文一致。
#   ④ 解码期间零输出：启动诊断十几行之后，到全部解码结束之前没有任何输出
#      （250 秒样本实测 70 秒里只有开头 10 秒有行；qwen3 则每片都印行、最大
#      间隔 4.7 秒）→ 固定 180 秒的停滞看门狗会误杀约 10 分钟以上的音频，该
#      后端改用按时长放宽的上限（_firered_stall_limit）并按时长估算进度。
# 字级时间轴：后端原生不输出 token 时间戳（t0=-1），必须挂 qwen3 ForcedAligner
# （-am -falign）才有字级时间轴 → FireRed 路径下 FA 是必需项。
# 输出走 -ojf（JSON）：分段 text 含标点、words 含对齐器时间戳，零重叠切片下两者
# 逐字一致（-osrt -ml 1 的 SRT 不带标点；-otxt 又会被 -ml 1 切成逐 token 一行）。
_FIRERED_CHUNK_ARGS = ["-ck", "30", "--chunk-overlap", "0", "--lcs-dedup", "off"]
_FIRERED_NO_TS_MSG = ("FireRedASR2 没有产生字级时间轴：需要时间轴对齐器"
                      "（qwen3 ForcedAligner GGUF，模型目录 ov_models/ 下）。")
# firered-asr 无输出上限：已知时长 → max(180, 3×时长 + 120)；未知时长 → 1 小时
_FIRERED_SILENT_LIMIT_UNKNOWN = 3600.0
# 进度估算用的 RTF 基线（实测 GTX 1660 SUPER / CUDA：0.28；Vulkan 与 CPU 偏慢，
# 估高一点只是让进度条先慢后快，不会误报）与模型加载常数
_FIRERED_RTF_GPU   = 0.35
_FIRERED_RTF_CPU   = 1.20
_FIRERED_LOAD_SECS = 6.0


def _find_firered_punc(*dirs: Path) -> Path | None:
    """依序在给定目录查找 FireRedPunc GGUF（模型目录 → crispasr 目录）。

    同目录有多档时优先 q8_0（本工具下载的档；Q4_K 上游注明会漏逗号），跳过
    imatrix 附件；并按大小排除 LFS 指针与残档——q8_0 完整档 108 MB，下到一半
    的文件交给 crispasr 只会加载失败。
    """
    seen: set[str] = set()
    cands: list[tuple[int, int, str, Path]] = []   # (非 q8_0, 目录次序, 名字, 路径)
    for di, d in enumerate(dirs):
        if not d:
            continue
        d = Path(d)
        try:
            key = str(d.resolve())
        except OSError:
            key = str(d)
        if key in seen:
            continue
        seen.add(key)
        for g in sorted(d.glob(_FIRERED_PUNC_GLOB)):
            if not g.is_file() or "imatrix" in g.name.lower():
                continue
            try:
                size = g.stat().st_size
            except OSError:
                continue
            floor = _FIRERED_PUNC_MIN_BYTES.get(g.name.lower(), 50 * 1024 * 1024)
            if size >= floor:
                cands.append((0 if "q8_0" in g.name.lower() else 1, di, g.name.lower(), g))
    if not cands:
        return None
    return min(cands)[3]


def _firered_stall_limit(audio_secs: float | None) -> float:
    """firered-asr 的「无输出」看门狗上限（秒）。

    该后端解码全程零输出（见 _FIRERED_CHUNK_ARGS 的说明④），沿用固定 180 秒会把
    约 10 分钟以上的正常解码误杀。已知音频时长 → max(180, 3×时长 + 120)：实测
    RTF 0.28，给到 3 倍实时仍无输出才判挂死；时长未知（取不到时长）→ 1 小时。
    """
    if not audio_secs or audio_secs <= 0:
        return float(_FIRERED_SILENT_LIMIT_UNKNOWN)
    return max(float(_PROC_STALL_TIMEOUT_SECS), 3.0 * float(audio_secs) + 120.0)


def _audio_secs(path: Path | str) -> float | None:
    """音频时长（秒）；取不到回 None（只影响看门狗上限与进度估算，不阻断转录）。"""
    try:
        import soundfile as sf
        info = sf.info(str(path))
        dur = float(info.duration)
        return dur if info.frames > 0 and dur > 0 else None
    except Exception:
        return None


def _find_aligner_gguf(*dirs: Path) -> Path | None:
    """依序在给定目录查找 qwen3 ForcedAligner GGUF（取第一个符合者）。

    调用端给的顺序是「模型目录 → crispasr 目录」：新版下载到模型目录，
    旧版留在核心目录的档仍能找到，不必重新下载。
    """
    seen: set[str] = set()
    for d in dirs:
        if not d:
            continue
        d = Path(d)
        try:
            key = str(d.resolve())
        except OSError:
            key = str(d)
        if key in seen:
            continue
        seen.add(key)
        for g in sorted(d.glob(_ALIGNER_GLOB)):
            if g.is_file():
                return g
    return None


# 本工具支持的 crispasr 后端（crispasr.exe `--backend`）：Qwen3-ASR、Cohere Transcribe 2
# 与 FireRedASR2-AED。OpenAI Whisper 系列（whisper 架构，省略 --backend 时的默认主路径）
# 已不再支持。
_SUPPORTED_BACKENDS = frozenset({"qwen3", "qwen3-1.7b", "cohere_v2", "firered-asr"})
# 自选外部 GGUF（issue #12）可在界面里手选的架构清单（有序；"auto"＝按文件名推断，
# 由 webview_backend 另行处理，不在此表内）。
CUSTOM_BACKENDS = ("qwen3-1.7b", "qwen3", "cohere_v2", "firered-asr")


def _infer_backend(model_path: Path | str) -> str:
    """依模型文件名推断 crispasr 后端（--backend）。

    CrispASR 是多后端 runtime，同一支 crispasr.exe 靠 `--backend` 切换模型架构。
    Qwen3-ASR GGUF 文件名含 'qwen3' → 走 qwen3 后端，1.7B 用 'qwen3-1.7b'；
    Cohere Transcribe 2 GGUF 文件名含 'cohere' → 走 cohere_v2 后端（需核心
    0.8.57+）；FireRedASR2-AED GGUF 文件名含 'firered-asr' → 走 firered-asr 后端
    （需核心 0.8.58+）。FireRedASR2-LLM（8B）CrispASR 没有实现，与其它无法
    识别的文件一样抛 ValueError：不让它落到 crispasr 默认的 whisper 主路径，
    也不会默默产生垃圾输出。自选外部 GGUF 文件名不规范时，调用端应让使用者
    显式指定 backend（load(backend=…)），不要依赖这里的推断。
    """
    name = Path(model_path).name.lower()
    if "firered" in name and "punc" not in name:
        if "llm" in name:
            raise ValueError(
                f"CrispASR 不支持 FireRedASR2-LLM：{Path(model_path).name}"
                "（仅支持 FireRedASR2-AED GGUF）")
        return "firered-asr"
    if "qwen3" in name:
        return "qwen3-1.7b" if "1.7b" in name else "qwen3"
    if "cohere" in name:
        return "cohere_v2"
    raise ValueError(
        f"无法按文件名推断模型架构（--backend）：{Path(model_path).name}"
        "（仅支持 Qwen3-ASR GGUF、Cohere Transcribe 2 GGUF 与 FireRedASR2-AED GGUF；"
        "自选外部 GGUF 请显式指定架构）")

# 调用端传入的 language（如 "Chinese" / "自动检测"）→ crispasr `-l` 语言代码
_LANG_MAP = {
    "自动检测": None, "auto": None, "": None,
    "Chinese": "zh", "中文": "zh", "Mandarin": "zh",
    "English": "en", "Japanese": "ja", "Korean": "ko",
    "Cantonese": "yue", "French": "fr", "German": "de",
    "Spanish": "es", "Portuguese": "pt", "Russian": "ru",
    "Arabic": "ar", "Thai": "th", "Vietnamese": "vi",
    "Indonesian": "id", "Malay": "ms",
}

# 本引擎对外宣告的常用语言清单（app.py 在 processor 为 None 时改用此清单）
SUPPORTED_LANGUAGES = [
    "Chinese", "English", "Japanese", "Korean", "Cantonese",
    "French", "German", "Spanish", "Portuguese", "Russian",
    "Arabic", "Thai", "Vietnamese", "Indonesian", "Malay",
]

# cohere_v2 后端（Cohere Transcribe 2）模型自身支持的语言代码——传不支持的
# 代码 crispasr 会直接报「language not supported by this model」（0.8.57 实测，
# 整次转录无输出），故挂 -l 前先过滤；不在清单内的语言改走模型原生自动检测。
_COHERE_V2_LANGS = frozenset({
    "zh", "en", "ja", "ko", "fr", "de", "es", "pt", "ar", "vi",
    "it", "nl", "pl", "el",
})


def _default_threads() -> int:
    """crispasr `-t` 的预设值。

    不给 -t 时 crispasr 只用 min(4, 核心数) 个线程，CPU 推理（CPU 版，或 GPU 后端
    载入失败而静默退回 CPU）明显吃亏；GPU 推理几乎不受线程数影响。实测（CPU
    推理 230s 音频）：4 核 8 线程笔记本 4→8 线程 20.9s→16.2s（超线程有益）；
    双路 128 线程服务器 16 线程最快，32／64 线程反而退回（同步开销）。故取逻辑
    核心数、上限 16。
    """
    return max(1, min(16, os.cpu_count() or 4))


def _find_exe(crispasr_dir: Path) -> Path | None:
    """在 crispasr 目录（含一层子文件夹）查找 crispasr.exe。"""
    direct = crispasr_dir / "crispasr.exe"
    if direct.exists():
        return direct
    for sub in crispasr_dir.glob("**/crispasr.exe"):
        return sub
    return None


def probe_crispasr_devices(crispasr_dir: str | Path) -> dict:
    """执行 `crispasr.exe --diagnostics` 并解析计算设备清单（含 GPU 内存）。

    走 CrispASR 自带的 `--diagnostics`（会列举 ggml 后端与设备后立即退出，
    不需模型/音频）。

    解析目标是 diagnostics 输出中的「registered devices」区块，例如：
        registered devices : 2
          [0] gpu    name=Vulkan0 desc=NVIDIA GeForce RTX 5090 mem=31418/32186 MiB id=0000:01:00.0
          [1] cpu    name=CPU desc=13th Gen Intel(R) Core(TM) i5-13500 mem=79978/98045 MiB id=?
    每行 → {'id','name','vram_free'(bytes),'backend','is_cpu'}；mem 为 free/total MiB。

    返回设备列表 dict：
      {devices(非CPU), all_devices(全部), raw, error, exit_code, exe_found}
    """
    crispasr_dir = Path(crispasr_dir)
    exe = _find_exe(crispasr_dir)
    diag: dict = {
        "devices": [], "all_devices": [], "raw": "",
        "error": None, "exit_code": None, "exe_found": bool(exe),
    }
    if not exe:
        diag["error"] = f"找不到 crispasr.exe：{crispasr_dir}"
        return diag
    try:
        result = subprocess.run(
            [str(exe), "--diagnostics"],
            capture_output=True, stdin=subprocess.DEVNULL, text=True,
            encoding="utf-8", errors="replace", timeout=15,
            cwd=str(exe.parent),
            creationflags=_CREATE_NO_WINDOW,
            startupinfo=_STARTUP_INFO,
        )
        output = (result.stdout or "") + (result.stderr or "")
        diag["raw"] = output
        diag["exit_code"] = result.returncode

        # 「registered devices」逐行：[idx] <type> name=.. desc=<名称> mem=free/total MiB id=..
        dev_re = re.compile(
            r"^\s*\[(\d+)\]\s+(\w+)\s+name=(\S+)\s+desc=(.+?)\s+mem=(\d+)/(\d+)\s*MiB",
            re.IGNORECASE)
        pending: list[dict] = []
        for line in output.splitlines():
            m = dev_re.match(line)
            if not m:
                continue
            kind = m.group(2).lower()            # gpu / cpu
            is_cpu = kind == "cpu"
            # 后端标签依设备名（name=CUDA0 → CUDA、Vulkan0 → VULKAN）推导，
            # 不再硬编码 VULKAN——CUDA 构建的 GPU 也曾被误标。
            tag = re.sub(r"[^A-Za-z]", "", m.group(3)).upper()
            pending.append({
                "id":        int(m.group(1)),
                "name":      m.group(4).strip(),                 # 人类可读名称
                "vram_free": int(m.group(5)) * 1024 * 1024,      # MiB → bytes
                "backend":   tag or ("CPU" if is_cpu else "GPU"),
                "is_cpu":    is_cpu,
            })

        # 备援：若无 registered devices 区块，改解析 ggml_vulkan 列举行
        #   「ggml_vulkan: 0 = NVIDIA GeForce RTX 5090 (NVIDIA) | uma: 0 | ...」
        if not pending:
            vk_re = re.compile(r"ggml_vulkan:\s*(\d+)\s*=\s*(.+?)\s*\((.+?)\)\s*\|")
            for line in output.splitlines():
                m = vk_re.match(line)
                if m:
                    pending.append({
                        "id": int(m.group(1)), "name": m.group(2).strip(),
                        "vram_free": 0, "backend": "VULKAN", "is_cpu": False,
                    })

        diag["all_devices"] = pending
        diag["devices"] = [d for d in pending if not d["is_cpu"]]
    except subprocess.TimeoutExpired:
        diag["error"] = ("crispasr.exe --diagnostics 逾时（15 秒）。"
                         "Vulkan 初始化可能卡在内置显卡。")
    except Exception as e:
        diag["error"] = f"{type(e).__name__}: {e}"
    return diag


# ── 与 CTC 对齐器不兼容的模型 ──────────────────────────────────────────
#   `qwen3-forced-aligner-0.6b` 是「把 vocabulary head 换成 5000 类 timestamp
#   head」的对齐器，其类别表是配著 Qwen3-ASR 的**简体**输出建立的。我们的管线
#   一直没事，是因为既有模型都吐简体、繁化发生在对齐**之后** —— 对齐器
#   永远只看到简体。
#
#   TEA-ASR 打破了这个隐含假设：它**原生输出繁体**，`询`／`会`／`湾` 这类字落在
#   对齐器的类别表外，对齐器就输出未映射的类别 ID，crispasr 直接把它渲染成私用
#   区字符（实测 `U+E000 + class_id`）→ 字幕出现乱码，时间轴也跟着对歪。
#   故这类模型一律不挂 `-falign`，改用后端自带的时间戳（较粗但正确）。
_FA_INCOMPATIBLE = ("tea-asr", "tea_asr")


def _fa_incompatible(model_path) -> bool:
    name = Path(model_path).name.lower()
    return any(k in name for k in _FA_INCOMPATIBLE)


# ── 非 ASCII 路径防线 ────────────────────────────────────────────────
# crispasr.exe 打开文件不走 Windows 的 UTF-16 API：命令行里任何含非 ASCII 字符的
# 路径（音频、模型、输出目录、程序自身）到了它那边都对不上盘上的文件。能纯 ASCII
# 表示的原样传；不能的换 8.3 短名（卷上开了才有）；短名也不行的，音频复制进纯
# ASCII 的临时目录，exe／模型等大文件改走纯 ASCII 别名（目录联接／硬链接，见
# _ascii_alias）；别名也建不出（跨卷且文件名含非 ASCII）才照原样传让它自己报错。
_SAFE_SUFFIX_RE = re.compile(r"\.[0-9A-Za-z]{1,8}")


def _is_ascii(s) -> bool:
    try:
        str(s).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _short_path(p) -> str | None:
    """Windows 8.3 短名；取不到 → None。

    只有当前 ANSI 代码页表示不了的字符才换成十六进制（en-US 系统上
    C:\\Users\\张三 → C:\\Users\\5F20~1）；中文系统上中文目录的短名仍是中文，
    所以返回值不保证是 ASCII——是否可用由 _ascii_path 判定。
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        fn = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
        fn.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
        fn.restype = wintypes.DWORD
        buf = ctypes.create_unicode_buffer(32768)
        n = fn(str(p), buf, len(buf))
    except Exception:
        return None
    return buf.value if n and buf.value else None


def _ascii_path(p) -> str | None:
    """路径的纯 ASCII 写法：本身就是 → 原字符串；否则试 8.3 短名；都不行 → None。"""
    s = str(p)
    if _is_ascii(s):
        return s
    short = _short_path(p)
    return short if short and _is_ascii(short) else None


# ── 非 ASCII 路径的第二道防线：纯 ASCII 别名 ─────────────────────────
#   8.3 短名取不到时（卷上关了 8.3 名、或中文系统上中文目录的短名仍是中文），
#   自选的外部模型几乎必然落在含中文的目录里（D:\模型\…）。给目标建一个纯
#   ASCII 的别名：文件名本身是 ASCII → 指向其所在目录的目录联接（junction，
#   免管理员权限、跨卷可用）；文件名也含非 ASCII → 同卷硬链接并换成 ASCII 名
#   （零拷贝）。别名集中放在纯 ASCII 临时目录的 stt_alias/ 下，进程退出时逐个
#   删链接本身（os.rmdir 对联接只删链接，不碰目标）。
_ALIAS_LINKS: list[str] = []          # 本进程建过的别名（链接路径），退出时清理
_ALIAS_HOOKED = False


def _cleanup_aliases() -> None:
    for link in list(_ALIAS_LINKS):
        try:
            os.rmdir(link)          # 目录联接：只删链接本身
        except OSError:
            try:
                os.unlink(link)     # 硬链接
            except OSError:
                pass
    _ALIAS_LINKS.clear()


def _alias_dir() -> Path | None:
    """纯 ASCII 的别名目录（纯 ASCII 临时目录下的 stt_alias/）；建不出 → None。"""
    base = ascii_tmpdir()
    if base is None:
        return None
    d = Path(base) / "stt_alias"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    global _ALIAS_HOOKED
    if not _ALIAS_HOOKED:
        _ALIAS_HOOKED = True
        atexit.register(_cleanup_aliases)
    return d


def _ascii_alias(p) -> str | None:
    """非 ASCII 路径的纯 ASCII 别名；路径本身是 ASCII 或建不出别名 → None。

    同一目标路径复用同一别名（键＝规范化后的目标路径），多次调用不会越建越多。
    别名指向的目标被移走后别名会失效：调用端拿到的是 crispasr 自己的「找不到
    文件」报错，与不给别名时一致。
    """
    s = str(p)
    if sys.platform != "win32" or _is_ascii(s):
        return None
    try:
        target = Path(p).resolve(strict=True)
    except OSError:
        return None
    d = _alias_dir()
    if d is None:
        return None
    key = uuid.uuid5(uuid.NAMESPACE_OID, str(target).lower()).hex[:12]

    def _drop_stale(link: Path) -> None:
        # 上次进程留下的坏链接（目标目录已删）：只摘链接，再重建
        try:
            if os.path.lexists(link):
                os.rmdir(link)
        except OSError:
            pass

    if _is_ascii(target.name):
        link = d / f"j_{key}"
        created = False
        try:
            if not link.exists():
                import _winapi
                _drop_stale(link)
                _winapi.CreateJunction(str(target.parent), str(link))
                created = True
        except (ImportError, OSError):
            link = None
        if link is not None:
            if created:
                _ALIAS_LINKS.append(str(link))
            return str(link / target.name)
    # 文件名本身含非 ASCII → 只能硬链接（同卷），换成 ASCII 名
    suffix = target.suffix if _SAFE_SUFFIX_RE.fullmatch(target.suffix) else ""
    link = d / f"h_{key}{suffix}"
    try:
        if not link.exists():
            os.link(target, link)
            _ALIAS_LINKS.append(str(link))
    except OSError:
        return None
    return str(link)


def _cli(p) -> str:
    """命令行里的文件路径参数：纯 ASCII 原样 → 8.3 短名 → ASCII 别名 → 原样。"""
    s = _ascii_path(p)
    if s is not None:
        return s
    return _ascii_alias(p) or str(p)


_ASCII_TMP_CACHE: list = []          # []=未探测；[str] 可用；[None] 找不到


def ascii_tmpdir() -> str | None:
    """纯 ASCII 的可写目录，给 crispasr.exe 的输入副本与输出文件用；找不到 → None。

    依次试系统临时目录与程序所在目录（各自含 8.3 短名形式）。用户名是中文时
    %TEMP% 就含非 ASCII 字符——旧的防线把音频副本复制进 %TEMP%，等于没防；
    输出文件更是从来没有防过。
    """
    if not _ASCII_TMP_CACHE:
        found = None
        for cand in (tempfile.gettempdir(), str(BASE_DIR)):
            d = _ascii_path(cand)
            if d is None:
                continue
            try:
                with tempfile.TemporaryDirectory(prefix="stt_probe_", dir=d):
                    pass
                found = d
                break
            except OSError:
                continue
        _ASCII_TMP_CACHE.append(found)
    return _ASCII_TMP_CACHE[0]


@contextlib.contextmanager
def _ascii_workspace(audio_path: Path):
    """with → (传给 crispasr 的音频路径, 工作目录)。

    工作目录在纯 ASCII 的临时目录里，放输出文件，必要时也放音频副本；退出时
    整目录清掉（旧实现复制失败时会留下一个 mkdtemp 目录）。
    """
    with tempfile.TemporaryDirectory(prefix="stt_crisp_", dir=ascii_tmpdir()) as td:
        work = Path(td)
        src = _ascii_path(audio_path)
        if src is None:
            # 副本只认 ASCII 扩展名：非 ASCII 扩展名与无扩展名同样换成 .flac
            suffix = (audio_path.suffix
                      if _SAFE_SUFFIX_RE.fullmatch(audio_path.suffix) else ".flac")
            try:
                copy = work / f"audio_{uuid.uuid4().hex[:8]}{suffix}"
                shutil.copyfile(audio_path, copy)
                src = str(copy)
            except OSError:
                src = str(audio_path)     # 复制不了 → 照原样传，让子进程报「找不到」
        yield src, work


# ── 实时分段：常驻 server 的薄客户端 ──────────────────────────────────
def _free_local_port() -> int:
    """取一个当前空闲的本地端口（crispasr --server 绑定用）。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# 句末标点后切行（录音页一句一行追加显示）。不切逗号，避免碎片化。
_RT_SENT_END = re.compile(r"(?<=[。！？!?；;])\s*|(?<=[.!?])\s+")


def _split_realtime_lines(text: str) -> list[str]:
    """整段识别文字 → 一句一行（空行丢弃）。"""
    t = (text or "").strip()
    if not t:
        return []
    return [p.strip() for p in _RT_SENT_END.split(t) if p and p.strip()]


def _realtime_segments_from_api(obj: dict) -> list[dict]:
    """server 的 JSON → segments_rich（[{'start','end','text','speaker','words'}]）。

    server 的 verbose_json 已带分段时间轴；没有 segments 时退回把 text 切句，
    时间轴留 0（录音页本来就用录音时钟盖时间，不依赖后端时间轴）。
    """
    out: list[dict] = []
    for s in (obj.get("segments") or []):
        try:
            start = float(s.get("start") or 0.0)
            end = float(s.get("end") or 0.0)
        except (TypeError, ValueError):
            start = end = 0.0
        for line in _split_realtime_lines(s.get("text") or ""):
            out.append({"start": start, "end": end, "text": line,
                        "speaker": None, "words": []})
    if out:
        return out
    return [{"start": 0.0, "end": 0.0, "text": line, "speaker": None, "words": []}
            for line in _split_realtime_lines(obj.get("text") or "")]


def _warn(msg: str) -> None:
    """尽力记日志：GUI 里走 applog；单测/CLI 无 applog 时退 stderr。"""
    try:
        from applog import log_warn
        log_warn(msg)
    except Exception:
        print(f"[crisp_engine] {msg}", file=sys.stderr)


class _CrispServer:
    """crispasr.exe `--server` 常驻进程的托管（实时分段专用）。

    为什么需要：录音页每说完一句就切一段上传，旧路径每段 spawn 一次
    crispasr.exe、模型每次重新上显存。实测（GTX 1660 SUPER / 核心 0.8.54）
    qwen3 Q8 固定开销 ≈2.35s，占出字延迟 ~90%；
    `--server` 只在启动时加载一次模型，POST /v1/audio/transcriptions 复用，
    单段回落到 ~0.2s（实测 0.17–0.23s）。

    生命周期归引擎：录音开始按需起，录音结束宽限若干秒再停（收尾段还要
    上传），换模型／批量转录前立即停——否则常驻模型与批量转录的一次性进程
    会各占一份显存（4GB 卡直接 OOM）。
    """

    def __init__(self, argv: list[str], cwd: str | Path):
        self._argv = list(argv)
        self._cwd = str(cwd)
        # RLock：start() 持锁等 /health，失败路径要调 stop()（同一把锁）——
        # 用普通 Lock 会在「起不来」这条路上自锁死，恰好让退路永远走不到。
        self._lock = threading.RLock()
        self._proc: "subprocess.Popen[str] | None" = None
        self._port = 0
        self._tail: deque = deque(maxlen=80)

    # ── 状态 ──
    @property
    def port(self) -> int:
        return self._port

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def tail(self, n: int = 6) -> str:
        return "　|　".join(list(self._tail)[-n:]) or "（无输出）"

    # ── 子进程输出泵：只留最近几行，失败时拿来报原因 ──
    def _pump(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                t = line.rstrip()
                if t:
                    self._tail.append(t)
        except Exception:
            pass

    # ── 启动 / 停止 ──
    def start(self, timeout: float = _SERVER_START_TIMEOUT_SECS) -> None:
        with self._lock:
            if self.alive():
                return
            port = _free_local_port()
            argv = self._argv + ["--server", "--host", "127.0.0.1", "--port", str(port)]
            self._proc = subprocess.Popen(
                argv, cwd=self._cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                bufsize=1, creationflags=_CREATE_NO_WINDOW, startupinfo=_STARTUP_INFO,
            )
            self._port = port
            threading.Thread(target=self._pump, name="crispasr-server-log",
                             daemon=True).start()
            try:
                self._wait_healthy(timeout)
            except BaseException:
                self.stop()
                raise

    def _wait_healthy(self, timeout: float) -> None:
        """轮询 /health 直到就绪；进程提前退出/超时都带上输出尾巴报错。"""
        deadline = time.monotonic() + max(1.0, float(timeout))
        url = f"http://127.0.0.1:{self._port}/health"
        while time.monotonic() < deadline:
            if not self.alive():
                raise RuntimeError(
                    "crispasr --server 启动即退出（这份核心可能不带 --server，"
                    f"或显存不足）。最后输出：{self.tail()}")
            try:
                with urllib.request.urlopen(url, timeout=2.0) as r:
                    body = json.loads(r.read().decode("utf-8", "replace"))
                if str((body or {}).get("status", "")).lower() in ("ok", "ready", "loaded"):
                    return
            except Exception:
                pass
            time.sleep(0.2)
        raise RuntimeError(
            f"crispasr --server 在 {timeout:.0f} 秒内未就绪"
            f"（模型可能仍在加载或卡在初始化）。最后输出：{self.tail()}")

    def transcribe_file(self, path: Path | str, fields: dict | None = None,
                        timeout: float = _SERVER_REQ_TIMEOUT_SECS) -> dict:
        """POST /v1/audio/transcriptions（multipart）→ 解析后的 JSON。"""
        if not self.alive():
            raise RuntimeError("crispasr 常驻服务已退出。")
        path = Path(path)
        boundary = "----sttcrisp" + uuid.uuid4().hex
        chunks: list[bytes] = []
        for k, v in (fields or {}).items():
            if v is None or v == "":
                continue
            chunks.append(f"--{boundary}\r\n".encode())
            chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
            chunks.append(str(v).encode("utf-8") + b"\r\n")
        chunks.append(f"--{boundary}\r\n".encode())
        # 文件名保留原扩展名（.webm 等容器由 crispasr 内部解码器判定）
        fname = f"seg{path.suffix or '.wav'}"
        chunks.append(
            f'Content-Disposition: form-data; name="file"; filename="{fname}"\r\n'
            .encode())
        chunks.append(b"Content-Type: application/octet-stream\r\n\r\n")
        chunks.append(path.read_bytes())
        chunks.append(b"\r\n")
        chunks.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/audio/transcriptions",
            data=b"".join(chunks),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = (e.read() or b"").decode("utf-8", "replace")[:300]
            except Exception:
                pass
            raise RuntimeError(
                f"crispasr 常驻服务返回 HTTP {e.code}：{detail or e.reason}") from None

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=_SERVER_STOP_GRACE_SECS)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        except Exception:
            pass


class CrispAsrEngine:
    """CrispASR 推理引擎（Qwen3-ASR / Cohere Transcribe 2，经 crispasr.exe 子进程）。

    文件转录：一次性子进程（`crispasr.exe -osrt -ml 1`，要字级时间轴与进度）。
    实时分段：常驻 `crispasr.exe --server`（见 _CrispServer），免去每段重新
    加载模型的固定开销；起不来时自动退回一次性子进程。
    """

    # use_aligner 做成 property：对齐器与模型不兼容时，**任何**调用端把它设成
    # True 都会被挡下（webview_backend.transcribe 每次转录都会依 UI 勾选重置，
    # 只在 load() 关掉是拦不住的）。
    @property
    def use_aligner(self) -> bool:
        return self._use_aligner

    @use_aligner.setter
    def use_aligner(self, v: bool):
        want = bool(v)
        if (getattr(self, "_backend", None) == "firered-asr"
                and getattr(self, "_aligner_path", None) is not None):
            want = True      # FireRedASR2 的字级时间轴只能来自对齐器，不接受关闭
        self._use_aligner = want and not getattr(self, "_fa_blocked", False)

    def _lang_code(self, language: str | None) -> str | None:
        """界面语言名 → crispasr 语言代码，并按后端能力过滤。

        cohere_v2 只接受模型支持的 14 语，传不支持的语言码 crispasr 直接报错
        （整次转录无输出，0.8.57 实测）→ 改传 None 走模型原生自动检测；
        qwen3 系后端原样传递（Cantonese=yue 等）；firered-asr 一律不传：模型
        本身中英／方言混说免切换，-l 缺省反而触发 LID 探测（见 _build_cmd）。
        """
        if self._backend == "firered-asr":
            return None
        code = _LANG_MAP.get(language, None) if language else None
        if (code and self._backend == "cohere_v2"
                and code not in _COHERE_V2_LANGS):
            return None
        return code

    def __init__(self):
        self._use_aligner = False
        self._fa_blocked  = False
        self.ready       = False
        self._lock       = threading.Lock()
        # 取消事件：webview_backend.cancel() 置位 → _run_streaming 杀子进程。
        # 每次转录前由调用端 clear（见 webview_backend.transcribe）。
        self.cancel_event = threading.Event()
        # 界面兼容标志
        self.processor   = None    # None → app.py 改用 SUPPORTED_LANGUAGES
        self.diar_engine = None
        # 时间轴对齐（FA）：用 qwen3 ForcedAligner GGUF + crispasr `-am <gguf> -falign`，
        # 以 CTC 对齐器的字级时间轴覆盖后端自带（较粗）的时间戳。gguf 存在才启用；
        # 否则退回后端 native 时间轴（仍可用，仅较不精确）。
        # 标志真伪性供 app.py 共享 FA 流程判断（use_aligner=勾选、_fa_bin=模型就绪）。
        self.use_aligner   = False
        self.aligner       = False
        self._fa           = False
        self._fa_bin       = None   # FA gguf 路径（真值＝就绪）
        self._aligner_path = None   # Path: qwen3-forced-aligner-*.gguf
        self._fa_mode      = None   # 自选外部 GGUF 的对齐器三态覆写：None / "on" / "off"
        self._punc_path    = None   # Path: fireredpunc-*.gguf（仅 FireRedASR2 路径使用）
        self._firered_rtf  = None   # float: firered-asr 上次实测耗时比（秒／秒音频）
        # 执行状态
        self._exe        = None    # Path: crispasr.exe
        self._model_path = None    # Path: Qwen3-ASR / Cohere / FireRedASR2 .gguf
        self._backend    = None    # crispasr 后端：qwen3 / qwen3-1.7b / cohere_v2 / firered-asr（load 时定）
        self._device_id  = 0       # GPU device id
        self._gpu_backend = "vulkan"  # --gpu-backend；None＝纯 CPU（挂 -ng）
        self._threads    = _default_threads()  # crispasr -t
        # 实时分段常驻服务（见 _CrispServer）：录音期间按需起、之后复用。
        # server_mode=False 或核心不支持 --server 时退回一次性 spawn。
        self.server_mode = True
        self._srv: "_CrispServer | None" = None
        self._srv_failed = False    # 起过一次失败就不再重试（旧核心没有 --server）
        self._srv_lock   = threading.Lock()

    # ══ 加载 ══════════════════════════════════════════════════════════

    def load(self, model_path: Path, crispasr_dir: Path = None,
             device_id: int = 0, cb=None, aligner_path: Path = None,
             backend: str | None = None, gpu_backend: str | None = "vulkan",
             cpu_threads: int = 0, punc_path: Path = None,
             fa_mode: str | None = None):
        """验证 crispasr.exe 与模型存在即可（子程序模式无常驻加载）。

        model_path：Qwen3-ASR / Cohere Transcribe 2 / FireRedASR2-AED 的 GGUF 路径（必填）。
        自选外部 GGUF（issue #12）同样从这里进：路径随意、文件名不限，只要
        backend 指定正确（或文件名能被推断）。

        aligner_path：qwen3 ForcedAligner GGUF；None 时自动在模型目录（ov_models）
        与 crispasr_dir 内查找（模型目录优先）。
        找到 → 启用 FA（process_file 加 `-am <gguf> -falign`）；找不到 → 退回
        后端 native 时间轴。**FireRedASR2-AED 例外**：它原生不输出 token 时间戳
        （0.8.58 实测 t0=-1），字级时间轴只能来自对齐器 → 缺对齐器直接报错，
        不接受降级。

        backend：crispasr 后端名（qwen3 / qwen3-1.7b / cohere_v2 / firered-asr）。
        None 时依模型文件名自动推断（qwen3*.gguf→qwen3-1.7b、cohere*.gguf→
        cohere_v2、firered-asr*.gguf→firered-asr）；无法识别的文件抛 ValueError。

        gpu_backend：crispasr.exe 的 `--gpu-backend`（vulkan / cuda）。传 None
        代表这份核心是 CPU 版或使用者选了纯 CPU 推理 → 改挂 `-ng`。调用端应
        依「实际安装的加速版本」给值（downloader.crispasr_gpu_backend）。

        cpu_threads：crispasr 的 `-t`；0＝自动（_default_threads），>0＝指定。
        与 OpenVINO 引擎共用 settings 的 cpu_threads 键。

        punc_path：FireRedPunc GGUF（仅 FireRedASR2 路径使用；None 时自动在模型
        目录与 crispasr_dir 内查找，仍找不到则 `--punc-model none`——不出标点）。

        fa_mode：对齐器开关的三态覆写（自选外部 GGUF 用）。None＝沿用自动行为
        （依文件名挡掉与对齐器不兼容的模型、找到对齐器就开）；"on"＝强制挂
        aligner_path，忽略文件名判断（自选了与该模型配套的对齐器时用；aligner_path
        缺失直接报错）；"off"＝不挂对齐器、用后端自带时间轴（微调模型原生输出
        繁体等非简体文字时用；firered-asr 后端的字级时间轴只能靠对齐器，off 报错）。
        """
        def _s(msg):
            if cb:
                cb(msg)

        if fa_mode not in (None, "on", "off"):
            raise ValueError(f"不支持的 fa_mode：{fa_mode}（可选 auto / on / off）")
        self._fa_mode = fa_mode

        crispasr_dir = Path(crispasr_dir) if crispasr_dir else _DEFAULT_CRISPASR_DIR
        _s("查找 CrispASR 可执行文件…")
        exe = _find_exe(crispasr_dir)
        if exe is None:
            raise FileNotFoundError(
                f"找不到 crispasr.exe（已搜索 {crispasr_dir}）。\n"
                "请将 CrispASR Vulkan 版解压到 crispasr/ 目录。"
            )
        self._exe = exe

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"找不到模型文件：{model_path}")
        self._model_path = model_path
        self._device_id  = int(device_id)
        self._gpu_backend = gpu_backend or None
        self._threads    = int(cpu_threads) if cpu_threads and cpu_threads > 0 \
            else _default_threads()
        # 后端：显式指定优先，否则依模型文件名自动推断；只接受本工具支持的几种
        self._backend    = backend or _infer_backend(model_path)
        if self._backend not in _SUPPORTED_BACKENDS:
            raise ValueError(
                f"不支持的 CrispASR 后端：{self._backend}"
                f"（支持：{', '.join(sorted(_SUPPORTED_BACKENDS))}）")

        # ── FireRedASR2：标点恢复模型（FireRedPunc）────────────────────────
        self._punc_path = None
        if self._backend == "firered-asr":
            pp = (Path(punc_path) if punc_path
                  else _find_firered_punc(_DEFAULT_OV_MODEL_DIR, crispasr_dir))
            if pp and pp.exists():
                self._punc_path = pp
                _s(f"FireRedPunc 标点模型就绪（{pp.name}）")
            else:
                _s("未找到 FireRedPunc 标点模型 → 本次输出不带标点")

        # ── 检测 FA 对齐器 GGUF（有则默认启用）──────────────────────────
        #   先判断这颗模型能不能用对齐器（见 _FA_INCOMPATIBLE 的说明）；不能用
        #   就整条 FA 关掉，避免对齐器吐出私用区乱码并把时间轴对歪。
        #   fa_mode 是自选外部 GGUF 的显式覆写（issue #12）：on＝无视文件名判断
        #   强制挂指定对齐器；off＝明确不挂。
        if fa_mode == "off" and self._backend == "firered-asr":
            raise FileNotFoundError(
                "FireRedASR2-AED 的字级时间轴只能来自对齐器，对齐器不能设为「不使用」。")
        self._fa_blocked = (_fa_incompatible(model_path) if fa_mode is None
                            else fa_mode == "off")
        if fa_mode is None and self._fa_blocked:
            _s("此模型原生输出繁体，与 CTC 对齐器不兼容 → 禁用字级对齐，"
               "改用后端自带时间轴")
        if fa_mode == "on" and aligner_path and not Path(aligner_path).exists():
            raise FileNotFoundError(f"找不到指定的时间轴对齐器 GGUF：{aligner_path}")
        ap = (Path(aligner_path) if aligner_path
              else _find_aligner_gguf(_DEFAULT_OV_MODEL_DIR, crispasr_dir))
        if ap and ap.exists() and not self._fa_blocked:
            self._aligner_path = ap
            self._fa_bin   = ap          # 真值＝FA 就绪
            self.use_aligner = True      # 默认开（缺文件则维持 False，退回 native）
            self.aligner   = True
            self._fa       = True
            _s(f"FA 对齐器就绪（{ap.name}）")
        else:
            if self._backend == "firered-asr":
                raise FileNotFoundError(
                    "FireRedASR2-AED 需要时间轴对齐器才能产生字级时间轴，但找不到"
                    f" qwen3 ForcedAligner GGUF（已搜索 {_DEFAULT_OV_MODEL_DIR}、"
                    f"{crispasr_dir}）。请回模型页重新加载以自动下载对齐器。")
            self._aligner_path = None
            self._fa_bin   = None
            self.use_aligner = False
            self.aligner   = False
            self._fa       = False

        self.ready = True
        _fa_tag = "  + FA" if self._aligner_path else ""
        _gpu_tag = (self._gpu_backend or "cpu").upper()
        _s(f"就绪（CrispASR / {_gpu_tag} / {self._backend}  {model_path.name}{_fa_tag}）")

    # ══ FireRedASR2 专用参数（文件转录与常驻 server 同口径）═════════════════
    def _firered_args(self) -> list[str]:
        """firered-asr 后端的固定参数：显式切片、关 LID 探测、显式标点模型。"""
        cmd = list(_FIRERED_CHUNK_ARGS) + ["--lid-backend", "off"]
        cmd += ["--punc-model", _cli(self._punc_path) if self._punc_path else "none"]
        return cmd

    # ══ 实时分段：常驻 --server（免每段重新加载模型）════════════════════

    def _server_argv(self) -> list[str]:
        """常驻 server 的启动参数（模型/后端/设备/调优与 _build_cmd 同口径）。

        `--server` 后的 --host/--port 由 _CrispServer.start() 追加（端口动态取，
        避免与其它实例/端口占用冲突）。-fa/-nf/-bo 1 是启动期解码默认值，
        与文件转录那条命令保持同一套速度/质量取舍。
        """
        cmd = [_cli(self._exe), "-m", _cli(self._model_path)]
        # 本工具支持的模型皆非 whisper 架构 → 必须显式指定 --backend，crispasr 才用对
        # 解码路径（省略时走默认的 whisper 主路径，与这些模型不符）。
        cmd += ["--backend", self._backend]
        if self._gpu_backend:
            cmd += ["--gpu-backend", self._gpu_backend, "-dev", str(self._device_id)]
        else:
            cmd += ["-ng"]
        cmd += ["-t", str(self._threads), "-fa", "-nf", "-bo", "1"]
        if self._backend == "firered-asr":
            cmd += self._firered_args()
        return cmd

    def _ensure_server(self, timeout: float | None = None) -> "_CrispServer | None":
        """取常驻 server（必要时启动）。失败→记一次并永久退回 spawn，返回 None。"""
        if not getattr(self, "server_mode", True) or not self._exe or not self._model_path:
            return None
        with self._srv_lock:
            if self._srv is not None and self._srv.alive():
                return self._srv
            if self._srv_failed:
                return None
            srv = _CrispServer(self._server_argv(), self._exe.parent)
            try:
                srv.start(timeout if timeout is not None else _SERVER_START_TIMEOUT_SECS)
            except Exception as e:
                self._srv_failed = True
                _warn(f"crispasr 常驻服务启动失败，实时分段改用一次性进程：{e}")
                return None
            self._srv = srv
            return srv

    def prepare_realtime(self) -> None:
        """录音开始：后台预热常驻 server（失败静默，分段时自然退回 spawn）。"""
        if not getattr(self, "server_mode", True) or self._srv_failed:
            return
        threading.Thread(target=self._ensure_server, name="crispasr-server-warm",
                         daemon=True).start()

    def release_realtime(self) -> None:
        """停掉常驻 server（录音结束／换模型／开始批量转录前调用，给显存让位）。"""
        with self._srv_lock:
            srv, self._srv = getattr(self, "_srv", None), None
        if srv is not None:
            srv.stop()

    def transcribe_realtime(self, audio_path, language: str | None = None,
                            context: str | None = None) -> TranscribeResult:
        """单段音频 → 文字（录音页实时出字；不产字幕文件、不做字级对齐）。

        ── 为什么改走常驻服务（2026-11 实测，GTX 1660 SUPER / 核心 0.8.54）──
        旧路径每段 spawn 一次 crispasr.exe，模型每次都重新上显存：qwen3 Q8
        固定开销 ≈2.35s，占实时出字延迟 ~90%。`--server`
        只加载一次模型，同样的 2s 音频单段实测 0.17–0.23s。
        服务起不来（旧核心无 --server／显存不足）时自动退回一次性 spawn，
        行为与改动前一致，不会因为常驻失败而丢字。
        """
        def _polish(segs):
            """FireRedASR2：英文全大写 → 常规大小写、CJK 旁半角标点 → 全角。"""
            if self._backend != "firered-asr":
                return segs
            for s in segs:
                s["text"] = _firered_polish(s.get("text", ""))
            return [s for s in segs if s.get("text")]

        srv = self._ensure_server()
        if srv is not None:
            try:
                obj = srv.transcribe_file(audio_path, {
                    # 语言名 → crispasr 语言代码（含后端能力过滤，见 _lang_code）；
                    # None = 自动检测（沿用服务端设置）
                    "language": self._lang_code(language),
                    "prompt": ((context or "").strip()[:500] or None),
                    "response_format": "verbose_json",
                })
                segs = _polish(_realtime_segments_from_api(obj))
                return TranscribeResult(
                    segments_rich=segs,
                    diag=None if segs else "未识别到语音内容。")
            except Exception as e:
                # 单次失败不永久禁用：停掉可惜的坏进程，本段退回 spawn，
                # 下一段再试常驻（服务器崩溃/显存回收等情况能自愈）。
                _warn(f"常驻服务转录失败，本段退回一次性进程：{e}")
                with self._srv_lock:
                    bad, self._srv = self._srv, None
                if bad is not None:
                    bad.stop()
        text = self._realtime_spawn_text(audio_path, language, context)
        segs = _polish(_realtime_segments_from_api({"text": text}))
        return TranscribeResult(segments_rich=segs,
                                diag=None if segs else "未识别到语音内容。")

    def _realtime_spawn_text(self, audio_path, language, context) -> str:
        """一次性子进程的实时转录（常驻不可用时的后备，行为同旧实现）。

        音频路径同样过非 ASCII 防线（常驻服务走 HTTP 上传字节，没有这个问题；
        这条后备路径是把路径交给 crispasr.exe 的）。
        """
        with _ascii_workspace(Path(audio_path)) as (src, work):
            out_base = work / "seg_out"
            cmd = self._build_cmd(Path(src), out_base, language,
                                  word_level=False, context=context)
            with self._lock:
                try:
                    subprocess.run(
                        cmd, capture_output=True, stdin=subprocess.DEVNULL,
                        creationflags=_CREATE_NO_WINDOW, startupinfo=_STARTUP_INFO,
                        timeout=_RT_PROC_TIMEOUT_SECS,
                    )
                except subprocess.TimeoutExpired:
                    raise RuntimeError(
                        f"crispasr.exe 实时转录超时（>{_RT_PROC_TIMEOUT_SECS}s），"
                        "已终止子进程。请检查显卡驱动或改用 CPU 版本。")
            txt = out_base.with_suffix(".txt")
            return (txt.read_text(encoding="utf-8", errors="replace").strip()
                    if txt.exists() else "")

    # ══ 子程序命令建构（★ 由你定夺：speed/quality 取舍）═════════════════

    def _build_cmd(self, audio_path: Path, out_base: Path,
                   language: str | None, word_level: bool = True,
                   context: str | None = None) -> list[str]:
        """组合 crispasr.exe 命令行参数。

        ───────────────────────────────────────────────────────────────
        ★ 学习贡献点：这里是整个引擎唯一有「设计取舍」的地方。
          我们在 2026-06-17 的实测（Breeze-ASR-26 q5_0 / Vulkan / 126s 台语
          新闻）数据如下，请据此决定默认参数：

            设置                 fallback  时间    RTF     质量
            默认(-bo5+fallback)   129      142s   0.84x   人名最准
            -bo 2(保留fallback)    50       47.5s  2.65x   质量平平
            -nf -bo 1(关fallback)   0        3.6s  ~35x    几乎不损(推荐)

          可用的相关标志：
            -nf            关闭温度 fallback（避免难段反复重解码，最大提速）
            -bo N          best-of 候选数（1=贪婪最快；默认 5）
            -bs N          beam size（默认 greedy）
            -fa            flash attention（Vulkan 上安全，建议开）

        固定部分（已帮你写好）：模型、语言、Vulkan 设备、输出格式、静音。
        word_level=True 时加 `-ml 1` → 字符级时间轴（喂共享分行器，与 Qwen
        路径统一）；word_level=False（实时模式）→ 纯文字。
        你只需把速度/质量相关标志填入 `tuning`（约 1–4 个元素）。
        ───────────────────────────────────────────────────────────────
        """
        cmd = [
            _cli(self._exe),
            "-m", _cli(self._model_path),
        ]
        # 本工具支持的模型皆非 whisper 架构 → 必须显式指定 --backend，crispasr 才用对
        # 解码路径（省略时走默认的 whisper 主路径，与这些模型不符）。统一 dispatch
        # 路径（--backend）不出 progress 行，进度由 _run_streaming 以行活跃度模拟。
        # 语言检测（LID）交给 crispasr 自己：现行核心经 qwen3 模型输出直接判定语言
        # （0.8.58 实测 `detected 'zh' via model output`，auto_download=false、不下载
        # 任何模型），cohere_v2 则是模型原生 probe——本工具不再挂 --lid-model。
        cmd += ["--backend", self._backend]
        # 加速版本：Vulkan／CUDA 走 --gpu-backend + 设备 id；CPU 版挂 -ng
        # （CPU 版核心没有 ggml-vulkan/cuda DLL，硬给 --gpu-backend 会启动失败）
        if self._gpu_backend:
            cmd += ["--gpu-backend", self._gpu_backend,
                    "-dev", str(self._device_id)]
        else:
            cmd += ["-ng"]
        # CPU 线程数：不给 -t 时 crispasr 只用 min(4, 核心数)，见 _default_threads
        cmd += ["-t", str(self._threads)]
        cmd += [
            "-of", _cli(out_base),       # 输出文件名（不含副文件名）
            "-np",                        # 不印多余消息
        ]
        lang_code = self._lang_code(language)
        is_firered = self._backend == "firered-asr"
        if is_firered:
            # FireRedASR2 走 JSON（-ojf）：分段 text 带标点、words 带对齐器时间戳
            # （见 _FIRERED_CHUNK_ARGS 的说明）。解码期间没有输出，进度由
            # _run_streaming 按音频时长估算。
            cmd += ["-ojf"] if word_level else ["-otxt"]
            cmd += self._firered_args()
        elif word_level:
            # -ml 1 → 每段一字（字符级时间轴），等价于 FA 的字级输出
            # -pp → 打印「progress = NN% (x/N slices)」，供流式解析驱动进度条
            cmd += ["-osrt", "-ml", "1", "-pp"]
        else:
            cmd += ["-otxt"]

        if lang_code:
            cmd += ["-l", lang_code]

        # 识别提示（hint）→ --prompt 初始提示（偏置解码的用词与风格；crispasr 的
        # 通用标志）。qwen3 系后端实测接受该标志、不回显提示内容（2026-10 本地
        # 0.8.4x 验证）。crispasr 的 --context/--prompt 只接到 qwen3 等后端，
        # firered-asr 不在其列，不传。
        # 截断到 500 字：提示最多占 n_text_ctx/2，过长会挤掉正文上下文。
        if context and not is_firered:
            cmd += ["--prompt", str(context).strip()[:500]]

        # ── 时间轴对齐（FA）：用 qwen3 ForcedAligner GGUF 覆盖后端 native 时间戳 ──
        # 仅文件模式（word_level）需要精确字级时间轴；实时模式只取文字故不挂。
        #   -am <gguf>  加载 CTC 对齐器模型
        #   -falign     强制改用对齐器的字级时间轴（即使后端自带）
        # 注意：此处 -fa 是 flash-attn、-falign 才是 force-aligner，两者并存不冲突。
        if word_level and self.use_aligner and self._aligner_path:
            cmd += ["-am", _cli(self._aligner_path), "-falign"]

        # 速度/质量取舍（实测决策，2026-06-17）：
        #   -fa  flash attention（Vulkan 安全）；-nf 关闭温度 fallback
        #   → 126s 台语新闻 142s→3.6s（0.84x→~35x），质量几乎不损。
        #   保留 fallback 虽人名略准但慢 40 倍、无法批量处理，故默认关闭。
        tuning: list[str] = ["-fa", "-nf"]

        cmd += tuning
        cmd.append(str(audio_path))
        return cmd

    # ══ 流式执行 crispasr.exe，解析 -pp 进度 → 驱动进度条 ═══════════════════
    def _run_streaming(self, cmd: list[str], progress_cb=None,
                       audio_secs: float | None = None) -> int:
        """以 Popen 流式读 crispasr 输出，解析「progress = NN%」实时回报进度。

        crispasr 一次处理整档（内部切 N 个 slice）。本工具使用的 qwen3 / cohere_v2
        后端经 `--backend` 统一路径运行，**不输出 progress 行**（0.8.38/0.8.42
        实测）——此前 qwen3 长档转录进度条恒为 0%，使用者以为卡死、关窗取消
        （反馈实录）。故这里加「行活跃度」回报：qwen3 路径下每收到一行输出就
        小幅推进模拟进度（对数逼近 90%，永不触顶），至少让使用者看到「在动」。

        取消支持：cancel_event（threading.Event）置位时终止子进程并抛
        RuntimeError("已取消")——读取循环阻塞在 proc.stdout 上时靠 cancel_watch
        线程兜底杀进程，避免「点了取消却要等下一行输出才生效」。

        停滞看门狗：超过 _PROC_STALL_TIMEOUT_SECS 没有任何新输出行 → 视为
        挂死（Vulkan 初始化卡死等），杀掉子进程并抛错，避免永久持有
        self._lock 把整个引擎卡死。

        audio_secs：音频时长（秒），仅 firered-asr 用得到——该后端解码全程零输出
        （250 秒样本实测 70 秒里只有开头 10 秒有行），固定 180 秒会误杀长音频：
        看门狗上限按时长放宽（_firered_stall_limit），进度改按「已用时 ÷ 估算
        总时长」推进（封顶 95%，真实输出到来前不报 100%）。时长未知 → 退回
        固定 1 小时上限与行活跃度进度。
        """
        import time as _time
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            bufsize=1, creationflags=_CREATE_NO_WINDOW, startupinfo=_STARTUP_INFO,
        )
        proc_started = _time.monotonic()
        pat = re.compile(r"progress\s*=\s*(\d+)\s*%")
        tail: list[str] = []      # 末尾输出（崩溃原因诊断用）
        cancel_event = getattr(self, "cancel_event", None)
        is_qwen = (self._backend or "").startswith("qwen3")
        is_firered = self._backend == "firered-asr"
        stall_limit = float(_PROC_STALL_TIMEOUT_SECS)
        est_total: float | None = None      # firered 估算总耗时（秒）
        if is_firered:
            stall_limit = _firered_stall_limit(audio_secs)
            if audio_secs and audio_secs > 0:
                est_total = (audio_secs * max(self._firered_rtf_est(), 1e-3)
                             + _FIRERED_LOAD_SECS)
        # 行活跃度进度：输出行数 → 模拟百分比（对数逼近 90）。
        # qwen3 无 progress 行但每片都印行；firered-asr 只在时长未知时才退回此法
        # （它的行全在最后才出来，按时长估算才有意义）。
        sim_progress = is_qwen or (is_firered and est_total is None)
        sim_base = 0

        def _cancel_watch():
            # proc.stdout 无输出的整段时间里，读取循环不醒来；由独立线程
            # 负责在取消或停滞时杀掉子进程，让读取循环立刻收到 EOF。
            while True:
                if cancel_event.wait(timeout=_PROC_STALL_TIMEOUT_SECS):
                    # 置位 = 用户取消 → 立刻杀进程。旧实现这里直接 return（注释
                    # 写着「杀进程」却没有杀）：子进程不出新行的整段时间里（长音频
                    # 解码、Vulkan 初始化），点了取消要干等到下一行输出才生效。
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    return
                # 超时未取消：若读取循环长时间无新输出 → 判挂死
                if _time.monotonic() - last_line_t.v > stall_limit:
                    stall_flag[0] = True
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    return

        class _V:
            __slots__ = ("v",)
            def __init__(self, v): self.v = v

        last_line_t = _V(_time.monotonic())
        stall_flag = [False]

        watcher = None
        if cancel_event is not None:
            watcher = threading.Thread(target=_cancel_watch, daemon=True)
            watcher.start()

        # firered-asr 的估算进度：每秒看一次已用时 ÷ 估算总耗时（封顶 95%）。
        # 解码期间没有别的进度来源；输出行到来后真实收尾很快，不会再回退。
        ticker = None
        tick_stop = threading.Event()

        def _firered_tick():
            last_pct = -1
            while not tick_stop.wait(1.0):
                if proc.poll() is not None:
                    return
                frac = min(0.95, (_time.monotonic() - proc_started) / est_total)
                pct = int(frac * 95)
                if pct != last_pct:
                    last_pct = pct
                    try:
                        progress_cb(pct, 100, f"CrispASR 转录中…（按时长估算 {pct}%）")
                    except Exception:
                        tick_stop.set()

        if est_total is not None and progress_cb:
            ticker = threading.Thread(target=_firered_tick, daemon=True)
            ticker.start()
        cancelled = False
        try:
            for line in proc.stdout:
                last_line_t.v = _time.monotonic()
                t = line.rstrip()
                if t:
                    tail.append(t)
                    if len(tail) > 15:
                        tail.pop(0)
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                m = pat.search(line)
                if m and progress_cb:
                    p = int(m.group(1))
                    # 上限 99：留「完成」给写档后的最终回报，避免 100% 却还在写字幕
                    progress_cb(min(99, p), 100, f"CrispASR 转录中… {p}%")
                elif progress_cb and sim_progress:
                    # 无真实进度的后端 → 行活跃度近似
                    # （每行 +ε，对数逼近 90%）
                    sim_base += 1
                    p = int(90 * (1 - 2.718281828 ** (-sim_base / 40)))
                    if p > 0:
                        progress_cb(min(90, p), 100, "CrispASR 转录中…（模型运行中，暂无精确进度）")
            # 循环正常结束（无更多输出）后再查一次：cancel_watch 杀掉进程时
            # EOF 与置位几乎同时发生，最后一行之后才置位的场景在此捕获。
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
        finally:
            try:
                proc.wait(timeout=_PROC_SHUTDOWN_GRACE_SECS)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            # 管道显式关闭：抛异常（含「已取消」）时栈帧被 traceback 引用，proc 不随
            # 作用域结束而回收，读端句柄会一直占到下次垃圾回收。
            proc.stdout.close()
            tick_stop.set()
            if ticker is not None:
                ticker.join(timeout=1.5)
            if watcher is not None:
                # 收尾：确保 watcher 不挂在未置位的 event 上（正常结束时）
                cancel_event.set()
                watcher.join(timeout=1)
                # 复位：切片转录逐片调 process_file，而调用端只在入口 clear
                # 一次；置位残留会让第 2 片起刚启动就被 watch 线程判「已取消」
                # 杀掉。每次运行结束时复位，保证下次启动是干净状态。
                cancel_event.clear()
        if cancelled:
            raise RuntimeError("已取消。")
        if stall_flag[0]:
            detail = "　|　".join(tail[-5:]) if tail else "（无输出）"
            raise RuntimeError(
                f"crispasr.exe 超过 {int(stall_limit)} 秒无任何输出，疑似挂死，已终止。"
                f"最后输出：{detail}\n"
                "请检查显存是否充足、加速版本是否与显卡匹配，或改用 CPU 推理版本重试。")
        if proc.returncode != 0:
            detail = "　|　".join(tail[-5:]) if tail else "（无输出）"
            raise RuntimeError(
                f"crispasr.exe 异常退出（返回码 {proc.returncode}）：{detail}\n"
                "请检查显存是否充足、加速版本是否与显卡匹配，"
                "或改用 CPU 推理版本重试。")
        if is_firered and audio_secs and audio_secs > 0:
            # 记下实测 RTF，供下一次（批量／切片）的进度估算校准
            self._firered_rtf = max(0.05, (_time.monotonic() - proc_started) / audio_secs)
        return proc.returncode

    def _firered_rtf_est(self) -> float:
        """firered-asr 的耗时估算基数（秒／秒音频）：上次实测值加 10% 余量，没有则按加速版本取基线。"""
        last = getattr(self, "_firered_rtf", None)
        if last:
            return float(last) * 1.1
        return _FIRERED_RTF_GPU if self._gpu_backend else _FIRERED_RTF_CPU

    # ══ 文件转录 → SRT（字级时间轴 → 共享分行器，与 Qwen 路径统一）════════

    def process_file(self, audio_path: Path, progress_cb=None,
                     language: str | None = None, context: str | None = None,
                     diarize: bool = False, n_speakers: int | None = None,
                     original_path: Path | None = None,
                     out_format: str | None = None) -> Path | None:
        """音频 → SRT，返回 SRT 路径（None=无输出）。

        流程：crispasr `-ml 1` 取字符级时间轴 → 解析 → 共享的
        `_ts_chatllm_to_subtitle_lines` 分行（含孤儿合并）。

        说话者分离（diarize）：用与后端无关的外部 ONNX（diar_engine，CPU）取得
        说话者段落，再依时间把每行字幕指派给对应说话者。qwen3 / cohere_v2 /
        firered-asr 后端皆适用——crispasr 单次出字级时间轴 × diar 段落，零额外
        子程序。需先由上层（webview_backend._ensure_diarization / app.py）把
        diar_engine 挂上。
        context（hint）经 --prompt 传给 crispasr（见 _build_cmd；firered-asr 无此机制）。
        FireRedASR2 走 -ojf JSON（带标点原文 + 对齐器时间戳），见 _parse_firered_json。

        返回 TranscribeResult（output=字幕路径；None=未产出）。
        """
        audio_path = Path(audio_path)
        if progress_cb:
            progress_cb(0, 1, "CrispASR 转录中…")

        # 非 ASCII 路径防线：crispasr.exe 对含非 ASCII 字符的路径（含目录）报
        # 「input file not found」——其内部文件打开不走 Windows UTF-16 API。
        # 音频与输出都放进 _ascii_workspace（短名优先、复制兜底，见其说明）。
        # diar_audio：说话者分离仍用原路径（soundfile 支持 Unicode；临时副本
        # 在转录结束即删，diarization 若再用它会静默失败）。
        diar_audio = audio_path
        is_firered = self._backend == "firered-asr"
        firered_items: list[tuple[str, float, float]] = []
        firered_raw = ""
        with _ascii_workspace(audio_path) as (src, work):
            out_base = work / "crisp_out"
            cmd = self._build_cmd(Path(src), out_base, language,
                                  word_level=True, context=context)
            # FireRedASR2 解码期间零输出：时长决定看门狗上限与进度估算（取不到也不阻断）
            audio_secs = _audio_secs(src) if is_firered else None
            with self._lock:
                self._run_streaming(cmd, progress_cb, audio_secs=audio_secs)
            if is_firered:
                # FireRedASR2 走 JSON：分段 text（带标点）+ words（对齐器时间戳）
                js_tmp = out_base.with_suffix(".json")
                if not js_tmp.exists():
                    return TranscribeResult()
                firered_items, firered_raw = _parse_firered_json(
                    js_tmp.read_text(encoding="utf-8", errors="replace"))
            else:
                srt_tmp = out_base.with_suffix(".srt")
                if not srt_tmp.exists():
                    return TranscribeResult()
                raw = srt_tmp.read_text(encoding="utf-8", errors="replace")

        if is_firered:
            # FireRedASR2：_parse_firered_json 已给出「不带标点的 token + 带标点的
            # 原文」，与 Qwen 的 FA 路径同一契约（标点只当切点、空白仅分隔拉丁词）。
            if not firered_items:
                return TranscribeResult()
            lines5 = _ts_chatllm_to_subtitle_lines(
                firered_items, firered_raw, 0.0, None,
                break_on_space=False, with_words=True,
            )
            if not lines5:
                return TranscribeResult()
            lines = [(s, e, t, sp) for (s, e, t, sp, _w) in lines5]
            return self._finish_lines(diar_audio, lines, lines5, diarize, n_speakers,
                                      progress_cb, out_format, original_path)

        # ── 依后端选对「断句契约」 ──
        #   标点（各后端统一，与 OpenVINO 路径 _split_to_lines 相同、中英文一致）：
        #     标点只当切行点、不进字幕行。qwen3／对齐器的标点粘在词尾（"so," "間："），
        #     cohere_v2 的标点可能是独立 token（"Americans" "," "ask"）；两种都剔出
        #     items、只留 raw_text 当切点——否则独立标点会沦为下一行开头
        #     （", ask not"）、被空格拼成 "country ."；粘连标点则让分行器错过切点
        #     （「開放時間：早上…五」+「點。」）。
        #   qwen3 系：break_on_space=False——空白仅分隔拉丁词，不切行。
        #   cohere_v2：break_on_space=True——以空白标记的语句边界视同切点。
        #   _fa_blocked 的内插路径维持原契约（标点随字内插、行首标点移回前行）。
        is_qwen = (self._backend or "").startswith("qwen3")
        fa_blocked = getattr(self, "_fa_blocked", False)
        ts_items, raw_text = _parse_srt_words(raw, drop_punct=(is_qwen or not fa_blocked),
                                              strip_attached=not fa_blocked)
        if not ts_items:
            return TranscribeResult()
        if fa_blocked:
            # 没有对齐器时 `-ml 1` 对 qwen3 后端无效，每个 item 会是一整段长文字，
            # 共享分行器便无从断句（实测整段可达 60 秒）。这里把长 item 依字符
            # **等时内插**摊成字符级，让分行器照常做标点切行／MAX_CHARS 保护。
            # 内插时间轴当然不如 CTC 对齐精准，但在「粗到不能看」与「约略正确」
            # 之间，后者对字幕明显有用；且段落起止仍是后端给的真实时间。
            ts_items = _interpolate_chars(ts_items)

        lines5 = _ts_chatllm_to_subtitle_lines(
            ts_items, raw_text, 0.0, None,
            break_on_space=not is_qwen, with_words=True,
        )
        if not lines5:
            return TranscribeResult()
        if fa_blocked:
            lines5 = _fix_leading_punct(lines5)
        lines = [(s, e, t, sp) for (s, e, t, sp, _w) in lines5]
        return self._finish_lines(diar_audio, lines, lines5, diarize, n_speakers,
                                  progress_cb, out_format, original_path)

    def _finish_lines(self, diar_audio, lines, lines5, diarize, n_speakers,
                      progress_cb, out_format, original_path) -> TranscribeResult:
        """分行之后的共同收尾：说话者分离 → 字级结果 → 写出字幕（各后端共用）。"""
        # 说话者分离（外部 ONNX，与后端无关）：依时间中点指派每行说话者。
        # diarize 只重新指派 speaker、不增减行，故与 lines5 一一对应 → 可 zip 并回字级。
        if diarize and self.diar_engine is not None and getattr(self.diar_engine, "ready", False):
            lines = self._apply_diarization(diar_audio, lines, n_speakers, progress_cb)

        # 字级结果：speaker 取 diarize 后的 lines，words 取 lines5
        rich = [
            {"start": a[0], "end": a[1], "text": a[2], "speaker": a[3], "words": b[4]}
            for a, b in zip(lines, lines5)
        ]

        # 共享写出层：依全域设置（或 out_format 覆盖）产出 .srt 或 .txt。
        ref = original_path if original_path is not None else diar_audio
        out = write_transcript(ref, lines, out_format)
        if progress_cb:
            progress_cb(1, 1, "完成")
        return TranscribeResult(output=out, segments_rich=rich)

    def _apply_diarization(self, audio_path, lines, n_speakers, progress_cb=None):
        """把每行字幕依时间中点指派给 diar_engine 检测到的说话者。

        lines:  [(start, end, text, None), ...]（_ts_chatllm_to_subtitle_lines 产出）
        返回：  [(start, end, text, "说话者N"), ...]；失败/无段落时原样返回。
        """
        try:
            from audio_io import load_audio_16k_mono
            if progress_cb:
                progress_cb(1, 1, "说话者分离中…")
            audio, _ = load_audio_16k_mono(Path(audio_path), SAMPLE_RATE)
            segs = self.diar_engine.diarize(audio, n_speakers=n_speakers)
        except Exception as _e:
            try:
                from applog import log_warn
                log_warn(f"说话者分离失败，字幕保持无说话者标签："
                         f"{type(_e).__name__}: {_e}")
            except Exception:
                pass
            return lines
        if not segs:
            return lines

        def _spk_at(s: float, e: float) -> str:
            # 重叠最长的说话者段（跨界行不再随机归给中点一侧）；无交集取最近段
            return _assign_speaker_by_overlap(s, e, segs)

        return [(s, e, txt, _spk_at(s, e)) for (s, e, txt, _spk) in lines]

    # ══ 实时/单段转录 → 纯文字 ═════════════════════════════════════════

    def transcribe(self, audio: np.ndarray, max_tokens: int = 300,
                   language: str | None = None, context: str | None = None) -> str:
        """16kHz float32 音频 → 文字（旧接口；保留给既有的 ndarray 调用端）。

        录音页现在走 `transcribe_realtime`（可选常驻 --server）。这里落地成
        临时 wav 后同样交给它，两条入口共用一条实现，不再各留一套 spawn。
        """
        import soundfile as sf
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "seg.wav"
            sf.write(str(wav), audio, SAMPLE_RATE)
            res = self.transcribe_realtime(wav, language=language, context=context)
        return "\n".join(s["text"] for s in (res.segments_rich or []))


# ── SRT 解析 / 写入（模块层工具）──────────────────────────────────────

def _srt_ts_to_sec(ts: str) -> float:
    """'00:00:01,560' → 1.56 秒。"""
    ts = ts.strip().replace(".", ",")
    hms, _, ms = ts.partition(",")
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s) + (int(ms) / 1000.0 if ms else 0.0)


def _fix_leading_punct(lines5: list[tuple]) -> list[tuple]:
    """把「以标点开头」的字幕行，其开头标点移回前一行行尾。

    只发生在无对齐器的内插路径：crispasr 的每个 SRT 区块各自结束，区块边界刚好
    落在标点前时，该标点就成了下一行的开头（「，直询台上」）。标点属于前一句，
    移回去即可。首行的开头标点没有前一行可归，直接去掉。
    """
    out: list[tuple] = []
    for (s, e, t, spk, w) in lines5:
        lead = ""
        while t and t[0] in _PUNCT:
            lead, t = lead + t[0], t[1:]
        if lead and out:
            ps, pe, pt, pspk, pw = out[-1]
            out[-1] = (ps, pe, pt + lead, pspk, pw)
        if t:
            out.append((s, e, t, spk, w))
    return out


def _interpolate_chars(items: list[tuple[str, float, float]]
                       ) -> list[tuple[str, float, float]]:
    """把「一段长文字 + 起止时间」摊成字符级（等时内插）。

    只处理长度 > 1 的 item；已是单字符的原样保留，故对本来就有字级时间轴的
    路径（挂了 FA）调用也不会有副作用。
    """
    out: list[tuple[str, float, float]] = []
    for text, s, e in items:
        n = len(text)
        if n <= 1:
            out.append((text, s, e))
            continue
        step = (e - s) / n if e > s else 0.0
        for i, ch in enumerate(text):
            out.append((ch, s + step * i, s + step * (i + 1)))
    return out


# 数字内的连接符（3.5／1,250／9:30）不是句界。-ml 1 会把它们拆成独立 token
# （"3" "." "5"），剔除标点、切行之前须先并回同一个数字——否则中文行会把
# "增长了3" "." "5%" 拼成「增长了35%」，英文行则切成 "3" / "5"。
_NUM_JOINERS = frozenset(".,:")
# 依附在数字上的符号：货币在前（$1,250）、百分号在后（50%）。
_CURRENCY = frozenset("$€£¥")


def _merge_number_tokens(toks: list[list]) -> list[list]:
    """把被 `-ml 1` 拆开的数字 token 并回一个。

    toks：[[lead_ws, text, start, end], ...]（text 已去首尾空白；"" 为纯空白块）
    规则：
      • 「…3」「.」「5…」或「…3.」「5…」→ 3.5（小数点、时间冒号接任意位数）
      • 千分位逗号只接「恰好 3 位数」→ 1,250；「3」「,」「5」视为列举，不并
      • 「$」「1」→ $1；对齐器把货币符号粘在前词尾（"for$" "1"）→ 移到数字前
      • 「50」「%」→ 50%
    """
    def _digits_ok(joiner: str, t: str) -> bool:
        if not t[:1].isdigit():
            return False
        if joiner != ",":
            return True
        return len(t) >= 3 and t[:3].isdigit() and not t[3:4].isdigit()

    toks = [list(t) for t in toks]
    out: list[list] = []
    i = 0
    while i < len(toks):
        cur = toks[i]
        while i + 1 < len(toks):
            t, nxt = cur[1], toks[i + 1]
            nt = nxt[1]
            if (t[-1:].isdigit() and len(nt) == 1 and nt in _NUM_JOINERS
                    and i + 2 < len(toks) and _digits_ok(nt, toks[i + 2][1])):
                cur[1] = t + nt + toks[i + 2][1]          # 「3」「.」「5」
                cur[3] = toks[i + 2][3]
                i += 2
            elif (len(t) >= 2 and t[-1] in _NUM_JOINERS and t[-2].isdigit()
                    and _digits_ok(t[-1], nt)):
                cur[1] = t + nt                            # 「3.」「5」
                cur[3] = nxt[3]
                i += 1
            elif t and all(c in _CURRENCY for c in t) and nt[:1].isdigit():
                cur[1] = t + nt                            # 「$」「1」
                cur[3] = nxt[3]
                i += 1
            elif t[-1:].isdigit() and nt == "%":
                cur[1] = t + nt                            # 「50」「%」
                cur[3] = nxt[3]
                i += 1
            elif len(t) >= 2 and t[-1] in _CURRENCY and nt[:1].isdigit():
                toks[i + 1] = [nxt[0], t[-1] + nt, nxt[2], nxt[3]]
                cur[1] = t[:-1]                            # 「for$」「1」→「for」「$1」
                break
            else:
                break
        out.append(cur)
        i += 1
    return out


def _strip_edge_punct(t: str) -> str:
    """去掉粘在词首尾的标点（so, → so、間： → 間）；数字内部的 . , : 保留（3.5）。"""
    i, j = 0, len(t)
    while i < j and t[i] in _PUNCT:
        i += 1
    while j > i and t[j - 1] in _PUNCT:
        j -= 1
    return t[i:j]


# ── FireRedASR2 路径：-ojf JSON → 字级时间轴 + 带标点原文 ──────────────────
# FireRedASR2-AED 以大写英文语料训练 → 输出英文全大写（上游 GGUF 说明注明），
# 字幕里需还原常规大小写；FireRedPunc 只有 5 个类别（空格／，／。／？／！），
# 中英混排时中文侧也会落半角 "," "."，紧贴 CJK 的半角逗号／句点统一成全角，
# 观感与 Qwen 路径一致。
_CJK_CHAR_RE  = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_EN_WORD_RE   = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_EN_SENT_END  = frozenset(".!?。！？…")
_EN_CLAUSE_CONT = frozenset(",，;；、:：")
# 常见缩略语：全大写才是正常写法，还原大小写时保留（只收无歧义的；IT／HR／ID
# 这类与普通词撞脸的不收，否则 "IT WORKS" 会保留成 "IT works"）
_EN_ACRONYMS  = frozenset({
    "AI", "API", "CEO", "CPU", "CTO", "DNA", "EU", "EXE", "FAQ", "GPU", "HTML",
    "HTTP", "HTTPS", "LCD", "LED", "NATO", "NASA", "OK", "PC", "PDF", "TV", "UK",
    "UN", "URL", "USA", "USB",
})
_MIN_TOKEN_SPAN_MS = 10


def _firered_truecase(text: str, at_start: bool = True) -> str:
    """英文全大写文本 → 常规大小写（句首与 I 大写，常见缩略语保留，其余小写）。

    at_start：这段文字是否起于句首。切片接缝处起于句中的分段要传 False，否则
    接缝后第一个词会被当成句首大写（"…TALKING | WORKS OFFLINE" → "Works"）。
    只在该段文本没有任何小写 ASCII 字母时才需要（即模型确为全大写输出）；
    调用端据此判定，未来核心若改为混合大小写输出，不会被误改。
    """
    def _sub(m: "re.Match[str]") -> str:
        w = m.group(0)
        low = w.lower()
        prev = text[:m.start()].rstrip()
        if w in _EN_ACRONYMS:                       # 先于句首判定："AI IS" → "AI is"
            return w
        if (prev and prev[-1] in _EN_SENT_END) or (not prev and at_start):
            return low.capitalize()
        if low == "i" or low.startswith("i'"):
            return "I" + w[1:].lower()
        return low
    return _EN_WORD_RE.sub(_sub, text)


def _firered_ends_sentence(text: str) -> bool:
    """这段文字之后是否起新句（决定下一段的首词算不算句首）。

    只有以「续接类」标点（, ， ; ； 、 : ：）收尾才算句中：下一个切片接着写。
    没有收尾标点时按新句处理——切点落在语音间隙，绝大多数确实是新句，只是
    FireRedPunc 没给上一片补句号；若一律当句中，这类片头的 "HELLO" 会变小写。
    """
    t = str(text or "").rstrip()
    return (not t) or t[-1] not in _EN_CLAUSE_CONT


def _firered_normalize_punct(text: str) -> str:
    """FireRedPunc 输出的标点规整。

    ① 紧贴 CJK 字符的半角逗号／句点 → 全角（数字内部的 3.5 不受影响）；
    ② FireRedPunc 常不补空格（"RECOGNITION,IT WORKS" "GPU.IT"）→ 补一个空格，
       分行器与英文观感都正常：
         · , ! ? 后直接跟字母 → 补空格（这三个符号不会出现在词／数字内部）；
         · . 后直接跟**大写**字母 → 补空格（还原大小写后句首词必为大写；
           "www.example.com" 这类小写串、小数 "3.5" 不受影响）。
    须在还原大小写**之后**调用：",it" 在全大写原文里是 ",IT"，无法与缩写区分。
    """
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        prev = text[i - 1] if i > 0 else ""
        nxt = text[i + 1] if i + 1 < n else ""
        if ch in ",." and prev and _CJK_CHAR_RE.match(prev):
            ch = "，" if ch == "," else "。"
        elif (nxt.isascii() and nxt.isalpha()
              and (ch in ",!?" or (ch == "." and nxt.isupper()))):
            out.append(ch)
            out.append(" ")
            continue
        out.append(ch)
    return "".join(out)


def _firered_polish(text: str, at_start: bool = True) -> str:
    """FireRedASR2 文本后处理：英文全大写还原常规大小写 ＋ CJK 旁半角标点转全角。

    文件转录（_parse_firered_json）与实时分段（transcribe_realtime）共用，
    两条出口观感一致。已是混合大小写的文本不碰大小写（只做标点宽度）。
    """
    t = str(text or "")
    if not any(ch.isascii() and ch.islower() for ch in t):
        t = _firered_truecase(t, at_start)
    return _firered_normalize_punct(t)


def _firered_fill_missing_ts(items: list[list]) -> None:
    """就地把没有时间戳的 token 依前后有效邻居线性内插（首尾按每字 0.2 秒外推）。

    items 元素为 [token, start_s|None, end_s|None]。全部缺失时抛 RuntimeError。
    内插出的每个 token 至少 10ms；邻居时间倒挂时按等长处理，不让内插倒退。
    """
    valid = [k for k, it in enumerate(items) if it[1] is not None]
    if not valid:
        raise RuntimeError(_FIRERED_NO_TS_MSG)
    for k, it in enumerate(items):
        if it[1] is not None:
            continue
        prev_v = max((v for v in valid if v < k), default=None)
        next_v = min((v for v in valid if v > k), default=None)
        if prev_v is not None and next_v is not None:
            a = items[prev_v][2]
            b = max(items[next_v][1], a)
            step = (b - a) / (next_v - prev_v)
            it[1], it[2] = a + step * (k - prev_v), a + step * (k - prev_v + 1)
        elif prev_v is not None:
            base = items[prev_v][2] + 0.2 * (k - prev_v - 1)
            it[1], it[2] = base, base + 0.2
        else:
            base = items[next_v][1] - 0.2 * (next_v - k)
            it[1], it[2] = base, base + 0.2
        it[1] = max(0.0, it[1])
        it[2] = max(it[1] + _MIN_TOKEN_SPAN_MS / 1000.0, it[2])


def _parse_firered_json(json_text: str) -> tuple[list[tuple[str, float, float]], str]:
    """解析 crispasr -ojf 输出（FireRedASR2 路径）。

    返回 (ts_items, raw_text)：
        ts_items : [(token, start_s, end_s), ...]——中文单字、英文整词；token 取自
                   分段 text（英文已还原大小写），与分行器要定位的原文一致
        raw_text : 各分段 text（含标点）以空格相接；分行器在标点处切行，
                   英文大小写／中文标点宽度已在此规范化
    words 的时间戳来自对齐器（offsets 毫秒）；缺失者按邻居内插，全部缺失则报错
    （没有对齐器就没有可用的字级时间轴）。
    """
    try:
        data = json.loads(json_text)
    except Exception as e:
        raise RuntimeError(f"FireRedASR2 输出的 JSON 无法解析：{e}") from e
    segs = (data or {}).get("transcription") or []
    rows: list[list] = []
    raw_parts: list[str] = []
    sent_start = True       # 跨分段携带：切片接缝落在句中时，下一段首词不算句首
    for seg in segs:
        text = str((seg or {}).get("text") or "")
        if not text.strip():
            continue
        text = _firered_polish(text, at_start=sent_start)
        sent_start = _firered_ends_sentence(text)
        low = text.lower()
        pos = 0
        for w in ((seg or {}).get("words") or []):
            wt = str((w or {}).get("text") or "")
            if not wt:
                continue
            off = (w or {}).get("offsets") or {}
            s_ms, e_ms = off.get("from"), off.get("to")
            if s_ms is None or e_ms is None or s_ms < 0:
                t0, t1 = (w or {}).get("t0"), (w or {}).get("t1")
                if t0 is None or t1 is None or t0 < 0:
                    s_ms = e_ms = None
                else:
                    s_ms, e_ms = t0 * 10, t1 * 10
            j = low.find(wt.lower(), pos)
            if j >= 0:
                tok = text[j:j + len(wt)]
                pos = j + len(wt)
            else:
                tok = wt
            if s_ms is None:
                rows.append([tok, None, None])
            else:
                s = s_ms / 1000.0
                e = max(e_ms, s_ms + _MIN_TOKEN_SPAN_MS) / 1000.0
                rows.append([tok, s, e])
        raw_parts.append(text)
    if not rows:
        return [], ""
    _firered_fill_missing_ts(rows)
    return [(r[0], float(r[1]), float(r[2])) for r in rows], " ".join(raw_parts)


def _parse_srt_words(srt_text: str, drop_punct: bool = False,
                     strip_attached: bool = False
                     ) -> tuple[list[tuple[str, float, float]], str]:
    """解析 `-ml 1` 字符级 SRT。

    返回 (ts_items, raw_text)：
        ts_items : [(char, start_s, end_s), ...]（不含空白项）
        raw_text : 字符对接，并在后端以空白标记的「语句边界」处保留一个空白，
                   供分行器 break_on_space 在语句边界切行。

    drop_punct=True：标点字符只保留在 raw_text 当「切点」，**不**进 ts_items ——
    这正是 OpenVINO 路径的契约（items=内容词、标点仅在 raw_text；英文／中文
    统一，见 app._split_to_lines）。crispasr `-ml 1` 会把标点也输出成独立字符段
    （标点为独立 token 的后端："Americans" "," "ask"），若放进 items 会让断句器的
    raw_text 指标双重前进、标点沦为下一行开头（", ask not"），故需在此剔除。同时
    把被拆开的数字并回（3 . 5 → 3.5，见 _merge_number_tokens），免得小数点被当切点。

    strip_attached=True：标点粘在词尾的 token（qwen3／对齐器："so," "間："）也
    剥掉词首尾标点再进 items；raw_text 仍保留完整 token，切点照常生效。
    """
    tokens: list[list] = []                 # [lead_ws, text, start, end]
    # 正规化换行（crispasr SRT 为 CRLF），再以空行切块
    blocks = srt_text.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n\n")
    for block in blocks:
        rows = block.split("\n")
        tl_idx = next((i for i, r in enumerate(rows) if "-->" in r), None)
        if tl_idx is None:
            continue
        a, _, b = rows[tl_idx].partition("-->")
        try:
            s = _srt_ts_to_sec(a)
            e = _srt_ts_to_sec(b)
        except (ValueError, IndexError):
            continue
        raw = "".join(rows[tl_idx + 1:])    # 不 strip，保留前导空白
        tokens.append([raw[:1].isspace(), raw.strip(), s, e])
    if drop_punct:
        tokens = _merge_number_tokens(tokens)

    items: list[tuple[str, float, float]] = []
    raw_parts: list[str] = []
    for lead, token, s, e in tokens:
        if token == "":
            raw_parts.append(" ")           # 纯空白块 = 语句边界
            continue
        if lead:                            # 字符前带空白 = 边界 + 字符
            raw_parts.append(" ")
        raw_parts.append(token)             # 标点一律进 raw_text（供切点检测）
        if drop_punct and all(ch in _PUNCT for ch in token):
            continue                        # 纯标点：只当切点，不进 items
        if strip_attached:
            token = _strip_edge_punct(token)
        items.append((token, s, e))
    return items, "".join(raw_parts)


