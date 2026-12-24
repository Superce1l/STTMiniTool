"""webview_backend.py — WebView 共享后端逻辑（与窗口/传输无关）

把「状态 / 设置 / 设备 / 端点 / 转录」等业务逻辑集中于此，重用既有
ASREngine。不依赖 pywebview，也不依赖 HTTP —— 可被 webview_server
（桌面）直接调用，亦可被测试直接 import 验证。

设计原则：
  • 不碰 GUI、不碰 socket；纯函数式后端。
  • transcribe() 以 progress_cb(pct:int, status:str) 回报进度，由上层
    （HTTP 层）转成 SSE 或其他通道推给前端。
  • 模型较重 → load() 设计成可在背景线程调用。
"""
from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import app as core          # 重用 ASREngine / 常数 / 诊断函数（__main__ guard 保护）
from engine_types import TranscribeResult
from settings_store import SettingsStore
from transcription_service import TranscribeService

BASE_DIR = Path(__file__).resolve().parent


def _truthy(v) -> bool:
    """设置值的宽松布尔：只有真正的 True / 1 / "1" / "true" / "yes" / "on" 算开。

    安全相关开关（如「允许证书不受信任」）不能直接 bool(v)——手改成字符串
    "false" 会被当成开。
    """
    if v is True:
        return True
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v == 1
    return isinstance(v, str) and v.strip().lower() in ("1", "true", "yes", "on")


class ModelDownloadError(RuntimeError):
    """模型／核心文件的**下载阶段**失败（网络、证书、完整性校验、磁盘、锁）。

    与「引擎本身起不来」分开：下载失败说明取文件这条路不通，换引擎也不会
    好，更不该改下使用者没选的另一套模型——_load_worker 据此只报错、不换
    路线（issue #13）。cert_untrusted=True 表示是证书验证被拒，界面可给出
    「仅此一次」入口。
    """

    def __init__(self, msg: str, cert_untrusted: bool = False):
        super().__init__(msg)
        self.cert_untrusted = bool(cert_untrusted)


def _download_error_text(label: str, e: BaseException) -> str:
    """下载异常 → 给人看的一句话：是哪个文件、什么原因。

    downloader 自己的策略错误（证书不受信任、哈希不符、下载中断）本来就是
    完整的句子，原样保留；urllib 的原生异常只有「<urlopen error …>」「HTTP
    Error 404」这类机器味，改成「原因」短句。
    """
    import urllib.error
    if isinstance(e, urllib.error.HTTPError):
        reason = f"服务器返回 HTTP {e.code}" + (f"（{e.reason}）" if e.reason else "")
    elif isinstance(e, urllib.error.URLError):
        reason = f"无法连接：{getattr(e, 'reason', None) or e}"
    elif isinstance(e, TimeoutError):          # socket.timeout 在 3.10+ 即它的别名
        reason = "连接超时"
    else:
        reason = str(e).strip() or type(e).__name__
        if "。" not in reason and len(reason) > 160:   # 一长串没有句读的原文
            reason = reason[:160] + "…"
    return f"下载{label}失败：{reason}"


def _is_cert_untrusted(e: BaseException) -> bool:
    """这次失败是不是「证书不受信任、且没有哈希保护」被拒（TlsUntrustedError）。"""
    if isinstance(e, ModelDownloadError):
        return e.cert_untrusted
    try:
        import downloader as _dl
        return isinstance(e, _dl.TlsUntrustedError)
    except Exception:
        return False


# platform.processor() 的原样（「Intel64 Family 6 Model 165 Stepping 5, GenuineIntel」）：
# 拿到这种串等于没拿到名称
_CPU_RAW_ID_RE = re.compile(r"Family \d+ Model \d+")


def _tidy_cpu_name(raw: str) -> str:
    """CPU 名称整理成任务管理器那样：「Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz」
    →「Intel Core i7-10700 @ 2.90GHz」。去掉注册商标记与 @ 前的 CPU，压缩空白。"""
    name = re.sub(r"\((?:R|TM|C)\)", "", raw, flags=re.IGNORECASE)
    for mark in ("®", "™"):                  # 新一些的固件用 Unicode 形式写商标
        name = name.replace(mark, "")
    name = re.sub(r"\s+CPU(?=\s*@)", "", name)
    return " ".join(name.split())


def _registry_cpu_name() -> str:
    """Windows 注册表里的处理器名称串（系统「关于」页显示的那个）；读不到回空串。"""
    if sys.platform != "win32":
        return ""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0] or "").strip()
    except OSError:
        return ""


def _cpu_model_name(probe_desc: str | None = None, registry: str | None = None) -> str:
    """给人看的 CPU 名称，如「Intel Core i7-10700 @ 2.90GHz」。

    platform.processor() 在 Windows 上给的是 PROCESSOR_IDENTIFIER（「Intel64
    Family 6 Model 165 Stepping 5, GenuineIntel」）——那是给程序区分架构用的，
    不该出现在模型页上。依次取：注册表里的名称 → probe_desc（CrispASR
    diagnostics 的 CPU 行）→ platform.processor()。registry 仅供测试注入。
    """
    import platform
    raw = _registry_cpu_name() if registry is None else registry
    if not raw or _CPU_RAW_ID_RE.search(raw):
        raw = (probe_desc or "").strip() or platform.processor()
    return _tidy_cpu_name(raw) or "CPU"


# ── 模型目录（拆分为 model_catalog.py；此处兼容再导出全部符号）────────
# tests/ 与 cli_mode 仍从 webview_backend 导入 _MODEL_CATALOG 等。
from model_catalog import (_ENGINE_OV, _ENGINE_CASR, _MODEL_CATALOG,
                           _QWEN_CASR_QUANT_LABEL, _QWEN_JA_CASR_QUANT_LABEL,
                           _COHERE2_QUANT_LABEL, _COHERE2_NANO_QUANT_LABEL,
                           _FIRERED2_QUANT_LABEL,
                           _MODEL_NOTES, _sanitize_tag,
                           _QWEN_CASR_MODELS, _QWEN_CASR_NOTE, _qwen_casr_dl,
                           _COHERE_CASR_MODELS, _COHERE_CASR_NOTE, _cohere2_dl,
                           _FIRERED_CASR_MODELS, _FIRERED_CASR_NOTE, _firered2_dl,
                           _CUSTOM_CASR_LABEL, _CUSTOM_CASR_MODELS,
                           _COMMON_LANGS)

# ── 长音频 FFmpeg 切片转录（纯函数层拆分为 slicing.py）────────────────
# 切片计划、重叠区合并去重、SRT 解析、跨片说话者匹配等构件见 slicing.py；
# 本模块保留调度层（_transcribe_sliced）并兼容再导出，tests/ 不受影响。
#
# 说话者分离是「与后端无关的外部 ONNX」(diarize.py / DiarizationEngine)：
# OpenVINO 与 CRISPASR(Qwen/Cohere) 皆支持——前者 process_file 内置 use_diar 分支，
# 后者由 crisp_engine._apply_diarization 依时间指派。diar_engine 由 _ensure_diarization 挂上。
from slicing import (_SLICE_THRESHOLD_SECS, _SLICE_WINDOW_SECS,
                     _SLICE_OVERLAP_SECS, _SLICE_MEM_BUDGET_FRAC,
                     _SLICE_MEM_PER_SEC, _SLICE_WINDOW_MIN_SECS,
                     _avail_phys_bytes, _slice_window_secs, _ffprobe_duration,
                     _slice_plan, _merge_sliced_segments,
                     _SPK_MATCH_SIM, _match_speaker, _srt_ts_to_sec,
                     _parse_srt, parse_srt_to_segments, _rich_to_segments)


# 跨片说话者匹配阈值 _SPK_MATCH_SIM / _match_speaker：见 slicing.py（兼容再导出）。


class WebBackend(TranscribeService):
    """桌面 WebView 的后端。HTTP 层（webview_server）持有一个实例。

    转录编排（transcribe / _transcribe_sliced / ffmpeg 就绪）继承自
    transcription_service.TranscribeService；本类持有全部共享状态并负责
    模型加载、设置、历史与队列管理。
    """

    def __init__(self, on_event=None):
        """on_event(event:str, payload:dict)：状态/进度推送回调（可选）。"""
        self.engine = core.ASREngine()
        self._loaded = False
        self._load_err = None
        self._load_err_meta = None       # 失败原因的结构化标记（errorKind / certUntrusted）
        self._load_notices = []          # 本次加载里的非致命退路说明（如对齐器没下到）
        self._tls_once = False           # 这次加载是否带「仅此一次」放行（见 start_load）
        self._loading = False
        self._cancel = False
        self._transcribing = False       # 单文件识别进行中（关闭确认用）
        self._recording = False          # 前端录音进行中（由 /api/record-state 同步）
        self._on_event = on_event
        self._theme_cb = None            # 主题变更回调（app_webview 用来同步窗口标题栏深浅）
        self._win_ctrl = None            # 自绘标题栏的窗口控制器（None = 不是原生窗口）
        self._lock = threading.Lock()          # 转录/加载互斥（整个引擎调用期间被持有）
        self._load_gate = threading.Lock()     # start_load 的 check-and-set（非重入，短持有）
        self._transcribe_gate = threading.Lock()  # transcribe 忙碌 check-and-set（非重入）
        self._rt_release_timer = None             # 录音结束后延迟停常驻服务的定时器
        self._active_label = None        # 实际加载的 (引擎标签, 模型标签)——字幕文件名/日志用
        # settings.json 单点读写（锁 + 原子写 + mtime 缓存）；cli_mode 的临时
        # 副本机制在构造本类前改 core.SETTINGS_FILE，故这里取到的已是生效路径。
        self.settings = SettingsStore(
            getattr(core, "SETTINGS_FILE", BASE_DIR / "settings.json"))
        # ── 批量转录队列：并发第二请求不再直接报错而是排队（串行执行）────
        # 事件经 _queue_event → SSE（event=queue）推送；/api/transcribe 的
        # 同步语义不变（仍走 transcribe()），队列仅供批量入口使用。
        from transcription_queue import TaskQueue
        self._tx_queue = TaskQueue(on_event=self._queue_event)
        # 队列任务的输入暂存与结果缓存（详见「批量转录队列」段）：
        # 上传文件在 HTTP 请求返回后仍须供 worker 读 → queue-spool/<job_id>/；
        # 完成的结果只留最近 N 份，供前端「查看」。
        # 用 core.BASE_DIR（冻结时=EXE 旁；本模块的 __file__ 在 onefile 下指向
        # _MEIPASS 临时目录，暂存放那里会随进程退出消失）
        self._queue_spool = Path(getattr(core, "BASE_DIR", BASE_DIR)) / "queue-spool"
        # 已完成/失败/取消的任务连同输入文件归档在这里（重启后仍可「查看」与回放，
        # 失败任务可一键重试）。保留最近 _QUEUE_ARCHIVE_KEEP 条 / _QUEUE_ARCHIVE_DAYS 天。
        self._queue_archive = Path(getattr(core, "BASE_DIR", BASE_DIR)) / "queue-archive"
        self._job_spool: dict[str, Path] = {}
        self._job_results: dict[str, dict] = {}
        self._archive: dict[str, dict] = {}
        self._purge_stale_spool()
        self._restore_queue()
        self._seed_defaults()            # 首次启动（无 backend）→ 种子默认模型
        self._migrate_legacy_settings()  # 旧版残留（Whisper 选择）→ 改选现行模型
        self._apply_runtime_prefs()      # 启动即套用持久化偏好（VAD/简繁/镜像/格式）

    # ── 首次启动默认：1.7B Qwen on CRISPASR Q4（多数机器跑得动）─────────────
    def _seed_defaults(self):
        """settings.json 尚无 backend 时，种下默认模型选择。

        多数状况下「Qwen3-ASR-1.7B Q4（CRISPASR/Vulkan）」可顺利运行（GPU Vulkan，
        繁体佳）。写入 settings 后，后续 _persisted_backend/_load_worker 等皆读到它。
        既有使用者（已有 backend）不受影响。
        """
        if self.settings.read().get("backend"):
            return                       # 既有设置 → 不覆盖
        self.settings.update({"backend": "crispasr", "crisp_model": "qwen3",
                              "crisp_qwen_quant": "q4"})

    # ── 旧版设置迁移：OpenAI Whisper 系列已移除 ──────────────────────────────
    def _migrate_legacy_settings(self):
        """settings.json 里残留的 Whisper 选择 → 改选 Qwen3-ASR-1.7B（CRISPASR）。

        v2.5.1 之前可选 OpenAI Whisper（crisp_model="whisper" + whisper_size），该
        系列已移除。仍停在 Whisper 的使用者下次启动时改选 Qwen3（量化沿用已有的
        crisp_qwen_quant，没有则 Q4——与首启默认一致），并清掉 whisper_size 键。
        """
        s = self.settings.read()
        if "whisper_size" in s:
            self.settings.remove("whisper_size")
        if (s.get("backend") == "crispasr"
                and s.get("crisp_model") != self._crisp_model(s)):
            patch = {"crisp_model": "qwen3"}
            if s.get("crisp_qwen_quant") not in ("q4", "q8", "f16"):
                patch["crisp_qwen_quant"] = "q4"
            self.settings.update(patch)

    @staticmethod
    def _crisp_model(s: dict) -> str:
        """settings → 规范化的 CrispASR 模型键（qwen3 / qwen3-ja / cohere2 / cohere2-nano /
        firered2 / custom）。

        缺省或旧版残留值（如已移除的 "whisper"）一律回 "qwen3"。custom＝自选外部
        GGUF（issue #12），文件与对齐器路径另见 _custom_model_info。
        """
        cm = s.get("crisp_model", "qwen3")
        known = (cm in _QWEN_CASR_MODELS or cm in _COHERE_CASR_MODELS
                 or cm in _FIRERED_CASR_MODELS or cm in _CUSTOM_CASR_MODELS)
        return cm if known else "qwen3"

    # ── 自选外部 GGUF（issue #12）：主模型 + 对齐器随心配 ─────────────────
    #   settings 三键：
    #     crisp_custom_model    主模型 GGUF 的绝对路径（原位加载，不下载、不拷贝）
    #     crisp_custom_backend  "auto"（按文件名推断）或 CrispASR 的 --backend 名
    #     crisp_custom_aligner  ""＝默认对齐器（自动下载的 qwen3 ForcedAligner）；
    #                           "off"＝不挂对齐器；其余＝自选对齐器 GGUF 路径
    _CUSTOM_FA_OFF = "off"

    @staticmethod
    def _custom_model_path(s: dict) -> str:
        return str(s.get("crisp_custom_model", "") or "").strip()

    @staticmethod
    def _custom_aligner(s: dict) -> str:
        """''＝默认对齐器；'off'＝不挂对齐器；其余＝自选对齐器 GGUF 路径。"""
        return str(s.get("crisp_custom_aligner", "") or "").strip()

    @staticmethod
    def _custom_backend(s: dict) -> str:
        b = str(s.get("crisp_custom_backend", "") or "").strip()
        return b or "auto"

    @classmethod
    def _custom_effective_backend(cls, s: dict) -> str | None:
        """自选模型实际会用的 --backend；auto 且文件名推断不出 → None（加载时报错）。"""
        from crisp_engine import _infer_backend
        be = cls._custom_backend(s)
        if be != "auto":
            return be
        try:
            return _infer_backend(cls._custom_model_path(s))
        except ValueError:
            return None

    def _custom_model_info(self, s: dict | None = None) -> dict:
        """模型页「自选外部 GGUF」面板的数据：三项设置 + 文件是否在。"""
        s = s if s is not None else self._settings_raw()
        from crisp_engine import CUSTOM_BACKENDS
        mp, al, be = self._custom_model_path(s), self._custom_aligner(s), self._custom_backend(s)
        return {
            "label": _CUSTOM_CASR_LABEL,
            "model": mp,
            "backend": be,
            "aligner": al,
            "backends": list(CUSTOM_BACKENDS),
            "modelPresent": bool(mp) and Path(mp).is_file(),
            "alignerPresent": al in ("", self._CUSTOM_FA_OFF) or Path(al).is_file(),
        }

    def set_custom_model(self, model: str = "", backend: str = "auto",
                         aligner: str = "") -> dict:
        """模型页「自选外部 GGUF」面板「套用」→ 写入三项设置并选定该目录项。

        校验不过（文件不存在／架构不认识／auto 推断不出架构）回 {"ok": False,
        "error"}，settings 不动。路径落盘前绝对化；对齐器 ""＝默认、"off"＝不挂。
        """
        from crisp_engine import CUSTOM_BACKENDS, _infer_backend
        mp = str(model or "").strip()
        be = str(backend or "auto").strip() or "auto"
        al = str(aligner or "").strip()
        if not mp:
            return {"ok": False, "error": "请先选择主模型 GGUF 文件。"}
        if not Path(mp).is_file():
            return {"ok": False, "error": f"找不到主模型文件：{mp}"}
        if be != "auto" and be not in CUSTOM_BACKENDS:
            return {"ok": False,
                    "error": f"不支持的模型架构：{be}"
                             f"（可选：auto、{'、'.join(CUSTOM_BACKENDS)}）"}
        if be == "auto":
            try:
                be_eff = _infer_backend(mp)
            except ValueError as e:
                return {"ok": False,
                        "error": f"{e}。请在「模型架构」里手动指定。"}
        else:
            be_eff = be
        if al and al != self._CUSTOM_FA_OFF and not Path(al).is_file():
            return {"ok": False, "error": f"找不到对齐器文件：{al}"}
        if al == self._CUSTOM_FA_OFF and be_eff == "firered-asr":
            return {"ok": False,
                    "error": "FireRedASR2-AED 的字级时间轴只能来自对齐器，"
                             "对齐器不能设为「不使用」。"}
        mp = str(Path(mp).resolve())
        if al and al != self._CUSTOM_FA_OFF:
            al = str(Path(al).resolve())
        cur = self.settings.update({"backend": "crispasr", "crisp_model": "custom",
                                    "crisp_custom_model": mp,
                                    "crisp_custom_backend": be,
                                    "crisp_custom_aligner": al})
        info = self._custom_model_info(cur)
        identity_changed = (self._identity_for("crispasr", cur)
                            != getattr(self, "_active_identity", None))
        busy = self._loading or self._transcribing
        arch = self._backend_label("crispasr", "crispasr")
        name = Path(mp).name
        if al == self._CUSTOM_FA_OFF:
            fa_txt = "对齐器：不使用"
        elif al:
            fa_txt = f"对齐器：{Path(al).name}"
        else:
            fa_txt = "对齐器：默认（qwen3 ForcedAligner）"
        if identity_changed:
            msg = (f"已选定自选模型「{name}」（{be_eff}，{fa_txt}）。"
                   if not busy else
                   f"已记住自选模型「{name}」（{be_eff}，{fa_txt}）。当前有任务进行中，"
                   "完成后可点「下载并加载模型」热切换。")
            if not busy:
                msg += "点「下载并加载模型」即可热切换（不需重启）。"
        else:
            msg = f"自选模型「{name}」已是目前使用的模型。"
        self._emit_status()
        return {
            "ok": True, "core": _ENGINE_CASR, "model": _CUSTOM_CASR_LABEL,
            "backend": "crispasr", "arch": arch, "restartRequired": False,
            "canLoadNow": not busy,
            "identityChanged": identity_changed,
            "custom": info,
            "message": msg,
        }

    # ── 事件推送 ────────────────────────────────────────────
    def _emit(self, event: str, payload: dict):
        if self._on_event:
            try:
                self._on_event(event, payload)
            except Exception:
                pass

    # ── 模型加载（背景线程调用；支持热切换，可重复调用）──────────────
    def start_load(self, allow_unverified_once: bool = False):
        # 热切换：不再限制「整个进程只加载一次」。转录进行中或正在加载时
        # 忽略新的加载请求（前端同时会禁用按钮）。check-and-set 在锁内完成，
        # 防止并发请求双通过 guard、起两个加载线程。
        with self._load_gate:
            if self._loading or self._transcribing:
                return
            self._loading = True
            # 「仅此一次」只能在过了 guard 之后才记：忙碌时被忽略的请求不得把
            # 放行留给之后某次不相干的加载。
            self._tls_once = bool(allow_unverified_once)
        threading.Thread(target=self._load_worker, name="model-loader", daemon=True).start()

    @staticmethod
    def _release_engine(old):
        """显式释放旧引擎（OpenVINO 编译模型体量可观，不等 GC）。"""
        if old is None:
            return
        import gc
        # 先停常驻识别服务：换模型/换核心后旧 server 仍占着一份显存，
        # 新模型加载会与它抢显存（4GB 卡直接加载失败）。
        release = getattr(old, "release_realtime", None)
        if callable(release):
            try:
                release()
            except Exception:
                traceback.print_exc()
        try:
            old.ready = False
        except Exception:
            pass
        del old
        gc.collect()

    def _load_worker(self):
        """依 settings.backend 全新加载对应引擎（支持热切换；CLI 直接同步调用）。

        持 self._lock 与转录互斥（转录也持此锁）。失败善后——不再静默换路线
        （issue #13）：
          ① 之前加载过的旧引擎还能用 → 退回它（选择仍被记住，状态点显示
             「待切换」）；
          ② 没有旧引擎、且是**下载阶段**失败（ModelDownloadError）→ 只报错，
             不换引擎。取文件这条路不通，换引擎也不会好，更不该改下使用者
             没选的另一套模型；
          ③ 没有旧引擎、引擎本身起不来 → 退回 CPU(OpenVINO)，但只在 OpenVINO
             模型已在本地时——不为兜底而下载另一套模型；否则同样只报错。
        每种退路都带着失败原因一起发出（status 事件的 error 字段），由界面显式
        显示。终局 status 事件带 loadDone=True，且在 _loading 清掉之后才发：
        前端据此收尾，随后读到的状态与按钮才对得上。
        """
        from applog import log_model
        backend = self._persisted_backend()           # openvino / crispasr
        eng_label, model_label = self._current_selection()
        # 快照本次加载的选择：加载（含下载）期间 set_model 仍可写入 settings
        # （「选择本身仍被记住」），完成时若重读会把「已选」误当「已加载」。
        load_identity = self._identity_for(backend, self._settings_raw())
        log_model(f"开始加载：{eng_label} · {model_label}（backend={backend}）")
        # 解析后的实际目录留痕：「明明有模型却说未下载」类反馈的第一排查点
        # （settings 残留 model_dir／crispasr_dir 指向别处时，此处一眼可见）。
        log_model(f"模型目录：{self._model_dir()}")
        if backend == "crispasr":
            log_model(f"CrispASR 目录：{self._crispasr_dir()}")
        old_engine = getattr(self, "engine", None) if self._loaded else None
        self._load_notices = []
        # 换模型前先停旧引擎的常驻识别服务：加载新模型要独占显存（4GB 卡上
        # 两份模型会直接加载失败）。_release_engine 里还会再调一次（幂等）。
        if old_engine is not None:
            _prev_release = getattr(old_engine, "release_realtime", None)
            if callable(_prev_release):
                try:
                    _prev_release()
                except Exception:
                    traceback.print_exc()
        final = None
        try:
            with self._lock:
                once = self._take_tls_once(backend)
                if backend == "crispasr":
                    # 「仅此一次」刚改变了网络策略 → 立即重查版本；普通加载按节流重查
                    self._refresh_crispasr_version(force=once)
                self.engine = None                    # 先摘下旧引擎（引用仍留在 old_engine）
                # 新的一趟开始：上一次的失败原因不再当作现状（加载途中读到
                # 的 error 应为空；真失败了下面会重新记）
                self._set_load_err(None)
                try:
                    if backend == "crispasr":
                        self._load_crispasr()
                    else:
                        backend = "openvino"
                        self._load_openvino()
                    self._loaded = True
                    self._active_backend = backend
                    self._remember_active(backend, load_identity,
                                          (eng_label, model_label))
                    self._release_engine(old_engine)  # 新引擎就绪，此时才释放旧的
                    old_engine = None
                    log_model(f"加载完成：{eng_label} · {model_label}")
                    final = {"modelReady": True, **self._notice_fields()}
                except Exception as e:
                    try:
                        final = self._load_failed(backend, eng_label, model_label,
                                                  e, old_engine)
                    except Exception:                  # 善后本身出错也不能没有终局事件
                        traceback.print_exc()
                        self._set_load_err(str(e), e)
                        final = {"modelReady": False, **self._err_fields()}
                    old_engine = None                 # 能退的已在 _load_failed 里退了
                finally:
                    if once:
                        self._end_tls_once()
        finally:
            self._loading = False
            if final is not None:
                # loadDone：标记「这是加载线程的终局事件」。status 事件还有另一个
                # 来源——_emit_status()（选择变更时刷新状态点，只带 modelReady）；
                # 前端若不区分，加载途中的一次选择变更会被当成「加载成功」收尾，
                # 随后真正的失败事件反而被忽略（热切换时原因就这么丢了）。
                self._emit("status", {**final, "loadDone": True})

    # ── 加载失败的善后（被 _load_worker 的 except 调用；返回终局 status 事件）──
    def _load_failed(self, backend: str, eng_label: str, model_label: str,
                     e: Exception, old_engine) -> dict:
        from applog import log_model, log_error
        traceback.print_exc()
        log_error(f"模型加载失败（{eng_label} · {model_label}）", exc=e)
        head = str(e).splitlines()[0][:110] if str(e) else type(e).__name__
        download_failed = isinstance(e, ModelDownloadError)
        # ① 之前加载过的旧引擎还能用 → 退回它（任何失败都一样），原因照样带出去
        if old_engine is not None:
            self.engine = old_engine                  # ready 未动，立即可继续转录
            self._loaded = True
            self._set_load_err(f"{eng_label} · {model_label} 加载失败，已回退原引擎：{head}",
                               e, download=download_failed)
            log_model(f"回退原引擎：{getattr(self, '_active_backend', '?')}")
            return {"modelReady": True, **self._err_fields()}
        # ② 下载阶段失败 → 显式报错，不换引擎
        if download_failed:
            self._set_load_err(str(e), e, download=True)
            log_model("下载阶段失败：不换引擎、不改下其它模型（显式报错，issue #13）")
            return {"modelReady": False, **self._err_fields()}
        # ③ 引擎本身起不来：没有旧引擎才退回 CPU(OpenVINO)，且不为此下载另一套模型
        ov_err = None
        if backend != "openvino":
            if self._openvino_needs_download():
                log_model("CrispASR 引擎加载失败；OpenVINO 模型不在本地 → "
                          "不自动改下另一套模型，显式报错")
            else:
                self._emit("progress", {"pct": 0, "status": f"{backend} 加载失败，改用 CPU 核心…"})
                try:
                    self._load_openvino()
                    self._loaded = True
                    self._active_backend = "openvino"
                    self._remember_active("openvino", None, self._openvino_labels())
                    self._set_load_err(f"{backend} 核心加载失败，已退回 CPU(OpenVINO)：{head}", e)
                    log_model(f"CrispASR 引擎加载失败，已退回 CPU(OpenVINO)：{head}")
                    return {"modelReady": True, **self._err_fields()}
                except Exception as e2:
                    traceback.print_exc()
                    ov_err = e2
        # ④ 没有可退的 → 把原因原样报出来，并说明为什么没有自动换引擎
        msg = str(e)
        if ov_err is not None:
            ov_head = (str(ov_err).splitlines()[0][:110] if str(ov_err)
                       else type(ov_err).__name__)
            msg += f"\n（已尝试退回 CPU(OpenVINO) 核心，同样失败：{ov_head}）"
        elif backend != "openvino":
            msg += ("\n（没有自动改用 OpenVINO（CPU）核心——那需要下载另一套模型。"
                    "需要的话，请在「推理引擎」里改选后再点「下载并加载模型」。）")
        self._set_load_err(msg, e)
        return {"modelReady": False, **self._err_fields()}

    def _set_load_err(self, msg, exc: BaseException | None = None, *,
                      download: bool = False) -> None:
        """记下（msg=None 时清掉）上次加载失败的原因及其结构化标记。"""
        self._load_err = msg
        if msg is None:
            self._load_err_meta = None
        else:
            self._load_err_meta = {"errorKind": "download" if download else "engine",
                                   "certUntrusted": _is_cert_untrusted(exc)}

    def _err_fields(self) -> dict:
        """终局 status 事件里与失败相关的字段（error 非空时 errorKind 才有意义）。"""
        return {"error": self._load_err,
                "errorKind": (self._load_err_meta or {}).get("errorKind"),
                "certUntrusted": bool((self._load_err_meta or {}).get("certUntrusted")),
                **self._notice_fields()}

    def _notice_fields(self) -> dict:
        """本次加载里的非致命退路说明（如对齐器没下到、改用后端自带时间轴）。"""
        return {"warnings": list(self._load_notices)} if self._load_notices else {}

    # ── 「仅此一次」：证书不受信任也继续下载（线程局部、不落盘）────────────
    def _take_tls_once(self, backend: str) -> bool:
        """取走这次加载带的「仅此一次」放行（start_load 记下、只在这一趟生效）。"""
        if not getattr(self, "_tls_once", False):
            return False
        self._tls_once = False
        try:
            import downloader as _dl
            _dl.set_tls_insecure_once(True)
        except Exception:
            traceback.print_exc()
            return False
        try:
            from applog import log_warn
            log_warn("使用者选择「仅此一次」：本次加载期间，证书不受信任的下载改为"
                     f"不验证（backend={backend}；仅本线程、不写设置）")
        except Exception:
            pass
        return True

    @staticmethod
    def _end_tls_once() -> None:
        try:
            import downloader as _dl
            _dl.clear_tls_insecure_once()
        except Exception:
            pass

    @staticmethod
    def _refresh_crispasr_version(force: bool = False) -> None:
        """显式发起的 CrispASR 加载前，作废「查询失败得来」的版本缓存。

        启动时查不到最新版本（证书失败／限流／断网）会回退保底版本并缓存，
        此前整个进程都按它下载（issue #13 日志：回退 0.8.33 → 下载的就是
        0.8.33）。查询成功的缓存不受影响（进程内仍只查一次）；失败得来的
        缓存有节流（见 downloader.refresh_crispasr_version），force 则立即作废。
        """
        try:
            import downloader as _dl
            _dl.refresh_crispasr_version(force=force)
        except Exception:
            pass

    def _fetch(self, label: str, fn, *args, **kwargs):
        """下载阶段统一包装：抛出的任何异常都标成 ModelDownloadError（带文件标签）。

        加载分两段——取文件（下载）与建引擎，_load_worker 据此决定善后。不
        包装的话 urllib 的 URLError／HTTPError／OSError 会与引擎自身的
        OSError 混在一起，分不清是网络不通还是引擎起不来。
        """
        try:
            return fn(*args, **kwargs)
        except ModelDownloadError:
            raise
        except Exception as e:
            raise ModelDownloadError(_download_error_text(label, e),
                                     cert_untrusted=_is_cert_untrusted(e)) from e

    # ── 各核心加载（重用既有引擎类别与 downloader）─────────────
    def _settings_raw(self) -> dict:
        return self.settings.read()

    def _vk_device_id(self, s: dict) -> int:
        import re
        m = re.search(r"GPU:(\d+)", s.get("device", "") or "")
        return int(m.group(1)) if m else 0

    # 每段最长秒数已改为任务自适应（不再有设置项）：
    # 开「字级对齐」→ 段上限压到 _ALIGN_CHUNK_SECS（抑制长段歌词/语音的
    # 「段尾字级跑掉」漂移，与 1.7B 模型出厂上限一致）；关对齐 → 模型上限
    # （0.6B 30s，段更少、吞吐更高）。永远不超过模型天花板（音频编码器导出
    # 长度写死，超了会被静默截断掉字）。crispasr（无 max_chunk_secs 类别属性）
    # 走自身窗口，不受影响。
    _ALIGN_CHUNK_SECS = 10

    def _apply_chunk_secs(self, align: bool) -> None:
        eng = getattr(self, "engine", None)
        ceiling = getattr(type(eng), "max_chunk_secs", None) if eng is not None else None
        if not isinstance(ceiling, int):
            return                                  # crispasr 等：不以 max_chunk_secs 分段
        eff = min(self._ALIGN_CHUNK_SECS, ceiling) if align else ceiling
        try:
            eng.max_chunk_secs = eff                # 实例属性遮盖类别默认，仅影响本实例
        except Exception:
            pass

    def _dl_progress(self, *a):
        """下载进度回调（容忍 progress_cb(frac) 或 progress_cb(frac, msg)）。"""
        frac = a[0] if a else 0
        msg = a[1] if len(a) > 1 else "下载中…"
        try:
            self._emit("progress", {"pct": int(float(frac) * 100), "status": str(msg)})
        except Exception:
            pass

    def _st(self, m):
        self._emit("progress", {"pct": 0, "status": m})

    @staticmethod
    def _log_missing(label: str, root, missing: list):
        """触发补下载时的缺失清单留痕（logs/ 供远程排查；截前 4 个防刷屏）。"""
        from applog import log_model
        head = ", ".join(str(m) for m in missing[:4])
        more = f" 等 {len(missing)} 个" if len(missing) > 4 else ""
        log_model(f"{label}缺 {len(missing)} 个文件（{root}）：{head}{more}")

    def _load_openvino(self):
        s = self._settings_raw()
        model_dir = Path(s.get("model_dir", str(core._DEFAULT_MODEL_DIR)))
        use_17b = "1.7B" in s.get("cpu_model_size", "0.6B")
        cpu_threads = int(s.get("cpu_threads", 0) or 0)
        if use_17b:
            from downloader import quick_check_1p7b, download_1p7b, missing_files_1p7b
            if not quick_check_1p7b(model_dir):
                self._log_missing("1.7B 模型", model_dir, missing_files_1p7b(model_dir))
                self._st("下载 1.7B 模型（约 4.3 GB）…")
                self._fetch("1.7B 模型", download_1p7b, model_dir,
                            progress_cb=self._dl_progress)
        else:
            # 0.6B：文件缺失时按需补齐（含 VAD onnx）。此前只靠开发环境手工放置，
            # 干净机器上选 0.6B 会直接在 eng.load 崩溃（找不到 audio_encoder_model.xml）。
            from downloader import quick_check, download_all, missing_files
            if not quick_check(model_dir):
                self._log_missing("0.6B 模型", model_dir, missing_files(model_dir))
                self._st("下载 0.6B 模型（约 1.2 GB）…")
                self._fetch("0.6B 模型", download_all, model_dir,
                            progress_cb=self._dl_progress)
        eng = core.ASREngine1p7B() if use_17b else core.ASREngine()
        eng.load(device="CPU", model_dir=model_dir, cb=self._st, cpu_threads=cpu_threads)
        self.engine = eng

    def _openvino_needs_download(self) -> bool:
        """OpenVINO（CPU）核心要用的模型文件是否还缺（与 _load_openvino 同口径）。

        加载失败退回 CPU 核心前先问它：要下载就不退——兜底不该变成改下使用者
        没选的另一套模型（issue #13）。判定不了也当作要下载，宁可只报错。
        """
        try:
            from downloader import quick_check, quick_check_1p7b
            s = self._settings_raw()
            model_dir = Path(s.get("model_dir", str(core._DEFAULT_MODEL_DIR)))
            if "1.7B" in s.get("cpu_model_size", "0.6B"):
                return not quick_check_1p7b(model_dir)
            return not quick_check(model_dir)
        except Exception:
            traceback.print_exc()
            return True

    def _openvino_labels(self):
        """实际加载的是 OpenVINO 核心时的 (引擎标签, 模型标签)。

        退回 CPU 核心后 settings 里记的仍是 CrispASR 的选择，_current_selection()
        读出来的是 CrispASR 的标签——旧实现把它当成「实际加载的模型」显示。
        """
        s = self._settings_raw()
        sz = s.get("cpu_model_size", "0.6B")
        return (_ENGINE_OV, "Qwen3-ASR-1.7B INT8" if "1.7B" in sz else "Qwen3-ASR-0.6B")

    def _load_crispasr(self):
        from crisp_engine import CrispAsrEngine
        from downloader import (quick_check_crispasr, download_crispasr_core,
                                find_aligner_gguf, download_aligner_gguf,
                                aligner_gguf_filename, crispasr_gpu_backend,
                                crispasr_core_issue,
                                quick_check_firered_punc, download_firered_punc,
                                firered_punc_filename)
        s = self._settings_raw()
        crispasr_dir = self._crispasr_dir()
        model_dir = self._model_dir()      # 用户模型一律放模型目录（含 FA 对齐器）
        crisp_model = self._crisp_model(s)   # qwen3 / qwen3-ja / cohere2 / cohere2-nano / firered2 / custom
        is_custom = crisp_model in _CUSTOM_CASR_MODELS
        # FireRedASR2 的字级时间轴只能来自对齐器（后端原生不输出 token 时间戳，
        # 0.8.58 实测 t0=-1），故对该系模型强制启用 FA；其余模型依设置。
        # 自选外部 GGUF 若架构是 firered-asr，同样按 FireRed 路径处理（标点模型必配）。
        is_firered = (crisp_model in _FIRERED_CASR_MODELS
                      or (is_custom and self._custom_effective_backend(s) == "firered-asr"))
        fa_enabled = bool(s.get("crisp_fa", True)) or is_firered
        fa_quant = s.get("crisp_fa_quant", "q5")
        variant = self._crisp_variant()                  # 加速版本（vulkan/cuda…）
        custom_backend = "auto"                           # 仅自选外部 GGUF 使用

        # crispasr.exe 核心（即推理加速器，依 variant 对应 Vulkan/CUDA/CPU build）
        # 一律需要。带 variant 检查 → 版本升级或使用者改选加速版本时都会判定为
        # 「不就绪」而重新下载对应的 zip——即「下载并加载模型」时一并取得加速器。
        if not quick_check_crispasr(crispasr_dir, variant):
            from applog import log_model
            issue = crispasr_core_issue(crispasr_dir, variant) or "缺 crispasr.exe"
            log_model(f"CrispASR 加速器不就绪（{crispasr_dir}）：{issue} → 重新下载 zip")
            self._st(f"下载 CrispASR 加速器（{variant}）…")
            self._fetch(f"CrispASR 加速器（{variant}）", download_crispasr_core, crispasr_dir,
                        progress_cb=self._dl_progress, variant=variant)

        if is_custom:
            # 自选外部 GGUF（issue #12）：主模型原位加载——不下载、不拷贝、不改名；
            # 架构由设置指定（auto＝按文件名推断，交给引擎）。
            mp = self._custom_model_path(s)
            if not mp:
                raise FileNotFoundError(
                    "自选外部 GGUF：尚未选择主模型文件。请回模型页在「自选外部 GGUF」"
                    "面板指定主模型并套用。")
            if not Path(mp).is_file():
                raise FileNotFoundError(f"自选外部 GGUF：找不到主模型文件：{mp}")
            model_path = Path(mp)
            gguf_label = f"自选外部 GGUF（{model_path.name}）"
            custom_backend = self._custom_backend(s)
            self._st(f"自选外部 GGUF：{model_path.name}"
                     f"（{'架构 ' + custom_backend if custom_backend != 'auto' else '架构按文件名推断'}）")
        elif crisp_model in _QWEN_CASR_MODELS:
            # Qwen3-ASR GGUF（与 OV 模型同置 ov_models/；crisp_engine 依文件名含 "1.7b"
            # 自动推断 --backend qwen3-1.7b）。标准版与日语动漫版共享此路径，仅来源/
            # 文件名不同（由 _qwen_casr_dl 分派）。Q4/Q8 两量化，缺文件自动下载（cstr repo）。
            fname_fn, check_fn, download_fn = _qwen_casr_dl(crisp_model)
            qquant = s.get("crisp_qwen_quant", "q8")
            gguf_label = (f"Qwen3-ASR-1.7B{_QWEN_CASR_NOTE.get(crisp_model, '')} "
                          f"{qquant.upper()} GGUF")
        elif crisp_model in _COHERE_CASR_MODELS:
            # Cohere Transcribe 2 GGUF（cstr/cohere-transcribe-2.0[-nano]-GGUF；
            # crisp_engine 依文件名含 "cohere" 推断 --backend cohere_v2，需核心
            # 0.8.57+ —— 加速器在上方按最新 release 下载，已覆盖）。Q4/Q8/F16 三档。
            fname_fn, check_fn, download_fn = _cohere2_dl(crisp_model)
            qquant = s.get("crisp_cohere_quant", "q8")
            gguf_label = (f"Cohere Transcribe{_COHERE_CASR_NOTE.get(crisp_model, '')} "
                          f"{qquant.upper()} GGUF")
        else:
            # FireRedASR2-AED GGUF（cstr/firered-asr2-aed-GGUF；crisp_engine 依文件名含
            # "firered" 推断 --backend firered-asr，需核心 0.8.58+）。Q4/Q8/F16 三档。
            fname_fn, check_fn, download_fn = _firered2_dl(crisp_model)
            qquant = s.get("crisp_firered_quant", "q4")
            gguf_label = (f"FireRedASR2-AED{_FIRERED_CASR_NOTE.get(crisp_model, '')} "
                          f"{qquant.upper()} GGUF")
        if not is_custom:
            # 目录模型：模型目录下按量化档定文件名，缺则下载。自选外部 GGUF 不走这里
            # （文件已在上面的 is_custom 分支原位取用，不下载、不改名）。
            model_path = model_dir / fname_fn(qquant)
            if not check_fn(model_dir, qquant):
                self._log_missing(gguf_label, model_dir, [fname_fn(qquant)])
                self._st(f"下载 {gguf_label}…")
                self._fetch(gguf_label, download_fn, model_dir, qquant,
                            progress_cb=self._dl_progress)
        # ── 时间轴对齐器 ────────────────────────────────────────────────
        #   fa_mode：None＝目录模型的自动行为；"on"/"off"＝自选外部 GGUF 的显式选择
        #   （自选了对齐器文件 → on 并直接用它；设为不使用 → off；留空 → 默认对齐器，
        #   走下面与目录模型相同的「先找、缺则下载」）。
        aligner_path = None
        fa_mode = None
        if is_custom:
            al = self._custom_aligner(s)
            if al == self._CUSTOM_FA_OFF:
                fa_mode = "off"
            elif al:
                if not Path(al).is_file():
                    raise FileNotFoundError(f"自选的时间轴对齐器文件不存在：{al}")
                aligner_path = Path(al)
                fa_mode = "on"
        if fa_mode != "off" and (fa_enabled or fa_mode == "on"):
            # 对齐器 GGUF 与其它模型同置模型目录：crispasr/ 核心目录在换加速版本／
            # 升版时会先清 exe/dll，模型档放那里容易被误删（issue #7）。
            # 旧版已下载到 crispasr/ 的档仍照用，不逼使用者重下 643 MB。
            aligner_path = aligner_path or find_aligner_gguf(model_dir, fa_quant, crispasr_dir)
            if aligner_path is None:
                try:
                    self._st("下载时间轴对齐器…")
                    self._fetch("时间轴对齐器", download_aligner_gguf, model_dir, fa_quant,
                                progress_cb=self._dl_progress)
                    aligner_path = model_dir / aligner_gguf_filename(fa_quant)
                except Exception as err:
                    # 退回后端自带时间轴（较粗；FireRed 会在 load 报错）。这是
                    # 有意的软退路，但不再只留一行 traceback：原因随终局
                    # status 事件的 warnings 字段发给界面显示。
                    traceback.print_exc()
                    aligner_path = None
                    self._load_notices.append(
                        _download_error_text("时间轴对齐器", err)
                        + "——本次改用后端自带时间轴（字级时间较粗）。")
        # FireRedASR2 专用：FireRedPunc 标点模型（约 104 MB，与对齐器同置模型目录）。
        # 缺档就按需下载；下载失败则不传（引擎改用 --punc-model none，仍可转录）。
        punc_path = None
        if is_firered:
            if not quick_check_firered_punc(model_dir):
                try:
                    self._st("下载 FireRedPunc 标点模型（约 104 MB）…")
                    self._fetch("FireRedPunc 标点模型", download_firered_punc, model_dir,
                                progress_cb=self._dl_progress)
                except Exception as err:
                    traceback.print_exc()
                    note = (_download_error_text("FireRedPunc 标点模型", err)
                            + "——本次输出不带标点（仅按长度断行）。")
                    self._load_notices.append(note)      # 状态行一闪而过，横幅里再留一份
                    self._st(note)
            if quick_check_firered_punc(model_dir):
                punc_path = model_dir / firered_punc_filename()
        eng = CrispAsrEngine()
        eng.load(model_path=model_path, crispasr_dir=crispasr_dir,
                 device_id=self._vk_device_id(s), cb=self._st, aligner_path=aligner_path,
                 backend=(None if custom_backend == "auto" else custom_backend),
                 gpu_backend=crispasr_gpu_backend(variant),
                 cpu_threads=int(s.get("cpu_threads", 0) or 0),
                 punc_path=punc_path, fa_mode=fa_mode)
        self.engine = eng

    # ── 状态 ────────────────────────────────────────────────
    def get_status(self) -> dict:
        active = getattr(self, "_active_backend", "openvino")
        loaded = getattr(self, "_active_label", None)
        # 热切换语义：实际加载的引擎身份 vs 当前持久化选择的身份。
        # 不一致 → 左下角状态点显示「待切换」（此刻转录跑的仍是旧模型）。
        active_identity = getattr(self, "_active_identity", None)
        selection_differs = bool(
            active_identity is not None
            and active_identity != self._identity_for(self._persisted_backend(),
                                                      self._settings_raw()))
        selected_ready = self.selected_model_present()
        return {
            "modelReady": bool(getattr(self.engine, "ready", False)),
            "loading": self._loading,
            "transcribing": self._transcribing,          # 转录中 → 前端禁切换
            "error": self._load_err,
            # error 非空时的结构化标记：errorKind＝"download"（下载阶段失败）/
            # "engine"；certUntrusted＝证书验证被拒（界面据此给「仅此一次」入口）
            "errorKind": (self._load_err_meta or {}).get("errorKind"),
            "certUntrusted": bool((self._load_err_meta or {}).get("certUntrusted")),
            "backend": self._backend_label(active, "CPU · OpenVINO INT8"),
            "backendKey": self._persisted_backend(),       # 已记住的核心选择
            "activeBackend": active,                        # 实际加载中的核心
            "device": "GPU" if active == "crispasr" else "CPU",
            "version": self._app_version(),
            "appName": "语音识别小工具",
            # 是否已有「任一组」模型下载完成（信息用）
            "hasAnyModel": self._has_any_model(),
            # 目前选择的模型是否已就绪 → 前端决定开始页（就绪=语音转文字／否=模型页等下载）
            "selectedReady": selected_ready,
            # 未就绪时的判定依据（检查了哪个目录、缺哪些文件）；就绪时为 None
            "selectedDetail": None if selected_ready else self._selected_model_detail(),
            # 左下角状态点用：实际加载的模型 vs 当前选择的模型
            "activeModel": f"{loaded[0]} · {loaded[1]}" if loaded else None,
            "selectedModel": " · ".join(self._current_selection()),
            "selectionDiffers": selection_differs,
        }

    def selected_model_present(self) -> bool:
        """目前持久化选择的『那一个』模型文件是否已下载。

        决定两件事：① 启动时是否自动加载（present→直接载；缺→不自动下载，等
        使用者在模型页选好、按「下载并加载」才触发，让老手能先改选其它模型）；
        ② 前端开始页（present→语音转文字；缺→模型页）。
        """
        try:
            from downloader import (quick_check, quick_check_1p7b,
                                    quick_check_crispasr)
            s = self._settings_raw()
            be = s.get("backend", "openvino")
            model_dir = self._model_dir()
            if be == "openvino":
                return (quick_check_1p7b(model_dir)
                        if "1.7B" in s.get("cpu_model_size", "0.6B") else quick_check(model_dir))
            if be == "crispasr":
                cd = self._crispasr_dir()
                if not quick_check_crispasr(cd):
                    # 核心 exe 缺（不再随包附带，首次使用／换加速版本时才下载）→ 未就绪
                    return False
                return self._crisp_model_present(s, model_dir)
        except Exception:
            traceback.print_exc()
        return False

    def selected_model_present_for(self, backend: str, patch: dict) -> bool:
        """给定目录项（backend + settings patch）的模型文件是否已下载。

        CLI `profiles` 用：与 selected_model_present() 同样的判断，但吃
        「任意一项」而非目前 settings 里选定的。
        """
        try:
            from downloader import (quick_check, quick_check_1p7b,
                                    quick_check_crispasr)
            s = patch
            model_dir = self._model_dir()
            if backend == "openvino":
                return (quick_check_1p7b(model_dir)
                        if "1.7B" in s.get("cpu_model_size", "0.6B") else quick_check(model_dir))
            if backend == "crispasr":
                cd = self._crispasr_dir()
                if not quick_check_crispasr(cd):
                    return False
                return self._crisp_model_present(s, model_dir)
        except Exception:
            traceback.print_exc()
        return False

    @staticmethod
    def _crisp_model_present(s: dict, model_dir: Path) -> bool:
        """CrispASR 核心已就绪的前提下，所选 Qwen／Cohere／FireRedASR2／自选 GGUF 是否就位。"""
        from downloader import (quick_check_cohere2_gguf, quick_check_firered_asr2_gguf)
        cm = WebBackend._crisp_model(s)
        if cm in _CUSTOM_CASR_MODELS:
            # 自选外部 GGUF：主模型文件与（若自选了）对齐器文件都在才算就位
            mp, al = WebBackend._custom_model_path(s), WebBackend._custom_aligner(s)
            return (bool(mp) and Path(mp).is_file()
                    and (al in ("", WebBackend._CUSTOM_FA_OFF) or Path(al).is_file()))
        if cm in _QWEN_CASR_MODELS:
            _, check_fn, _ = _qwen_casr_dl(cm)
            return check_fn(model_dir, s.get("crisp_qwen_quant", "q8"))
        if cm in _FIRERED_CASR_MODELS:
            return quick_check_firered_asr2_gguf(model_dir, s.get("crisp_firered_quant", "q4"))
        return quick_check_cohere2_gguf(model_dir, cm, s.get("crisp_cohere_quant", "q8"))

    def _selected_model_detail(self) -> dict:
        """目前所选模型的检查明细：判定的目录 + 缺了哪些文件。

        「模型未下载」提示的判定依据展示：quick_check 家族只回真假，使用者
        看到「未下载」却无法核对程序到底查了哪个目录、缺什么（用户反馈实录：
        ov_models 明明有模型，重启后仍提示重新下载——多为 settings 残留
        model_dir 指向别处、或所选模型与目录里的文件不是同一套）。只在
        selected_model_present() 为 False 时由 get_status() 调用，正常就绪
        零开销。missing 相对 model_dir，missingCrispasr 相对 crispasr_dir。
        """
        from downloader import (quick_check, quick_check_1p7b, quick_check_crispasr,
                                missing_files, missing_files_1p7b,
                                missing_files_cohere2_gguf,
                                missing_files_firered_asr2_gguf,
                                missing_files_qwen3_asr_gguf,
                                missing_files_qwen3_asr_ja_gguf, crispasr_core_issue)
        s = self._settings_raw()
        be = s.get("backend", "openvino")
        model_dir = self._model_dir()
        detail = {"backend": be, "modelDir": str(model_dir),
                  "crispasrDir": None, "missing": [],
                  "missingCrispasr": [], "coreIssue": ""}
        if be == "openvino":
            if "1.7B" in s.get("cpu_model_size", "0.6B"):
                if not quick_check_1p7b(model_dir):
                    detail["missing"] = missing_files_1p7b(model_dir)
            elif not quick_check(model_dir):
                detail["missing"] = missing_files(model_dir)
            return detail
        cd = self._crispasr_dir()
        detail["crispasrDir"] = str(cd)
        if not quick_check_crispasr(cd):        # 与 selected_model_present 同口径：不带 variant
            detail["coreIssue"] = crispasr_core_issue(cd)
        cm = self._crisp_model(s)
        if cm in _CUSTOM_CASR_MODELS:
            # 自选外部 GGUF：外部文件缺了不能自动下载（红灯），如实列出缺的是哪个
            mp, al = self._custom_model_path(s), self._custom_aligner(s)
            if not mp:
                detail["missing"] = ["（尚未选择主模型 GGUF）"]
            elif not Path(mp).is_file():
                detail["missing"] = [mp]
            if al not in ("", self._CUSTOM_FA_OFF) and not Path(al).is_file():
                detail["missing"].append(al)
            return detail
        if cm in _QWEN_CASR_MODELS:
            quant = s.get("crisp_qwen_quant", "q8")
            miss = (missing_files_qwen3_asr_ja_gguf(model_dir, quant)
                    if cm == "qwen3-ja"
                    else missing_files_qwen3_asr_gguf(model_dir, quant))
            detail["missing"] = miss
        elif cm in _COHERE_CASR_MODELS:
            detail["missing"] = missing_files_cohere2_gguf(
                model_dir, cm, s.get("crisp_cohere_quant", "q8"))
        else:
            detail["missing"] = missing_files_firered_asr2_gguf(
                model_dir, s.get("crisp_firered_quant", "q4"))
        return detail

    def _has_any_model(self) -> bool:
        """机器上是否已有任一可用模型（任一核心任一量化）。供首启页面决策。"""
        try:
            from downloader import (quick_check, quick_check_1p7b,
                                    quick_check_qwen3_asr_gguf, quick_check_qwen3_asr_ja_gguf,
                                    quick_check_cohere2_gguf, quick_check_firered_asr2_gguf)
            model_dir = self._model_dir()
            if self._custom_model_info()["modelPresent"]:
                return True                 # 自选外部 GGUF 已指定且文件在
            if quick_check(model_dir) or quick_check_1p7b(model_dir):
                return True
            for q in ("q4", "q8", "f16"):
                if quick_check_qwen3_asr_gguf(model_dir, q) or quick_check_qwen3_asr_ja_gguf(model_dir, q):
                    return True
                if quick_check_firered_asr2_gguf(model_dir, q):
                    return True
            for cm in _COHERE_CASR_MODELS:
                for q in ("q4", "q8", "f16"):
                    if quick_check_cohere2_gguf(model_dir, cm, q):
                        return True
            # 旧版遗留的 chatllm ASR .bin（无对应核心，仅作「已有模型」判定）
            if (model_dir / "qwen3-asr-1.7b.bin").exists():
                return True
        except Exception:
            traceback.print_exc()
        return False

    def _persisted_backend(self) -> str:
        return self.settings.read().get("backend", "openvino")

    def _app_version(self) -> str:
        try:
            import version
            # WebView 版优先用独立版本字符串（webview 0.1）；缺则退回语义化版本。
            return getattr(version, "WEBVIEW_VERSION", None) or version.__version__
        except Exception:
            return ""

    # ── 转录编排已拆分：transcription_service.TranscribeService（本类继承之）──
    # transcribe / _transcribe_sliced / _resolve_ffmpeg / _ensure_ffmpeg 见该模块；
    # self.* 状态（engine/_cancel/_emit/_dl_progress/settings…）仍归本类所有。

    # （_transcribe_sliced / _ensure_ffmpeg 亦在 transcription_service 内。）

    def _model_dir(self) -> Path:
        s = self._settings_raw()
        return Path(s.get("model_dir", str(getattr(core, "_DEFAULT_MODEL_DIR",
                                                   BASE_DIR / "ov_models"))))

    # ── 按需下载：说话者分离 / FA（移植自 app.py 的 CTk 下载协调层）──────────
    def _ensure_diarization(self) -> bool:
        """确保说话者分离 ONNX 模型存在并把 diar_engine 挂到当前引擎。

        diar 是与后端无关的外部 ONNX，OpenVINO/CRISPASR 共享。缺模型则自动
        下载（约 32 MB），完成后建立 DiarizationEngine 挂上 self.engine.diar_engine。
        返回是否就绪。
        """
        from downloader import quick_check_diarization, download_diarization
        from diarize import DiarizationEngine
        model_dir = self._model_dir()
        diar_dir = model_dir / "diarization"
        if not quick_check_diarization(model_dir):
            self._st("下载说话者分离模型（约 32 MB）…")
            download_diarization(diar_dir, progress_cb=self._dl_progress)
        eng = DiarizationEngine(diar_dir)
        if getattr(eng, "ready", False):
            try:
                self.engine.diar_engine = eng
            except Exception:
                pass
            return True
        return False

    def _ensure_fa(self) -> bool:
        """确保「时间轴对齐」模型存在（移植自 app.py _check_aligner_model）。

        CRISPASR：FA aligner gguf 已于 _load_crispasr 处理，这里略过。
        OpenVINO：需 chatllm ForcedAligner .bin（约 939 MB），缺则下载并
        重新加载引擎内的对齐器（eng._load_aligner）。返回是否就绪。
        """
        backend = getattr(self, "_active_backend", "openvino")
        if backend == "crispasr":
            return bool(getattr(self.engine, "_fa_bin", None))
        try:
            from downloader import quick_check_aligner, download_aligner
            model_dir = self._model_dir()
            if not quick_check_aligner(model_dir):
                self._st("下载时间轴对齐模型（约 939 MB）…")
                download_aligner(model_dir, progress_cb=self._dl_progress)
            if hasattr(self.engine, "_load_aligner"):
                self.engine._load_aligner(cb=self._st)
            return bool(getattr(self.engine, "_fa_bin", None)
                        or getattr(self.engine, "use_aligner", False))
        except Exception:
            traceback.print_exc()
            return False

    def cancel(self):
        """请求取消当前转录。

        _cancel 标志由切片循环/收尾检查；引擎侧的 cancel_event（CrispASR）
        让单片转录中的子进程立即被终止，而非等到下一片边界。
        OpenVINO 引擎逐段（max_chunk_secs）转录，本标志在段间生效。
        """
        self._cancel = True
        cancel_ev = getattr(self.engine, "cancel_event", None)
        if cancel_ev is not None:
            cancel_ev.set()
        return True

    def has_running_tasks(self) -> bool:
        """是否有不可中断丢失的工作进行中（转录／模型下载加载／录音）。"""
        return bool(self._transcribing or self._loading or self._recording)

    def running_task_label(self) -> str:
        """当前进行中任务的可读描述（弹窗正文用）；无任务回空串。"""
        if self._transcribing:
            return "正在识别音频"
        if self._loading:
            return "正在下载／加载模型"
        if self._recording:
            return "正在录音"
        return ""

    def set_recording(self, on: bool):
        """前端录音开始／结束 → 同步到后端（关窗确认依据之一）。

        同时预热／释放 CrispASR 的常驻识别服务（`--server`）：录音期间模型
        只加载一次，逐段出字不再付 spawn 的固定开销；录音结束后宽限若干秒
        再停（收尾段还要上传），把显存还给批量转录。引擎不支持该接口
        （OpenVINO）时代码不生效。
        """
        eng = getattr(self, "engine", None)
        self._recording = bool(on)
        if eng is None:
            return
        try:
            if on:
                self._cancel_rt_release()      # 又开录：撤销待执行的释放
                # 批量转录进行中不预热：两份模型同时上显存会 OOM，等录音分段
                # 真正上传时（队列空闲后）再由引擎按需起服务。
                if not self._transcribing:
                    eng.prepare_realtime()
            else:
                # 不立刻停：录音页「停止」后还要上传收尾段（最后一句），
                # 立即杀服务会让那一段重新冷启动（qwen3 要十几秒）。宽限
                # 一段时间再停，期间若又开录/换模型则撤销或提前释放。
                self._schedule_rt_release()
        except Exception:
            traceback.print_exc()      # 预热失败不影响录音（分段时会退回 spawn）

    def _cancel_rt_release(self) -> None:
        """撤销待执行的「停常驻服务」定时器（重复调用安全）。"""
        t = getattr(self, "_rt_release_timer", None)
        if t is not None:
            try:
                t.cancel()
            except Exception:
                pass
        self._rt_release_timer = None

    def _schedule_rt_release(self, delay: float = 20.0) -> None:
        """录音结束后再等 delay 秒才停常驻服务（收尾段上传完再让出显存）。"""
        self._cancel_rt_release()
        timer = threading.Timer(delay, self._release_rt_if_idle)
        timer.daemon = True
        self._rt_release_timer = timer
        timer.start()

    def _release_rt_if_idle(self) -> None:
        """定时器落地：仍在录音就留着，否则停服务把显存还给批量转录。"""
        self._rt_release_timer = None
        if self._recording:
            return
        eng = getattr(self, "engine", None)
        release = getattr(eng, "release_realtime", None)
        if callable(release):
            try:
                release()
            except Exception:
                traceback.print_exc()

    def open_output_dir(self) -> bool:
        import os
        try:
            d = getattr(core, "SRT_DIR", BASE_DIR / "subtitles")
            Path(d).mkdir(parents=True, exist_ok=True)
            os.startfile(str(d))
            return True
        except Exception:
            return False

    def browse_folder(self, start: str = "", title: str = "选择文件夹") -> dict:
        """弹出原生「选择文件夹」对话框（tkinter，无主窗口也可靠）。

        返回 {"ok": bool, "path": str}；用户取消 → ok=False。
        在后台线程里被 HTTP handler 调用是安全的：tkinter 对话框自建
        隐藏根窗口、自带消息循环，调用返回即销毁。
        """
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            try:
                start_dir = start if start and Path(start).exists() \
                    else str(self._model_dir())
                path = filedialog.askdirectory(
                    title=title, initialdir=start_dir, parent=root)
            finally:
                root.destroy()
            return {"ok": bool(path), "path": path or ""}
        except Exception as e:
            return {"ok": False, "path": "", "error": str(e)}

    # 原生「选择文件」对话框的文件类型过滤：exe（FFmpeg 路径用）／gguf（自选外部模型）
    _FILETYPES = {
        "exe":  [("可执行文件", "*.exe"), ("所有文件", "*.*")],
        "gguf": [("GGUF 模型", "*.gguf"), ("所有文件", "*.*")],
    }

    @classmethod
    def _filetypes(cls, kind: str) -> list[tuple[str, str]]:
        return list(cls._FILETYPES.get(str(kind or "").lower(), cls._FILETYPES["exe"]))

    def browse_file(self, start: str = "", title: str = "选择文件",
                    kind: str = "exe") -> dict:
        """弹出原生「选择文件」对话框（FFmpeg 可执行文件路径；自选外部 GGUF 用 kind="gguf"）。

        返回 {"ok": bool, "path": str}；用户取消 → ok=False。
        """
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            try:
                initial = Path(start) if start and Path(start).exists() else None
                path = filedialog.askopenfilename(
                    title=title, initialdir=str(initial.parent) if initial else "",
                    initialfile=initial.name if initial else "",
                    filetypes=self._filetypes(kind),
                    parent=root)
            finally:
                root.destroy()
            return {"ok": bool(path), "path": path or ""}
        except Exception as e:
            return {"ok": False, "path": "", "error": str(e)}

    def open_releases(self) -> dict:
        """「检查更新」→ 以系统浏览器开启 GitHub Releases 页。"""
        import webbrowser
        try:
            import version
            url = getattr(version, "GITHUB_RELEASES_PAGE", "")
        except Exception:
            url = ""
        if not url:
            return {"ok": False, "url": "", "error": "未配置更新链接"}
        try:
            webbrowser.open(url)
            return {"ok": True, "url": url}
        except Exception as e:
            return {"ok": False, "url": url, "error": str(e)}

    def check_update(self) -> dict:
        """真实更新检查：GitHub API 查最新 release，与当前版本比对。

        网络失败（离线/限流）回 ok=False，由前端提示而非误报「已是最新」。
        """
        try:
            import version
            cur = str(getattr(version, "WEBVIEW_VERSION", None)
                      or getattr(version, "__version__", "") or "")
            page = str(getattr(version, "GITHUB_RELEASES_PAGE", ""))
            repo = str(getattr(version, "GITHUB_REPO", ""))
            if not repo:
                return {"ok": False, "error": "未配置更新来源", "url": page}
            import requests
            r = requests.get(
                f"https://api.github.com/repos/{repo}/releases/latest",
                timeout=8, headers={"Accept": "application/vnd.github+json"})
            r.raise_for_status()
            tag = str(r.json().get("tag_name") or "").strip()
            latest = tag.lstrip("vV")
            return {"ok": True, "current": cur, "latest": latest or tag,
                    "hasUpdate": self._ver_newer(latest, cur), "url": page}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}", "url": ""}

    @staticmethod
    def _ver_newer(a: str, b: str) -> bool:
        """语义化版本比较 a > b（逐段数值比较，短的补 0）。

        预发布号（-rc.1 / -beta2…）按 semver 语义视为**低于**同数值正式版：
        "2.3.0-rc.1" < "2.3.0"（旧实现把 "-rc.1" 拆成数值段记 0，会误判
        预发布比正式版新）。构建元数据（+build.1）不参与比较。
        """
        def parse(v: str) -> tuple[list[int], bool]:
            v = v.strip().lstrip("vV").split("+", 1)[0]
            pre = "-" in v
            main = re.split(r"[-.]", v.split("-", 1)[0])
            nums = [int(x) if x.isdigit() else 0 for x in main if x != ""]
            return nums, pre

        na, a_pre = parse(a)
        nb, b_pre = parse(b)
        n = max(len(na), len(nb))
        na += [0] * (n - len(na))
        nb += [0] * (n - len(nb))
        if na != nb:
            return na > nb
        # 数值相同：正式版 > 预发布（a 已发布、b 仍是预发布才算更新）
        return (not a_pre) and b_pre

    # ── 转录历史（subtitles/ 目录的产出回填）───────────────────────────
    def list_history(self) -> dict:
        """subtitles/ 下最近的字幕文件（新→旧，最多 50 条）。"""
        d = Path(getattr(core, "SRT_DIR", BASE_DIR / "subtitles"))
        items = []
        try:
            d.mkdir(parents=True, exist_ok=True)
            for p in d.iterdir():
                if p.suffix.lower() not in (".srt", ".txt") or not p.is_file():
                    continue
                st = p.stat()
                items.append({"name": p.name, "mtime": int(st.st_mtime),
                              "size": st.st_size})
        except Exception:
            traceback.print_exc()
        items.sort(key=lambda x: -x["mtime"])
        return {"items": items[:50]}

    def load_history(self, name: str) -> dict:
        """按文件名回填历史字幕 → segments（只接受基名，杜绝路径穿越）。"""
        safe = Path(str(name or "").replace("\\", "/")).name
        d = Path(getattr(core, "SRT_DIR", BASE_DIR / "subtitles"))
        p = d / safe
        try:
            if d.resolve() not in p.resolve().parents:
                return {"ok": False, "error": "路径不合法"}
        except Exception:
            return {"ok": False, "error": "路径不合法"}
        if not p.is_file():
            return {"ok": False, "error": "找不到文件"}
        try:
            if p.suffix.lower() == ".srt":
                segments = parse_srt_to_segments(p)
            else:
                text = p.read_text(encoding="utf-8", errors="replace")
                segments = ([{"start": 0.0, "end": 0.0, "speaker": None,
                              "text": text}] if text.strip() else [])
            return {"ok": True, "name": p.name, "segments": segments}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    # ── 模型下拉（核心 + 模型）＋ 识别语言 ─────────────────────────────
    #   持久化后走「切换=重启」(同 set_backend 的理由：避免就地切核心死机)。
    def _remember_active(self, backend: str, identity=None, labels=None):
        """记住「实际加载」的选择识别码与标签（字幕文件名/日志标注用）。

        identity/labels 缺省时读当下 settings——仅适用于加载中不存在选择
        漂移的路径（如加载失败退回 OpenVINO：退回动作本身就用的当前设置）。
        正常加载请传 _load_worker 开始时拍下的快照。
        """
        self._active_backend = backend
        self._active_identity = (identity if identity is not None
                                 else self._identity_for(backend, self._settings_raw()))
        self._active_label = labels if labels is not None else self._current_selection()

    def _identity_for(self, backend: str, s: dict):
        """把 (backend + 相关 settings) 化为可比较的识别码（决定要不要重启）。"""
        if backend == "openvino":
            return ("openvino", s.get("cpu_model_size", "0.6B"))
        if backend == "crispasr":
            cm = self._crisp_model(s)
            if cm in _CUSTOM_CASR_MODELS:
                # 自选外部 GGUF：主模型文件、架构、对齐器选择都算身份——换文件即换模型
                return ("crispasr", "custom", self._custom_model_path(s).lower(),
                        self._custom_backend(s), self._custom_aligner(s).lower(),
                        self._crisp_variant())
            if cm in _COHERE_CASR_MODELS:
                extra = s.get("crisp_cohere_quant", "q8")   # Cohere 量化也纳入识别
            elif cm in _FIRERED_CASR_MODELS:
                extra = s.get("crisp_firered_quant", "q4")  # FireRedASR2 量化也纳入识别
            else:
                extra = s.get("crisp_qwen_quant", "q8")   # qwen3 量化也纳入识别
            # 加速版本也纳入识别：换 Vulkan↔CUDA 等同换核心，需重启才生效
            return ("crispasr", cm, extra, self._crisp_variant())
        return ("openvino",)

    def _current_selection(self):
        """settings → (引擎标签, 模型标签)，供下拉预选。"""
        s = self._settings_raw()
        be = s.get("backend", "openvino")
        if be == "crispasr":
            cm = self._crisp_model(s)
            if cm in _CUSTOM_CASR_MODELS:
                return (_ENGINE_CASR, _CUSTOM_CASR_LABEL)
            if cm == "qwen3-ja":
                qq = s.get("crisp_qwen_quant", "q8")
                return (_ENGINE_CASR, _QWEN_JA_CASR_QUANT_LABEL.get(qq, _QWEN_JA_CASR_QUANT_LABEL["q8"]))
            if cm == "qwen3":
                qq = s.get("crisp_qwen_quant", "q8")
                return (_ENGINE_CASR, _QWEN_CASR_QUANT_LABEL.get(qq, _QWEN_CASR_QUANT_LABEL["q8"]))
            if cm in _COHERE_CASR_MODELS:
                qq = s.get("crisp_cohere_quant", "q8")
                labels = (_COHERE2_NANO_QUANT_LABEL if cm == "cohere2-nano"
                          else _COHERE2_QUANT_LABEL)
                return (_ENGINE_CASR, labels.get(qq, labels["q8"]))
            qq = s.get("crisp_firered_quant", "q4")
            return (_ENGINE_CASR, _FIRERED2_QUANT_LABEL.get(qq, _FIRERED2_QUANT_LABEL["q4"]))
        sz = s.get("cpu_model_size", "0.6B")
        return (_ENGINE_OV, "Qwen3-ASR-1.7B INT8" if "1.7B" in sz else "Qwen3-ASR-0.6B")

    _BACKENDS = {0: "openvino", 2: "crispasr"}
    _BACKEND_LABELS = {
        "openvino": "CPU · OpenVINO INT8",
        # CRISPASR 的加速版本可切（Vulkan/CUDA/CPU）→ 实际标签由 _backend_label()
        # 依 crisp_variant 补上；这里只留字典的默认值供旧调用端使用。
        "crispasr": "GPU · CRISPASR",
    }

    @staticmethod
    def _note_for(model_label: str = "") -> str:
        """该模型要显示的提醒文字；没有则空字符串。"""
        return _MODEL_NOTES.get(model_label, "")

    def _backend_label(self, backend: str, fallback: str = "") -> str:
        """核心显示名。CRISPASR 会补上目前选定的加速版本（Vulkan／CUDA／CPU）。"""
        label = self._BACKEND_LABELS.get(backend)
        if label is None:
            return fallback or backend
        if backend == "crispasr":
            try:
                from downloader import crispasr_variants
                v = self._crisp_variant()
                meta = crispasr_variants().get(v)
                if meta:
                    kind = "CPU" if meta["gpu_backend"] is None else "GPU"
                    return f"{kind} · CRISPASR（{meta.get('short') or meta['label']}）"
            except Exception:
                pass
        return label

    def set_backend(self, idx) -> dict:
        # 热切换：记住选择即可，实际加载由前端「下载并加载模型」触发。
        backend = self._BACKENDS.get(int(idx) if str(idx).isdigit() else 0, "openvino")
        label = self._backend_label(backend)
        self._persist_backend(backend)
        self._emit_status()
        active = getattr(self, "_active_backend", "openvino")
        if backend == active:
            return {"ok": True, "backend": backend, "restartRequired": False,
                    "message": f"「{label}」已是目前使用的核心。"}
        return {"ok": True, "backend": backend, "restartRequired": False,
                "message": (f"已选定「{label}」。点「下载并加载模型」即可热切换"
                            f"（首次启用会自动下载对应模型）。")}

    def _persist_backend(self, backend: str):
        self.settings.update({"backend": backend})

    def _emit_status(self):
        """选择一持久化就推一次 status：顶栏状态点据此立刻翻成「待切换」等，
        而不是等下一次加载事件才刷新（实机：选了另一核心后状态点还亮着「模型已就绪」）。"""
        try:
            self._emit("status", {"modelReady": bool(getattr(self.engine, "ready", False))})
        except Exception:
            pass

    def get_model_options(self) -> dict:
        """核心/模型阶层 + 目前选择 + 每模型对应架构标签（前端渲染下拉用）。"""
        cur_core, cur_model = self._current_selection()
        order, by_core = [], {}
        for core_label, model_label, be, _patch in _MODEL_CATALOG:
            if core_label not in by_core:
                by_core[core_label] = []
                order.append(core_label)
            by_core[core_label].append({
                "label": model_label, "backend": be,
                "arch": self._backend_label(be, be),
                "note": self._note_for(model_label),
            })
        active = getattr(self, "_active_backend", None)
        return {
            "cores": [{"label": c, "models": by_core[c]} for c in order],
            "current": {"core": cur_core, "model": cur_model},
            "activeArch": self._backend_label(active, "") if active else "",
            # 自选外部 GGUF（issue #12）面板数据：三项设置 + 文件是否在 + 可选架构
            "custom": self._custom_model_info(),
        }

    def set_model(self, core_label: str, model_label: str) -> dict:
        """选定 (核心,模型) → 写对应 settings 键、回是否需重启。"""
        entry = next((e for e in _MODEL_CATALOG
                      if e[0] == core_label and e[1] == model_label), None)
        if entry is None:   # 防呆：退回该核心首项 / 目录首项
            entry = next((e for e in _MODEL_CATALOG if e[0] == core_label),
                         _MODEL_CATALOG[0])
        core_label, model_label, backend, patch = entry

        cur = self.settings.update({"backend": backend, **patch})

        arch = self._backend_label(backend, backend)
        # 热切换：任何时刻都支持就地切换。转录/加载进行中 → 前端禁用切换
        # （canLoadNow=False），此处置灰只影响「立即加载」，选择本身仍被记住。
        identity_changed = (self._identity_for(backend, cur)
                            != getattr(self, "_active_identity", None))
        busy = self._loading or self._transcribing
        can_load_now = not busy
        if identity_changed:
            if busy:
                msg = (f"已记住「{core_label} · {model_label}」（{arch}）。"
                       f"当前有任务进行中，完成后可点「下载并加载模型」热切换。")
            else:
                msg = (f"已选定「{core_label} · {model_label}」（{arch}）。"
                       f"点「下载并加载模型」即可热切换（不需重启）。")
        else:
            msg = f"「{core_label} · {model_label}」已是目前使用的模型。"
        note = self._note_for(model_label)
        extra = {}
        if patch.get("crisp_model") in _CUSTOM_CASR_MODELS:
            # 自选外部 GGUF：面板数据一并回传；还没选主模型时引导去面板选文件
            extra["custom"] = self._custom_model_info(cur)
            if not extra["custom"]["model"]:
                msg = "已选定「自定义外部 GGUF」。请在下方面板选择主模型文件并点「套用」。"
        if note:                          # 模型提示 → 一并提醒
            msg += "\n" + note
        self._emit_status()
        return {
            "ok": True, "core": core_label, "model": model_label,
            "backend": backend, "arch": arch, "restartRequired": False,
            "canLoadNow": can_load_now,
            "identityChanged": identity_changed,
            "note": note,
            "message": msg,
            **extra,
        }

    def request_load(self, allow_unverified_once: bool = False) -> dict:
        """前端「下载并加载模型」→ 触发背景加载（读已持久化的 backend 选择）。

        仅在尚未加载时有效（start_load 内含 guard）。下载/加载进度经 SSE
        "progress" 事件推送，完成时 "status" 事件 modelReady=True、loadDone=True；
        失败时同一事件带 error（及 errorKind / certUntrusted），界面显式显示。

        allow_unverified_once：加载因「证书不受信任」失败后，使用者在横幅上
        选了「仅此一次」——这一次加载里，证书不受信任的下载改为不验证
        （线程局部、不写设置；见 start_load 与 downloader.set_tls_insecure_once）。
        """
        already = self._loaded or self._loading
        self.start_load(allow_unverified_once=allow_unverified_once)
        return {"ok": True, "loading": True, "alreadyLoaded": bool(self._loaded),
                "wasBusy": bool(already)}

    def get_languages(self) -> dict:
        """识别语言清单：OpenVINO 用 processor.supported_languages，其余用常用清单。

        value="" 代表自动检测（transcribe 会转成 None）；其余 value 即引擎接受的
        语言字符串（如 "Chinese"）。
        """
        langs = None
        try:
            proc = getattr(self.engine, "processor", None)
            if proc is not None and getattr(proc, "supported_languages", None):
                langs = list(proc.supported_languages)
        except Exception:
            langs = None
        if not langs:
            langs = _COMMON_LANGS
        return {"languages": [{"label": "自动检测", "value": ""}]
                + [{"label": l, "value": l} for l in langs]}

    def _crispasr_dir(self) -> Path:
        # 用 core.BASE_DIR（frozen 时 = sys.executable 旁；非 webview_backend 的
        # __file__，后者在 onefile 冻结后指向 _MEIPASS 临时目录）→ 才找得到随包
        # 附带／执行时下载到 exe 旁的 crispasr/ 核心。
        s = self._settings_raw()
        app_dir = getattr(core, "BASE_DIR", BASE_DIR)
        return Path(s.get("crispasr_dir", str(app_dir / "crispasr")))

    def _crisp_variant(self) -> str:
        """目前选定的加速版本；settings 没有就依硬件推荐一个并记住。"""
        from downloader import (crispasr_variants, recommend_crispasr_variant)
        s = self._settings_raw()
        v = s.get("crisp_variant")
        if v in crispasr_variants():
            return v
        try:
            v = recommend_crispasr_variant()["recommended"]
        except Exception:
            v = "vulkan"
        self._persist_setting("crisp_variant", v)
        return v

    def get_accel(self) -> dict:
        """返回硬件检测结果 + 加速版本菜单（供前端「推理加速版本」区块渲染）。

        加速版本只对 CrispASR 引擎有意义：选 OpenVINO 时 applicable=False
        （前端据此隐藏该区块），CrispASR 时列出全部 Vulkan/CUDA/CPU build。
        """
        from downloader import (recommend_crispasr_variant, installed_crispasr_info,
                                _CRISPASR_VERSION, crispasr_version_lookup_failed)
        backend = self._persisted_backend()
        if backend != "crispasr":
            return {"ok": True, "applicable": False, "engine": backend,
                    "options": [], "selected": None, "recommended": None,
                    "reason": "", "hardware": None, "installed": None,
                    "latest": _CRISPASR_VERSION, "needsDownload": False,
                    "versionStale": False}
        try:
            info = recommend_crispasr_variant()
        except Exception as e:
            traceback.print_exc()
            return {"ok": False, "applicable": True, "engine": backend,
                    "error": f"硬件检测失败：{e}", "options": []}
        installed = installed_crispasr_info(self._crispasr_dir())
        selected  = self._crisp_variant()
        return {
            "ok": True,
            "applicable": True,
            "engine": backend,
            "selected": selected,
            "recommended": info["recommended"],
            "reason": info["reason"],
            "options": info["options"],
            "hardware": info["hardware"],
            "installed": installed,          # {"version","variant"}；None＝尚未安装
            "latest": _CRISPASR_VERSION,
            # 已装但版本／版本别不符 → 前端提示「加载时会自动重新下载」
            "needsDownload": (installed.get("version") != _CRISPASR_VERSION
                              or installed.get("variant") != selected),
            # latest 不是查来的而是回退值（查询失败：证书／限流／断网）→ 前端
            # 提示「最新版本」暂不可靠；点「下载并加载模型」时会重新查询
            "versionStale": crispasr_version_lookup_failed(),
        }

    def set_accel(self, variant: str) -> dict:
        """记住使用者选的加速版本。实际下载发生在下次加载模型时。"""
        from downloader import crispasr_variants, installed_crispasr_info, _CRISPASR_VERSION
        variants = crispasr_variants()
        if variant not in variants:
            return {"ok": False, "message": f"未知的加速版本：{variant}"}
        self._persist_setting("crisp_variant", variant)
        self._emit_status()
        meta = variants[variant]
        installed = installed_crispasr_info(self._crispasr_dir())
        fresh = (installed.get("version") == _CRISPASR_VERSION
                 and installed.get("variant") == variant)
        if fresh:
            return {"ok": True, "variant": variant, "restartRequired": False,
                    "message": f"已选用「{meta['label']}」（核心已就绪）。"}
        return {"ok": True, "variant": variant, "restartRequired": False,
                "message": (f"已记住「{meta['label']}」。点「下载并加载模型」时会一并下载该加速器"
                            f"（约 {meta['size_mb']} MB）并热切换。")}

    def list_devices(self) -> dict:
        vk, source = self._probe_gpu_devices()
        gpus = (vk.get("devices") if vk else []) or []
        # 「使用中」跟着实际加载的核心走：CrispASR 核心跑在 GPU 上（引擎的
        # -dev N 就是 diagnostics 清单里的 [N]），OpenVINO 核心跑在 CPU 上。
        # 旧实现把 CPU 一律写死成「使用中」——明明在用 GPU，模型页却显示
        # CPU 在干活；清单里没有对应的 GPU（核心退回 CPU 推理）时仍算 CPU。
        want = 0
        on_gpu = False
        if getattr(self, "_active_backend", "openvino") == "crispasr":
            want = self._vk_device_id(self._settings_raw())
            on_gpu = any(d.get("id") == want for d in gpus)
        cpu_desc = next((d.get("name") for d in (vk or {}).get("all_devices", [])
                         if d.get("is_cpu")), None)
        devices = [{"kind": "cpu", "name": _cpu_model_name(cpu_desc),
                    "note": "" if on_gpu else "使用中"}]
        for d in gpus:
            gb = d.get("vram_free", 0) / (1024 ** 3)
            vram = f"{gb:.1f} GB 可用" if gb else ""
            in_use = on_gpu and d.get("id") == want
            devices.append({"kind": "gpu", "name": d.get("name", "GPU"),
                            "note": " · ".join(p for p in (("使用中" if in_use else ""), vram) if p)})

        diag = {"level": None, "text": ""}
        try:
            if source is None:
                # 没有可用的检测器（crispasr 未就位）
                diag = {"level": "info",
                        "text": "GPU 检测需要 CrispASR 核心；启用 GPU 核心时会自动下载，"
                                "之后即可在此列出可用的独立显卡。目前仅 CPU 推理可用。"}
            elif vk and vk.get("error"):
                diag = {"level": "warn",
                        "text": f"GPU 检测未完成（{source}）：{vk['error']}　已自动改用 CPU 推理。"}
            elif not (vk and vk.get("devices")):
                diag = {"level": "info", "text": "未检测到可用的独立 GPU，仅 CPU 推理可用。"}
        except Exception as e:
            diag = {"level": "warn", "text": f"GPU 检测例外：{e}"}
        return {"devices": devices, "diag": diag}

    def _probe_gpu_devices(self):
        """返回 (探测结果 dict, 来源标签)；找不到检测器时回 (None, None)。

        走 CrispASR（crispasr.exe --diagnostics）。
        """
        try:
            from crisp_engine import probe_crispasr_devices, _find_exe
            cd = self._crispasr_dir()
            if _find_exe(cd):                       # 直接或子文件夹找到 crispasr.exe
                return probe_crispasr_devices(cd), "CrispASR"
        except Exception:
            traceback.print_exc()
        return None, None

    # ── 启动自检：每核心 × 每能力，实际探测文件/键路是否就绪 ─────────────
    #   status：green=已就绪 / yellow=缺但会自动下载 / red=缺且需处理 / na=不适用
    def health_check(self) -> dict:
        from downloader import (quick_check, quick_check_1p7b, quick_check_aligner,
                                quick_check_diarization, quick_check_crispasr,
                                quick_check_qwen3_asr_gguf,
                                quick_check_qwen3_asr_ja_gguf, quick_check_cohere2_gguf,
                                quick_check_firered_asr2_gguf,
                                find_aligner_gguf,
                                missing_files_aligner_gguf,
                                crispasr_variants, _CRISPASR_VERSION)
        s = self._settings_raw()
        model_dir = self._model_dir()
        crispasr_dir = self._crispasr_dir()

        def item(key, label, ok, ok_d, miss_d, downloadable=True):
            return {"key": key, "label": label,
                    "status": "green" if ok else ("yellow" if downloadable else "red"),
                    "detail": ok_d if ok else miss_d}

        def _vad_ok():
            try:
                if getattr(self.engine, "vad_sess", None) is not None:
                    return True
                base = Path(getattr(core, "_MEIPASS", BASE_DIR)) if getattr(core, "_MEIPASS", None) else BASE_DIR
                for p in (model_dir / "silero_vad_v4.onnx",
                          BASE_DIR / "ov_models" / "silero_vad_v4.onnx"):
                    if p.exists():
                        return True
            except Exception:
                pass
            return False

        # 共享：说话者分离（外部 ONNX，所有核心共享）＋ ffmpeg
        diar_ok = quick_check_diarization(model_dir)
        ff = self._resolve_ffmpeg()

        # OpenVINO（CPU）路径
        ov_size = s.get("cpu_model_size", "0.6B")
        ov_model_ok = quick_check_1p7b(model_dir) if "1.7B" in ov_size else quick_check(model_dir)
        ov = {
            "label": "OpenVINO（CPU：Qwen）", "backend": "openvino",
            "items": [
                item("model", f"ASR 模型（{ov_size}）", ov_model_ok,
                     "已下载", "未下载（启用时自动下载）"),
                item("vad", "语音分段 VAD（silero）", _vad_ok(), "已内置", "缺 VAD onnx", downloadable=False),
                item("fa", "时间轴对齐 FA（ForcedAligner .bin）", quick_check_aligner(model_dir),
                     "已下载", "未下载（约 939MB，启用对齐时下载）"),
            ],
        }

        # CRISPASR 路径：核心 exe + Qwen/Cohere/FireRedASR2 模型 + FA aligner gguf + 共享 diar
        #   核心的「就绪」条件含版本与加速版本 → 旧版或选了别的加速版本都算未就绪，
        #   会在加载时自动重新下载（消息里标明目前选的是哪一个 build）。
        variant = self._crisp_variant()
        variants_meta = crispasr_variants()
        vmeta = variants_meta.get(variant, variants_meta["vulkan"])
        core_ok = quick_check_crispasr(crispasr_dir, variant)
        qwen_quant = s.get("crisp_qwen_quant", "q8")
        cohere_quant = s.get("crisp_cohere_quant", "q8")
        firered_quant = s.get("crisp_firered_quant", "q4")
        fa_quant = s.get("crisp_fa_quant", "q5")
        crisp = {
            "label": (f"CRISPASR（{vmeta.get('short') or vmeta['label']}："
                      f"Qwen + Cohere + FireRedASR2）"),
            "backend": "crispasr",
            "items": [
                item("core", (f"CrispASR {_CRISPASR_VERSION} 核心"
                              f"（{vmeta.get('short') or vmeta['label']}）"),
                     core_ok, "已下载",
                     f"未下载或版本不符（约 {vmeta['size_mb']}MB，启用时下载）"),
                item("qwen", f"Qwen3-ASR-1.7B 模型（{qwen_quant.upper()}）",
                     quick_check_qwen3_asr_gguf(model_dir, qwen_quant),
                     "已下载", "未下载（启用时下载）"),
                item("qwen_ja", f"Qwen3-ASR-1.7B 日语动漫模型（{qwen_quant.upper()}）",
                     quick_check_qwen3_asr_ja_gguf(model_dir, qwen_quant),
                     "已下载", "未下载（日语增强，启用时下载）"),
                item("cohere2", f"Cohere Transcribe 2 模型（{cohere_quant.upper()}）",
                     quick_check_cohere2_gguf(model_dir, "cohere2", cohere_quant),
                     "已下载", "未下载（启用时下载）"),
                item("cohere2_nano", f"Cohere Transcribe 2 Nano 模型（{cohere_quant.upper()}）",
                     quick_check_cohere2_gguf(model_dir, "cohere2-nano", cohere_quant),
                     "已下载", "未下载（启用时下载）"),
                item("firered2", f"FireRedASR2-AED 模型（{firered_quant.upper()}）",
                     quick_check_firered_asr2_gguf(model_dir, firered_quant),
                     "已下载", "未下载（启用时下载；标点模型 FireRedPunc 随之一并下载）"),
                item("fa", f"时间轴对齐 FA（aligner gguf {fa_quant.upper()}）",
                     find_aligner_gguf(model_dir, fa_quant, crispasr_dir) is not None,
                     "已下载",
                     f"未下载（约 643MB，启用时下载到模型目录；缺 "
                     f"{', '.join(missing_files_aligner_gguf(model_dir, fa_quant))}）"),
            ],
        }
        # 自选外部 GGUF（issue #12）：指定了主模型才列这一项；外部文件缺了不会自动
        # 下载 → 红（downloadable=False），明细直接给缺失的文件路径。
        cinfo = self._custom_model_info(s)
        if cinfo["model"]:
            crisp["items"].append(
                item("custom", f"自选外部 GGUF（{Path(cinfo['model']).name}）",
                     cinfo["modelPresent"], "文件就位",
                     f"找不到文件：{cinfo['model']}", downloadable=False))
            if cinfo["aligner"] not in ("", self._CUSTOM_FA_OFF):
                crisp["items"].append(
                    item("custom_fa", "自选时间轴对齐器 GGUF", cinfo["alignerPresent"],
                         "文件就位", f"找不到文件：{cinfo['aligner']}",
                         downloadable=False))

        shared = [
            item("ffmpeg", "FFmpeg（视频抽音轨用）", bool(ff),
                 f"已检测：{ff}" if ff else "", "未下载（转录视频时自动下载解压）", downloadable=True),
            item("diar_shared", "说话者分离模型（OpenVINO/CRISPASR 共享）", diar_ok,
                 "已下载", "未下载（启用分离时自动下载）"),
        ]

        cores = [ov, crisp]

        # 红灯：缺且不可自动补（目前仅 VAD/ffmpeg 属此类）
        reds = sum(1 for c in cores for it in c["items"] if it["status"] == "red")
        yellows = sum(1 for c in cores for it in c["items"] if it["status"] == "yellow")
        return {
            "cores": cores, "shared": shared,
            "summary": {"red": reds, "yellow": yellows,
                        "ok": reds == 0},
            "activeBackend": getattr(self, "_active_backend", None),
        }

    def delete_history(self, name: str) -> dict:
        """删除 subtitles/ 里的一个历史字幕文件到回收站（Windows）。

        与 list_history/load_history 同一套 basename 防穿越约束。回收站
        删除走 PowerShell VisualBasic API；非 Windows／调用失败回退为普通
        删除（调用端如实收到 recycled=False）。文件不存在回 ok=False。
        """
        safe = Path(str(name or "").replace("\\", "/")).name
        d = Path(getattr(core, "SRT_DIR", BASE_DIR / "subtitles"))
        p = d / safe
        if not safe or safe.startswith("."):
            return {"ok": False, "error": "路径不合法"}
        try:
            if d.resolve() not in p.resolve().parents:
                return {"ok": False, "error": "路径不合法"}
        except Exception:
            return {"ok": False, "error": "路径不合法"}
        if not p.is_file():
            return {"ok": False, "error": "找不到文件"}

        recycled = False
        if sys.platform == "win32":
            try:
                import subprocess
                # 单引号转义：文件名含 ' 时以 '' 闭合再重启字符串
                ps = ("Add-Type -AssemblyName Microsoft.VisualBasic; "
                      "[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile("
                      f"'{str(p).replace(chr(39), chr(39)*2)}', "
                      "'OnlyErrorDialogs', 'SendToRecycleBin')")
                r = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps],
                    capture_output=True, timeout=15,
                    creationflags=0x08000000)
                recycled = (r.returncode == 0 and not p.exists())
            except Exception:
                traceback.print_exc()
        if not recycled:
            try:
                p.unlink()
            except OSError as e:
                return {"ok": False, "error": f"删除失败：{e}"}
        return {"ok": True, "recycled": recycled}

    # ── 设置（读写既有 settings.json）───────────────────────
    def get_settings(self) -> dict:
        s = self.settings.read()

        def _scale(v):
            # 坏值（手改 JSON、旧请求残留）不能让整个设置接口抛异常——那会让
            # 设置页永远打不开，只能手改 settings.json 才能恢复。
            try:
                return max(50, min(300, int(v)))
            except (TypeError, ValueError):
                return 100
        # 简繁词汇转换已从设置页移除：引擎固定输出模型原文（简体）。
        return {
            "scale": _scale(s.get("ui_scale", 100)),
            "modelDir": s.get("model_dir", ""),
            "format": s.get("output_format", "srt"),
            "mirror": s.get("hf_mirror", ""),
            "ffmpeg": s.get("ffmpeg_path", ""),
            "theme": s.get("appearance", "dark"),   # 外观默认深色（设计系统「仪器台」主视觉；与 css :root 默认 token 一致）
            "uiLang": s.get("ui_lang", "简体中文"),
            # FA 对齐器量化档（CrispASR 核心；q4/q5/q8/f16，bf16 视同 f16）
            "faQuant": s.get("crisp_fa_quant", "q5"),
            # VAD 灵敏度与每段最长秒数已改任务自适应（无设置项，见 _apply_chunk_secs
            # 与 app._vad_segment_auto）；settings.json 里的旧键忽略不读。
            "modelMode": (s.get("model_mode") if s.get("model_mode") in ("basic", "advanced")
                          else "basic"),
            # 证书验证失败时，是否仍「不验证」地下载**没有哈希保护**的文件
            # （默认关；有哈希保护的下载不受影响，见 downloader._download_file_impl）
            "tlsInsecure": _truthy(s.get("tls_allow_unverified", False)),
        }

    # 设置值的类型归一：入库前逐键校验。此前只有 faQuant 有白名单，其余原样
    # 落盘——一次 scale:null 之类的请求会先被写进 settings.json，之后每次读
    # 设置都抛异常。
    _STR_KEYS = ("format", "mirror", "ffmpeg", "theme", "uiLang", "modelMode")

    @classmethod
    def _normalize_setting(cls, k: str, v):
        """返回 (是否写入, 归一后的值)。"""
        if k == "faQuant":
            # FA 量化档白名单：q4/q5/q8/f16（bf16 视同 f16，见 downloader）
            return (str(v) in ("q4", "q5", "q8", "f16", "bf16")), v
        if k == "scale":
            try:
                return True, max(50, min(300, int(v)))
            except (TypeError, ValueError):
                return False, None
        if k == "tlsInsecure":
            # 与读取、套用两侧同一套严格布尔：bool("false") 是 True，字符串形式的
            # 「关」落库后下次启动就变成「开」
            return True, _truthy(v)
        if k in cls._STR_KEYS:
            if v is None:
                return False, None
            return True, str(v)
        return True, v

    def set_settings(self, patch: dict) -> dict:
        old_model_dir = self._model_dir()
        patch = patch or {}
        mapped = {}
        key_map = {"scale": "ui_scale", "format": "output_format",
                   "mirror": "hf_mirror", "ffmpeg": "ffmpeg_path", "theme": "appearance",
                   "uiLang": "ui_lang", "modelMode": "model_mode",
                   "faQuant": "crisp_fa_quant", "tlsInsecure": "tls_allow_unverified"}
        for k, v in patch.items():
            if k in key_map:
                ok, v = self._normalize_setting(k, v)
                if not ok:
                    continue
                mapped[key_map[k]] = v
        # 模型下载位置：非空 → 创建目录并记绝对路径；空 → 回退默认（exe 旁 ov_models/）。
        # 变更后需重启才对新位置生效（已加载的引擎仍指向旧目录）。
        self._model_dir_changed = False
        if "modelDir" in patch:
            raw = str(patch.get("modelDir") or "").strip().strip('"')
            if raw:
                try:
                    d = Path(raw).expanduser()
                    d.mkdir(parents=True, exist_ok=True)
                    new_dir = str(d)
                    self._model_dir_changed = (new_dir != str(old_model_dir))
                    mapped["model_dir"] = new_dir
                except Exception:
                    pass          # 无效路径 → 不写入
            else:
                self._model_dir_changed = "model_dir" in self.settings.read()
                self.settings.remove("model_dir")      # 空 → 回退默认位置
        if mapped:
            cur = self.settings.update(mapped)
        else:
            cur = self.settings.read()
        # ── 实时套用副作用（与 app.py 的 _on_*_change 对齐）──────────────
        if "mirror" in patch:
            self._apply_mirror(patch["mirror"])
        if "format" in patch:
            self._apply_output_format(patch["format"])
        if "theme" in patch and self._theme_cb:    # 通知窗口层同步标题栏深浅
            try:
                self._theme_cb(patch["theme"])
            except Exception:
                pass
        if "tlsInsecure" in patch:
            self._apply_tls_insecure(mapped.get("tls_allow_unverified",
                                                 self.settings.read().get("tls_allow_unverified")))
        result = self.get_settings()
        if getattr(self, "_model_dir_changed", False):
            result["modelDirChanged"] = True
            result["message"] = "模型下载位置已更新。已下载的模型不会自动迁移；下次下载将存入新位置（重启后生效）。"
        return result

    def set_theme_callback(self, cb):
        """由 app_webview 注册：theme 变更时调用 cb(theme_str) 同步窗口标题栏深浅。"""
        self._theme_cb = cb

    # ── 自绘标题栏（原生 WebView 窗口）──────────────────────────
    #   原生窗口没有系统标题栏，页面顶栏兼任：最小化 / 最大化 / 关闭 / 拖动经
    #   GET/POST /api/window 到这里，再交给 app_webview 登记的窗口控制器。
    #   没有控制器（浏览器标签页、Edge fallback、局域网端点）→ native=False，
    #   页面据此不显示那三个窗口按钮。
    def set_window_controller(self, ctrl):
        """由 app_webview 在开窗前注册：控制器提供 info / begin_drag / move /
        minimize / toggle_maximize / close。"""
        self._win_ctrl = ctrl

    def window_info(self) -> dict:
        ctrl = getattr(self, "_win_ctrl", None)
        if ctrl is None:
            return {"native": False, "maximized": False}
        try:
            return ctrl.info()
        except Exception as e:
            return {"native": False, "maximized": False, "error": str(e)}

    @staticmethod
    def _finite(body: dict, key: str) -> float:
        """JSON 里的数字字段：非有限值（NaN / inf）、字符串一律当 0，并夹在 ±1e4
        （一次拖动增量不该有上万像素，防止把窗口甩到屏幕外找不回来）。"""
        try:
            v = float(body.get(key) or 0)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(v):
            return 0.0
        return max(-1e4, min(1e4, v))

    def window_action(self, body: dict) -> dict:
        body = body or {}
        ctrl = getattr(self, "_win_ctrl", None)
        if ctrl is None:
            return {"ok": False, "native": False, "error": "not a native window"}
        action = str(body.get("action", "") or "")
        try:
            if action == "drag-start":
                return ctrl.begin_drag(self._finite(body, "x"), self._finite(body, "y"))
            if action == "move":
                return ctrl.move(self._finite(body, "dx"), self._finite(body, "dy"))
            if action == "minimize":
                return ctrl.minimize()
            if action == "toggle-max":
                return ctrl.toggle_maximize()
            if action == "close":
                return ctrl.close()
        except Exception as e:
            return {"ok": False, "error": str(e)}
        return {"ok": False, "error": "unknown action"}

    def persisted_theme(self) -> str:
        """目前持久化的外观设置（light/dark/system），供窗口层决定初始标题栏。默认深色。"""
        return self._settings_raw().get("appearance", "dark") or "dark"

    def _persist_setting(self, key: str, value):
        """写单个设置键到 settings.json（保留其他键）。"""
        self.settings.update({key: value})

    def _apply_mirror(self, base):
        try:
            import downloader as _dl
            _dl.set_mirror((base or "").strip())
        except Exception:
            pass

    def _apply_output_format(self, fmt):
        try:
            import subtitle_lines as _subs
            _subs.OUTPUT_FORMAT = "txt" if str(fmt).lower() == "txt" else "srt"
        except Exception:
            pass

    def _apply_tls_insecure(self, ok):
        """把「允许证书不受信任时继续下载」套用到下载模块（默认关）。"""
        try:
            import downloader as _dl
            on = _truthy(ok)
            _dl.set_tls_insecure(on)
            if on:
                # 开关一开，此前因证书失败的版本查询就能成功：立即作废「查询
                # 失败」得来的缓存，否则仍按启动时回退的保底版本下载（见
                # downloader.refresh_crispasr_version）。
                _dl.refresh_crispasr_version(force=True)
        except Exception:
            pass

    def _apply_runtime_prefs(self):
        """启动时把持久化偏好一次套用到各引擎模块全域。

        在 start_load() 之前调用 → 模块标志先就位，镜像/输出格式皆于首次转录前生效。
        （VAD 灵敏度已改自动重试、无设置项，见 app._vad_segment_auto。）
        """
        s = self._settings_raw()
        self._apply_mirror(s.get("hf_mirror", ""))
        self._apply_output_format(s.get("output_format", "srt"))
        self._apply_tls_insecure(s.get("tls_allow_unverified", False))

    # ── 转录队列（transcription_queue.TaskQueue 的包装 + 磁盘持久化）───────
    #   语义：
    #     • 空闲自动跑、运行中只排队（单 worker 串行）；录音分段优先入队
    #     • 刷新/断连 → 暂停（运行中转 paused、排队保留），点「继续」接着跑
    #     • 关窗不再清空：未完成任务留在 queue-spool/，下次启动恢复为「排队中
    #       （队列已暂停）」；终态任务连输入文件进 queue-archive/，重启后仍可
    #       「查看」与回放（刷新丢失 File 对象的问题一并解决），失败可重试
    #   保留：归档最近 _QUEUE_ARCHIVE_KEEP 条、不超过 _QUEUE_ARCHIVE_DAYS 天。
    _QUEUE_ARCHIVE_KEEP = 10
    _QUEUE_ARCHIVE_DAYS = 7.0

    def _queue_event(self, kind: str, job: dict):
        """队列事件 → SSE（event=queue）。job 已脱敏（无 fn），可直接序列化。

        终态时把输入文件从暂存搬进归档：完成后可「查看」并回放音轨（刷新/
        重启后仍在），失败/取消可「重试」。meta.hidden 的任务（录音分段等
        同步接口的临时任务）不入档，直接清理。
        """
        jid = str(job.get("id") or "")
        hidden = bool((job.get("meta") or {}).get("hidden"))
        if kind == "finished" and not hidden:
            res = self._tx_queue.job_result(jid)
            if res is not None:
                self._job_results[jid] = res
        if kind in ("finished", "failed", "cancelled"):
            if hidden:
                self._drop_spool(jid)
            else:
                self._archive_job(kind, job)
                self._prune_archive()
        payload = {"kind": kind, **job, "hasResult": jid in self._job_results}
        if not hidden and kind in ("finished", "failed", "cancelled"):
            # 「查看 / 重试」按钮依据的两个派生字段只在 queue_status 快照里附加
            # 过：前端处理失败事件时只合并事件字段、不刷新快照，行上就一直
            # 没有 retryable——要等下一次别的队列操作才冒出来。事件里一并带上。
            has_audio = self.queue_audio_path(jid) is not None
            payload["hasAudio"] = has_audio
            payload["retryable"] = kind in ("failed", "cancelled") and has_audio
        self._emit("queue", payload)
        if hidden and kind in ("finished", "failed", "cancelled"):
            # 录音分段的临时任务：终态即从列表移除，避免长会话里无限累积
            self._tx_queue.drop(jid)

    # ── 输入暂存 + 结果归档（磁盘持久化）───────────────────────────────
    #   spool/<sid>/   ：未完成任务（queued/running/paused）→ 重启后恢复排队
    #   archive/<jid>/ ：终态任务（finished/failed/cancelled）→ 查看/回放/重试
    #   两处都是「input.<ext> + meta.json」，目录可整体搬迁（任务完成即搬归档）。
    def queue_spool_root(self) -> Path:
        """未完成任务输入暂存根目录。"""
        return self._queue_spool

    def queue_archive_root(self) -> Path:
        """已完成任务归档根目录（结果 + 输入文件）。"""
        return self._queue_archive

    def new_spool_dir(self) -> Path:
        """建一个新的任务暂存目录，返回其路径。"""
        import uuid
        self._queue_spool.mkdir(parents=True, exist_ok=True)
        d = self._queue_spool / uuid.uuid4().hex
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _rm_spool_dir(d) -> None:
        try:
            import shutil
            shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass

    @staticmethod
    def _write_json(path: Path, obj: dict) -> None:
        """原子写 JSON（唯一临时名 + 原子替换，进程被杀不留半截文件）。

        临时名用 mkstemp 生成：固定名 meta.json.tmp 在双实例／杀软占用时会互相
        截断或 replace 失败；meta 写丢的任务重启后会被当成脏目录清掉。
        """
        import os
        import tempfile
        try:
            from instance_lock import atomic_replace
        except Exception:
            atomic_replace = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=str(path.parent),
                                            prefix=path.name + ".", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(json.dumps(obj, ensure_ascii=False))
                if atomic_replace is not None:
                    atomic_replace(tmp_name, str(path))
                else:
                    os.replace(tmp_name, path)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception:
            traceback.print_exc()

    @staticmethod
    def _read_json(path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _write_spool_meta(self, spool: Path, opts: dict, label: str,
                          meta: dict, input_name: str) -> None:
        """把「恢复所需」的一切写进暂存目录（不含绝对路径，搬迁后仍可用）。"""
        portable = {k: v for k, v in (opts or {}).items()
                    if k not in ("path", "spool", "size")}
        self._write_json(Path(spool) / "meta.json", {
            "opts": portable, "input": input_name, "label": label,
            "meta": dict(meta or {}), "created_at": time.time()})

    def _drop_spool(self, jid: str) -> None:
        d = self._job_spool.pop(jid, None)
        if d is not None:
            self._rm_spool_dir(d)

    def _archive_job(self, kind: str, job: dict) -> None:
        """终态：暂存目录整体搬进归档，并写归档 meta（结果/错误/输入名）。"""
        jid = str(job.get("id") or "")
        spool = self._job_spool.pop(jid, None)
        if not spool or not Path(spool).is_dir():
            return
        spool = Path(spool)
        dest = self._queue_archive / jid
        try:
            self._rm_spool_dir(dest)
            self._queue_archive.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.move(str(spool), str(dest))
        except Exception:
            traceback.print_exc()
            self._rm_spool_dir(spool)
            return
        sp_meta = self._read_json(dest / "meta.json") or {}
        res = self._job_results.get(jid) or {}
        rec = {
            "id": jid, "label": job.get("label", ""),
            "name": (job.get("meta") or {}).get("name") or job.get("label", ""),
            "size": int((job.get("meta") or {}).get("size") or 0),
            "state": "finished" if kind == "finished" else kind,
            "error": job.get("error"),
            "opts": sp_meta.get("opts") or {},
            "input": sp_meta.get("input") or "",
            "srtPath": res.get("srtPath"),
            "segments": res.get("segments"),
            "finished_at": time.time(),
        }
        self._write_json(dest / "meta.json", rec)
        self._archive[jid] = rec

    def _prune_archive(self) -> None:
        """归档保留策略：最近 N 条且不超过 D 天；其余连输入文件一起删。"""
        try:
            items = sorted(self._archive.values(), key=lambda m: m.get("finished_at") or 0)
            now = time.time()
            drop = []
            for i, m in enumerate(items):
                too_old = now - (m.get("finished_at") or 0) > self._QUEUE_ARCHIVE_DAYS * 86400
                too_many = (len(items) - i) > self._QUEUE_ARCHIVE_KEEP
                if too_old or too_many:
                    drop.append(str(m.get("id")))
            for jid in drop:
                self._archive.pop(jid, None)
                self._job_results.pop(jid, None)
                # 重启恢复的归档任务会把归档目录登记进 _job_spool，这里要一并
                # 摘掉，否则留下指向已删目录的陈旧映射
                self._job_spool.pop(jid, None)
                self._rm_spool_dir(self._queue_archive / jid)
        except Exception:
            traceback.print_exc()

    def _purge_stale_spool(self, max_age_hours: float = 168.0) -> None:
        """清掉没有 meta.json 的脏暂存目录（异常退出残留）；有 meta 的留给恢复。"""
        try:
            root = self._queue_spool
            if not root.is_dir():
                return
            now = time.time()
            for d in list(root.iterdir()):
                try:
                    if not d.is_dir():
                        continue
                    if (d / "meta.json").is_file():
                        continue       # 可恢复的任务，交给 _restore_queue
                    if now - d.stat().st_mtime > max_age_hours * 3600:
                        self._rm_spool_dir(d)
                except OSError:
                    pass
        except Exception:
            pass

    def queue_audio_path(self, jid: str) -> Path | None:
        """任务输入文件的现行路径（归档优先，其次暂存）；没有则 None。"""
        jid = str(jid or "")
        cands = []
        if jid in self._archive:
            cands.append(self._queue_archive / jid)
        sp = self._job_spool.get(jid)
        if sp is not None:
            cands.append(Path(sp))
        for d in cands:
            try:
                for p in sorted(d.iterdir()):
                    if p.is_file() and p.name.startswith("input"):
                        return p
            except OSError:
                continue
        return None

    def enqueue_from_upload(self, src: Path, filename: str, fields: dict) -> str:
        """把已落盘的上传文件移入 job spool 并入队，返回 job_id。

        输入统一改名为 input<ext>（恢复/回放时路径可预测），原始文件名留在
        meta 里供字幕命名；同目录写 meta.json，重启后即可把任务恢复排队。
        HTTP 的 /api/enqueue 用它：请求立刻返回 job_id，worker 之后从 spool
        读文件，不再依赖「连接还活着」。入队失败（队列满）时清掉刚建的空目录。
        """
        import shutil
        spool = self.new_spool_dir()
        safe = Path(str(filename).replace("\\", "/")).name or "upload"
        if not safe or safe.startswith("."):
            safe = "upload"
        suffix = Path(safe).suffix
        dest = spool / ("input" + suffix)
        try:
            shutil.move(str(src), str(dest))
        except Exception:
            self._rm_spool_dir(spool)      # 跨盘复制失败／源文件被占用 → 别留下空目录
            raise
        fields = fields or {}
        opts = {
            "path": str(dest),
            "name": filename,
            "size": dest.stat().st_size,
            "spool": str(spool),
            "language": (fields.get("language") or "").strip() or None,
            "diarize": (fields.get("diarize", "") or "").lower() in ("1", "true", "on", "yes"),
            "nSpeakers": fields.get("n_speakers", ""),
            "align": (fields.get("align", "1") or "").lower() in ("1", "true", "on", "yes"),
            "hint": fields.get("hint", ""),
        }
        meta = {"name": filename, "size": opts["size"]}
        self._write_spool_meta(spool, opts, filename, meta, dest.name)
        try:
            return self.enqueue_transcribe(opts, extra_meta=meta)
        except Exception:
            self._rm_spool_dir(spool)
            raise

    def enqueue_transcribe(self, opts: dict, progress_cb=None, front: bool = False,
                           extra_meta: dict | None = None, box: dict | None = None,
                           done_event=None) -> str:
        """把一个转录任务排入队列，立即返回 job_id。

        执行体复用 transcribe()（含切片/取消/输出命名全部语义）；排队中取消
        → 直接跳过，运行中取消 → cancel_job 会接通现有取消链（self._cancel +
        引擎 cancel_event）。并发上限由 TaskQueue(maxsize) 控制，超出抛错。

        front：插队到队首（录音分段等交互式任务优先）。
        extra_meta：附加到任务快照的元信息（hidden 的任务不入档）。
        box / done_event：同步接口用——结果或异常写进 box，完成时置位事件。
        """
        label = Path(str(opts.get("name") or opts.get("path") or "")).name or "transcribe"
        meta = {"name": label, "size": int(opts.get("size") or 0)}
        meta.update(extra_meta or {})
        holder: dict = {}

        def _progress(pct, status=""):
            jid = holder.get("jid")
            if not jid:
                return
            self._tx_queue.update_progress(jid, pct, status)
            # 进度带上 jobId → 前端只刷新对应队列行（其余进度事件保持原样）
            self._emit("progress", {"pct": pct, "status": status, "jobId": jid})

        def _job(_cancel_event):
            # 取消走 WebBackend.cancel()（cancel_job / queue_pause 接通），
            # 不走队内事件：引擎子进程终止、切片段间检查两条链路都挂在
            # self._cancel 上。
            try:
                res = self.transcribe(opts, progress_cb=_progress)
                if box is not None:
                    box["result"] = res      # 先写结果、后置位事件
            except BaseException as e:
                if box is not None:
                    box["error"] = e
                raise
            finally:
                if done_event is not None:
                    done_event.set()          # 等待方醒来时 box 一定已就绪
            return res

        import uuid as _uuid
        jid = _uuid.uuid4().hex[:12]
        # 先登记暂存目录再入队：任务可能在 submit 返回前就瞬间完成并触发
        # 终态清理（_drop_spool），否则会漏删目录（实测竞态）。
        if opts.get("spool"):
            self._job_spool[jid] = Path(opts["spool"])
        holder["jid"] = jid
        try:
            self._tx_queue.submit(_job, label=label, meta=meta,
                                  front=front, job_id=jid)
        except Exception:
            self._job_spool.pop(jid, None)
            raise
        return jid

    # ── 启动恢复 / 同步接口 / 重试 / 排序 ────────────────────────────────
    def _restore_queue(self) -> None:
        """启动恢复：归档里的终态任务 + 暂存里的未完成任务。

        未完成任务恢复后**先把队列置为暂停**：不替使用者决定要不要继续烧
        GPU；页面上点「继续」即按原顺序接着跑。
        """
        # 1) 归档（重启后仍可查看/回放/重试）
        try:
            self._queue_archive.mkdir(parents=True, exist_ok=True)
            for d in list(self._queue_archive.iterdir()):
                if not d.is_dir():
                    continue
                rec = self._read_json(d / "meta.json")
                if not rec:
                    self._rm_spool_dir(d)      # 无 meta 的脏目录
                    continue
                jid = str(rec.get("id") or d.name)
                rec["id"] = jid
                self._archive[jid] = rec
                self._job_spool[jid] = d
                if rec.get("state") == "finished" and rec.get("segments") is not None:
                    self._job_results[jid] = {
                        "segments": rec.get("segments"),
                        "srtPath": rec.get("srtPath")}
                self._tx_queue.adopt(
                    jid, label=rec.get("label") or rec.get("name") or "",
                    meta={"name": rec.get("name") or "", "size": rec.get("size") or 0},
                    state=rec.get("state") or "finished", error=rec.get("error"))
            self._prune_archive()
        except Exception:
            traceback.print_exc()

        # 2) 暂存里的未完成任务 → 恢复排队（保持创建顺序）
        entries = []
        try:
            if self._queue_spool.is_dir():
                for d in self._queue_spool.iterdir():
                    if not d.is_dir():
                        continue
                    meta = self._read_json(d / "meta.json")
                    if not meta or not meta.get("opts"):
                        continue
                    entries.append((meta.get("created_at") or 0, d, meta))
                entries.sort(key=lambda x: x[0])
        except Exception:
            traceback.print_exc()
        if entries:
            # 先暂停再恢复：否则 worker 会立刻开跑，等于替使用者决定继续烧 GPU
            self._tx_queue.pause()
        restored = 0
        for _ts, d, meta in entries:
            opts = dict(meta.get("opts") or {})
            inp = str(meta.get("input") or "")
            path = d / inp if inp else None
            if path is None or not path.is_file():
                self._rm_spool_dir(d)
                continue
            try:
                opts.update({"path": str(path), "spool": str(d),
                             "size": (meta.get("meta") or {}).get("size")
                                     or path.stat().st_size})
                self.enqueue_transcribe(opts, extra_meta=meta.get("meta"))
                restored += 1
            except Exception:
                traceback.print_exc()
        if restored and not self._tx_queue.is_paused():
            self._tx_queue.pause()

    def transcribe_via_queue(self, opts: dict, progress_cb=None, on_job=None) -> dict:
        """同步接口（/api/transcribe）也走队列：与批量任务串行，不再抢识别 gate。

        任务标记 hidden：不占队列面板、不归档；阻塞到任务结束，失败原样抛出。
        on_job(job_id) 在入队后回调，供 HTTP 层挂断连取消。
        """
        box: dict = {}
        ev = threading.Event()
        jid = self.enqueue_transcribe(opts, progress_cb=progress_cb, front=True,
                                      extra_meta={"hidden": True, "source": "live"},
                                      box=box, done_event=ev)
        if on_job:
            try:
                on_job(jid)
            except Exception:
                pass
        # 带超时轮询，而不是无限等事件：任务若在「排队中／已暂停」被取消，
        # TaskQueue 对未启动的任务是直接跳过——执行体不跑，done_event 永不
        # 置位。纯等事件会让这个 HTTP 线程连同上传临时目录永久挂起（录音页
        # 后续分段全部卡死）。
        while not ev.wait(0.5):
            st = self._tx_queue.state_of(jid)
            if st == "cancelled" or st is None:      # 已终态且被移除（hidden）
                raise RuntimeError("已取消。")
        if "error" in box:
            raise box["error"]
        return box.get("result") or {}

    def queue_retry(self, jid: str) -> dict:
        """把失败/取消的任务重新排队（复用归档里的输入文件，不必重传）。"""
        jid = str(jid or "")
        rec = self._archive.get(jid)
        src = self.queue_audio_path(jid)
        if not rec or not src:
            return {"ok": False, "error": "找不到该任务的输入文件，无法重试"}
        spool = self.new_spool_dir()
        try:
            import shutil
            dest = spool / src.name
            shutil.copy2(str(src), str(dest))
            opts = dict(rec.get("opts") or {})
            opts.update({"path": str(dest),
                         "name": rec.get("name") or src.name,
                         "size": int(rec.get("size") or dest.stat().st_size),
                         "spool": str(spool)})
            label = rec.get("label") or opts["name"]
            meta = {"name": opts["name"], "size": opts["size"]}
            self._write_spool_meta(spool, opts, label, meta, dest.name)
            new_jid = self.enqueue_transcribe(opts, extra_meta=meta)
        except Exception as e:
            self._rm_spool_dir(spool)
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return {"ok": True, "jobId": new_jid, "queue": self.queue_status()}

    def queue_reorder(self, jid: str, before: str | None = None) -> dict:
        """调整「排队中」任务的顺序（前端拖动排序），返回最新快照。"""
        ok = self._tx_queue.move(str(jid or ""), str(before) if before else None)
        return {"ok": ok, "queue": self.queue_status()}

    def queue_status(self) -> dict:
        """队列快照（全部任务 + 当前运行 id + 是否暂停）。

        每个任务附：hasResult（有结果可查看）、archived（已进归档）、
        hasAudio（输入文件还在，可回放/重试）、retryable（失败/取消且可重试）
        —— 前端据此决定「查看 / 重试」按钮；刷新/重启后靠归档恢复。
        """
        jobs = self._tx_queue.status()
        for j in jobs:
            jid = str(j.get("id") or "")
            j["hasResult"] = jid in self._job_results
            j["archived"] = jid in self._archive
            j["hasAudio"] = self.queue_audio_path(jid) is not None
            j["retryable"] = (j.get("state") in ("failed", "cancelled")
                              and j["hasAudio"])
        return {"jobs": jobs,
                "current": self._tx_queue.current_id(),
                "paused": self._tx_queue.is_paused()}

    def queue_result(self, jid: str) -> dict | None:
        """任务结果（{segments, srtPath}）：内存优先，其次归档；未知 id → None。"""
        jid = str(jid or "")
        res = self._job_results.get(jid)
        if res is not None:
            return res
        rec = self._archive.get(jid)
        if rec and rec.get("segments") is not None:
            return {"segments": rec.get("segments"), "srtPath": rec.get("srtPath")}
        return None

    def cancel_job(self, jid: str) -> bool:
        """取消指定任务（排队中/已暂停→跳过；运行中→接通现有取消链）。"""
        ok = self._tx_queue.cancel(jid)
        if ok and self._tx_queue.current_id() == jid:
            self.cancel()                # 运行中：复用 /api/cancel 的取消链
        return ok

    def queue_clear_finished(self) -> dict:
        """清空「已完成/失败/已取消」的列表项（结果缓存与归档一并释放）。

        归档目录要显式删：本会话完成的任务在入档时已把目录从 _job_spool 摘掉，
        只调 _drop_spool 删不到它——结果是「清空」后它们重启又回来，而重启恢复
        的任务却被连归档输入一起删掉，同一个按钮两种语义。close_queue 的文档
        把「清空已完成」定为彻底清除，这里统一按它执行。
        """
        gone = self._tx_queue.clear_finished()      # 返回被移除的 id 列表
        for jid in gone:
            self._job_results.pop(jid, None)
            self._archive.pop(jid, None)
            self._drop_spool(jid)
            self._rm_spool_dir(self._queue_archive / jid)
        return {"ok": True, "removed": len(gone), "queue": self.queue_status()}

    def queue_pause(self) -> bool:
        """暂停队列（刷新/断连触发）：停派发 + 让运行中的任务尽快停下转 paused。"""
        cur = self._tx_queue.pause()
        if cur:
            self.cancel()                # 复用现有取消链（_cancel + 引擎 cancel_event）
        return True

    def queue_resume(self) -> dict:
        """恢复队列：被暂停的任务回到队首先跑。"""
        return {"ok": True, "resumed": self._tx_queue.resume()}

    def queue_on_client_gone(self) -> None:
        """前端页面断开（刷新/关标签）→ 暂停队列。

        不取消排队的任务：刷新回来后队列仍在，点「继续」接着跑（issue 反馈
        里明确要求「刷新/断连=暂停运行中、保留排队」）。空闲时不动作，避免
        无谓状态变化。
        """
        try:
            if self._tx_queue.current_id() and not self._tx_queue.is_paused():
                self.queue_pause()
        except Exception:
            traceback.print_exc()

    def close_queue(self) -> None:
        """关窗：让队列停下，但**保留**磁盘上的暂存与归档（下次启动恢复）。

        与早期「关窗清空」不同——未完成任务重启后继续排队（暂停态），已完成
        任务仍可查看/回放。要彻底清掉用「清空已完成」或手动删 queue-spool/。
        """
        try:
            if self._tx_queue.current_id():
                self._tx_queue.pause()      # 让运行中的任务收尾成 paused（保留输入）
                self.cancel()
            self._tx_queue.close(wait=True)
        except Exception:
            traceback.print_exc()
