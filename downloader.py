"""
模型完整性检查与自动下载工具

使用纯标准库（urllib）直接下载，支持断点续传。
不依赖 huggingface_hub / torch / transformers。

用法（命令行）：
    python downloader.py            ← 检查后自动下载缺少的模型
    python downloader.py --check    ← 只检查，不下载
"""
from __future__ import annotations

import hashlib
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def _ssl_ctx() -> ssl.SSLContext:
    """建立 SSL Context，优先序：certifi bundle → 系统默认。

    PyInstaller EXE 中 Python 的 CA bundle 路径常失效，
    certifi 包自带 Mozilla cacert.pem，是最可靠的修法。
    两者都失败就原样抛错——不再退回「不验证」：那条兜底既没有主机名单、
    也没有哈希保护，等于对任意证书放行（且从不留痕）。确有需要的网络环境
    走 _ssl_ctx_unverified() 那条受控降级（见 _download_file_impl）。
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    return ssl.create_default_context()


_SSL_UNVERIFIED_CTX: ssl.SSLContext | None = None
# 使用者显式开启的「证书不受信任也继续」（设置 tls_allow_unverified）。默认关：
# 证书验证失败本身正是中间人可主动制造的现象，不能替使用者决定放行。
_TLS_INSECURE_OK = False


def set_tls_insecure(ok: bool) -> None:
    """开关「证书不受信任时仍降级下载无哈希保护的文件」（由设置页驱动）。

    只认真正的布尔 / 数值 1：bool("false") 是 True，字符串一律不算开。
    """
    global _TLS_INSECURE_OK
    _TLS_INSECURE_OK = (ok is True
                        or (isinstance(ok, (int, float)) and not isinstance(ok, bool)
                            and ok == 1))


def _tls_insecure_ok() -> bool:
    return bool(_TLS_INSECURE_OK) or bool(getattr(_TLS_ONCE, "ok", False))


# 「仅此一次」：加载失败横幅上的「不验证证书继续下载」（issue #13）。与持久化
# 开关分开存——线程局部，只对发起模型加载的那条线程、且只在这一次加载期间
# 生效；加载结束即清，不落盘。HTTP 处理线程等并发跑的其它下载不受影响。
_TLS_ONCE = threading.local()


def set_tls_insecure_once(ok: bool = True) -> None:
    """打开／关闭本线程的「仅此一次」放行（webview_backend._load_worker 在
    一次加载的开头与结尾各调一次）。"""
    _TLS_ONCE.ok = bool(ok)


def clear_tls_insecure_once() -> None:
    _TLS_ONCE.ok = False


class TlsUntrustedError(RuntimeError):
    """HTTPS 证书验证失败，且这个下载没有哈希保护 → 拒绝自动改用「不验证」。

    独立成类：调用端（webview_backend._load_worker）据此判断该不该给出
    「仅此一次」入口。仍是 RuntimeError，旧调用端的 except 不受影响。
    """


def _ssl_ctx_unverified() -> ssl.SSLContext:
    """不验证证书的 SSL Context（单例）。

    用途：企业／校园网络（深信服等 HTTPS 代理）会用自己的根证书重签
    TLS 连接，Python 不认系统凭证库 → CERTIFICATE_VERIFY_FAILED（用户反馈
    实录：截图加载失败全文即此错误）。模型来源全为固定可信主机
    （huggingface.co / github.com），降级不验证的风险可控；调用端必须
    log_warn 留痕。
    """
    global _SSL_UNVERIFIED_CTX
    if _SSL_UNVERIFIED_CTX is None:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode    = ssl.CERT_NONE
        _SSL_UNVERIFIED_CTX = ctx
    return _SSL_UNVERIFIED_CTX

# ── 路径（PyInstaller 冻结时指向 EXE 旁边）────────────────────────────
# base_dir / FA 文件名 / 隐藏窗口样板收敛于 engine_types.py
import sys as _sys
from engine_types import base_dir, FA_BIN_NAME as _FA_BIN_NAME, \
    CREATE_NO_WINDOW as _CREATE_NO_WINDOW

BASE_DIR = base_dir()
_DEFAULT_MODEL_DIR = BASE_DIR / "ov_models"

# ── HuggingFace 仓库 ───────────────────────────────────────────────────
# 主要来源（dseditor 备份仓库）；失败时自动切换至备用来源
_HF_REPO_PRIMARY  = "dseditor/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO"
_HF_REPO_FALLBACK = "Echo9Zulu/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO"
_HF_BASE_PRIMARY  = f"https://huggingface.co/{_HF_REPO_PRIMARY}/resolve/main"
_HF_BASE_FALLBACK = f"https://huggingface.co/{_HF_REPO_FALLBACK}/resolve/main"
_HF_REPO  = _HF_REPO_PRIMARY   # 兼容旧版引用
_HF_BASE  = _HF_BASE_PRIMARY   # 兼容旧版引用
_VAD_URL  = "https://github.com/snakers4/silero-vad/raw/v4.0/files/silero_vad.onnx"
_UA       = "Mozilla/5.0 (compatible; STTMiniTool-downloader)"

# ── HuggingFace 镜像站 ─────────────────────────────────────────────────
# 中国大陆等地直连 huggingface.co 常逾时；可改走镜像（如 hf-mirror.com）。
# set_mirror() 设置后，_download_file() 会把所有 huggingface.co 的网址
# 改写到镜像网域；空字符串代表使用官方来源（默认）。
HF_OFFICIAL = "https://huggingface.co"
_MIRROR_BASE: str = ""   # 例："https://hf-mirror.com"


def set_mirror(base: str | None):
    """设置 HuggingFace 镜像站台基底网址（如 'hf-mirror.com' 或 'https://hf-mirror.com'）。

    传入空字符串或 None 表示恢复使用官方 huggingface.co。
    仅改写 huggingface.co 来源；GitHub 等其他网域不受影响。
    """
    global _MIRROR_BASE
    base = (base or "").strip().strip('"').strip("'").rstrip("/")
    if base:
        # 没写 scheme 的补 https://：否则拼出来的 "hf-mirror.com/…" 会让 urllib
        # 抛 ValueError: unknown url type，与使用者填的内容对不上号。
        if "://" not in base:
            base = "https://" + base
        from urllib.parse import urlsplit
        try:
            has_host = bool(urlsplit(base).hostname)
        except ValueError:      # 方括号不配对之类
            has_host = False
        if not has_host:
            base = ""            # 解析不出主机 → 当作没设，走官方来源
    _MIRROR_BASE = base


def _apply_mirror(url: str) -> str:
    """若已设置镜像且 url 指向 huggingface.co，改写为镜像网域。"""
    if _MIRROR_BASE and url.startswith(HF_OFFICIAL):
        return _MIRROR_BASE + url[len(HF_OFFICIAL):]
    return url

# ── 1.7B INT8 KV-cache 模型仓库 ───────────────────────────────────────
_HF_1P7B_REPO = "dseditor/Qwen3-ASR-1.7B-INT8_OpenVINO"
_HF_1P7B_BASE = f"https://huggingface.co/{_HF_1P7B_REPO}/resolve/main"

_1P7B_REQUIRED_BIN: list[str] = [
    "audio_encoder_model.bin",
    "thinker_embeddings_model.bin",
    "decoder_prefill_kv_model.bin",
    "decoder_kv_model.bin",
]
_1P7B_REQUIRED_OTHER: list[str] = [
    "audio_encoder_model.xml",
    "thinker_embeddings_model.xml",
    "decoder_prefill_kv_model.xml",
    "decoder_kv_model.xml",
    "prompt_template.json",
    "config.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "chat_template.json",
]

# ── 说话者分离模型（直接 URL，非 HF API）──────────────────────────────
_DIAR_BASE = "https://huggingface.co/altunenes/speaker-diarization-community-1-onnx/resolve/main"
DIAR_FILES: dict[str, str] = {
    "segmentation-community-1.onnx": f"{_DIAR_BASE}/segmentation-community-1.onnx",
    "embedding_model.onnx":          f"{_DIAR_BASE}/embedding_model.onnx",
}

# ── 必要文件清单 ───────────────────────────────────────────────────────
# 大型 .bin 附 SHA256；小型配置文件只检查存在即可。
REQUIRED_BIN: dict[str, str] = {
    "audio_encoder_model.bin":      "d892464d9b6986719dd6e5c3962b880a2708d874c2c9bdead8958581be2dacb9",
    "decoder_model.bin":            "cc4363c401f5faf41e2bfcb4aea80c72144b8ea66d13ca5ca62cf49421a25778",
    "thinker_embeddings_model.bin": "a7818fcbd77240fb8705bc47c2a15da98498056cdd419742b7685719b5dc2a44",
}
REQUIRED_OTHER: list[str] = [
    "audio_encoder_model.xml",
    "thinker_embeddings_model.xml",
    "decoder_model.xml",
    "config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
]

# ── SHA256 校验清单（下载时逐文件核对）────────────────────────────────
# 哈希取自 HuggingFace 官方 LFS oid（sha256）。键为「<仓库>/<文件名>」的
# 逻辑身份——镜像站改写只换域名，键不变，走镜像下载同样受校验保护。
# dseditor 与 Echo9Zulu 两仓库的 0.6B 文件逐字节一致，两把键同值。
# 校验时机是「下载完成后」而非存在性检查：上游曾更新过 FA .bin（旧本机
# 副本与当前上游内容不同但均可用），拿当前哈希卡存量安装会把能用的旧
# 模型判为损坏、白等 939MB 重下。GitHub Release（CrispASR 核心 zip）无
# 官方哈希 → 首次成功下载记录 TOFU pin（_save_pin），同 URL 再次下载
# 必须吻合 pin。
# ⚠ 上游对同路径文件重新上传时此表必须同步更新，否则校验会拒绝新文件。
_SHA256_MANIFEST: dict[str, str] = {
    # 0.6B OpenVINO INT8（主 / 备来源文件一致）
    "dseditor/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO/audio_encoder_model.bin":
        "d892464d9b6986719dd6e5c3962b880a2708d874c2c9bdead8958581be2dacb9",
    "dseditor/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO/decoder_model.bin":
        "cc4363c401f5faf41e2bfcb4aea80c72144b8ea66d13ca5ca62cf49421a25778",
    "dseditor/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO/thinker_embeddings_model.bin":
        "a7818fcbd77240fb8705bc47c2a15da98498056cdd419742b7685719b5dc2a44",
    "Echo9Zulu/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO/audio_encoder_model.bin":
        "d892464d9b6986719dd6e5c3962b880a2708d874c2c9bdead8958581be2dacb9",
    "Echo9Zulu/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO/decoder_model.bin":
        "cc4363c401f5faf41e2bfcb4aea80c72144b8ea66d13ca5ca62cf49421a25778",
    "Echo9Zulu/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO/thinker_embeddings_model.bin":
        "a7818fcbd77240fb8705bc47c2a15da98498056cdd419742b7685719b5dc2a44",
    # 1.7B INT8 KV-cache OpenVINO
    "dseditor/Qwen3-ASR-1.7B-INT8_OpenVINO/audio_encoder_model.bin":
        "f5698b1cb9461eb18099037edc9880c7df9fb54984955936a0a03f63a1d73969",
    "dseditor/Qwen3-ASR-1.7B-INT8_OpenVINO/thinker_embeddings_model.bin":
        "8b01e0fed57aeb1f28682541bf61100ec69e37043fe9dbc84307c39debfcd3db",
    "dseditor/Qwen3-ASR-1.7B-INT8_OpenVINO/decoder_prefill_kv_model.bin":
        "71aab69da4b909691d70e9d138308d0986d38b4bef28827f77b8b9cc1bbdb4ca",
    "dseditor/Qwen3-ASR-1.7B-INT8_OpenVINO/decoder_kv_model.bin":
        "15cf86e032bcf552e3b78b3dbed37c3b1933cab3b0689c2b99c9fa4fe6aa294e",
    # 说话者分离 ONNX
    "altunenes/speaker-diarization-community-1-onnx/segmentation-community-1.onnx":
        "62d59a487d8ba877d0bd1638c53aa06a810bdb104fb776a27ec2204521711006",
    "altunenes/speaker-diarization-community-1-onnx/embedding_model.onnx":
        "b62448ababb2ee9fc1ce51870553507893ea427fb1fd77e199af425ff1ed0677",
    # qwen3 ForcedAligner GGUF（CrispASR -am）
    "cstr/qwen3-forced-aligner-0.6b-GGUF/qwen3-forced-aligner-0.6b-q4_k.gguf":
        "a7bb4cbeacc6414f11a5d23dc7661a51a941a71e6d559dc7b408b52473f2ae84",
    "cstr/qwen3-forced-aligner-0.6b-GGUF/qwen3-forced-aligner-0.6b-q5_0.gguf":
        "d76ce68f71a241356d74f9148ad0dc29a0a92c00647bc27f5d166fbae8f78bf4",
    "cstr/qwen3-forced-aligner-0.6b-GGUF/qwen3-forced-aligner-0.6b-q8_0.gguf":
        "539df5dd0fe1721e378ac13bfac9a26b1260dafb62d892c518c1f21244762636",
    "cstr/qwen3-forced-aligner-0.6b-GGUF/qwen3-forced-aligner-0.6b-f16.gguf":
        "35bd243939212f675652d36de061bedf09daee9a7af2a866f47e57be148a8578",
    # Cohere Transcribe 2 GGUF（--backend cohere_v2，需核心 0.8.57+）
    "cstr/cohere-transcribe-2.0-GGUF/cohere-transcribe-2-q4_k.gguf":
        "1d20179c4e6a1025b88be8b688e0fd3889064d81e78ba035c5dc9d1e1a722960",
    "cstr/cohere-transcribe-2.0-GGUF/cohere-transcribe-2-q8_0.gguf":
        "4f9e7fa9b5af1f4f993d6984f2218ffa38502a8578dc821f99aecefbea561820",
    "cstr/cohere-transcribe-2.0-GGUF/cohere-transcribe-2-f16.gguf":
        "2b15a870c4db0a3777143ecb8679b48d27b3aed22b66b4b49a7371444a8f511a",
    "cstr/cohere-transcribe-2.0-nano-GGUF/cohere-transcribe-2-nano-q4_k.gguf":
        "8371a9b6f043166d2775094de78bf070f949959abb5739be247c5300b8deb3b6",
    "cstr/cohere-transcribe-2.0-nano-GGUF/cohere-transcribe-2-nano-q8_0.gguf":
        "190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037",
    "cstr/cohere-transcribe-2.0-nano-GGUF/cohere-transcribe-2-nano-f16.gguf":
        "c3dca05556a881d37d9af2aeeb0b0fe90b2c11be9fda668369522524887f824c",
    # Qwen3-ASR-1.7B GGUF（通用 / 日语动漫）
    "cstr/qwen3-asr-1.7b-GGUF/qwen3-asr-1.7b-q4_k.gguf":
        "c63ddb13133829495c8317f5135b2b3a81dd5e4c5f9e3691f5e18c1b87ed8626",
    "cstr/qwen3-asr-1.7b-GGUF/qwen3-asr-1.7b-q8_0.gguf":
        "9851ab996591a2d0cb0efb216002764b509c86bd40c95e613d7b65b8e69c8a6e",
    "cstr/qwen3-asr-1.7b-GGUF/qwen3-asr-1.7b-f16.gguf":
        "ac6c58f9cb0f2bb22290319cde01b0e25a2c1f1ee69aa2f1a9265f29a8bfc9d7",
    "cstr/qwen3-asr-1.7b-ja-anime-GGUF/qwen3-asr-1.7b-ja-anime-q4_k.gguf":
        "da00cec556885a60d47234b4def0dbdd08394df4d4df13866d7cd9726c23ccd9",
    "cstr/qwen3-asr-1.7b-ja-anime-GGUF/qwen3-asr-1.7b-ja-anime-q8_0.gguf":
        "f173ceddb15b59177575a101491862bd362cd85f2e7a6bac811fbc53411596a1",
    # FireRedASR2-AED GGUF（--backend firered-asr，需核心 0.8.58+）
    "cstr/firered-asr2-aed-GGUF/firered-asr2-aed-q4_k.gguf":
        "c5f40fe5b467296395027c7397d87043a39e3223fcd049056ed5ba88974e9e0d",
    "cstr/firered-asr2-aed-GGUF/firered-asr2-aed-q8_0.gguf":
        "5359ed16541abbaa2b0379c87f5f91a030ead6047bf47c743074ea9dc66e5ec5",
    "cstr/firered-asr2-aed-GGUF/firered-asr2-aed.gguf":
        "5c4fb6991a76f644adbe18dce5d542237ddcc17102a8f329b3ff38c3404888b7",
    # FireRedPunc GGUF（FireRedASR2 路径的标点恢复）
    "cstr/fireredpunc-GGUF/fireredpunc-q8_0.gguf":
        "0d546cb44cf3692c6b25d3b02cf7a99c507e29176c260f3ea5d79ae7879d25b3",
    "cstr/fireredpunc-GGUF/fireredpunc.gguf":
        "c05c701a567542fb30304c9ca4b17da43222ddcae72dcba8f27188618186888d",
    # dseditor/Collection（FA .bin 与 ffmpeg.zip——ffmpeg.zip 是可执行压缩包）
    "dseditor/Collection/qwen3-focedaligner-0.6b.bin":
        "bfccb1316a7bc890660fc5d1c8bbcc6477b05fb0ca13417aa65a1443f85089d5",
    "dseditor/Collection/ffmpeg.zip":
        "3862d70180185f8c846670d924467fef701eade13c9366b89ae44878a8e24608",
    # VAD ONNX（GitHub raw 固定 tag v4.0；哈希为随包同源文件实测固定）
    "github/snakers4/silero-vad/v4.0/silero_vad.onnx":
        "a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28",
}

# GitHub raw 的 URL 不走 HF 仓库规则 → 显式别名映射到清单键
_SHA256_URL_ALIASES: dict[str, str] = {
    _VAD_URL: "github/snakers4/silero-vad/v4.0/silero_vad.onnx",
}


def _sha_key_for_url(url: str) -> str | None:
    """下载 URL → 清单键（"<owner>/<name>/<fname>"）；无对应键返回 None。

    只识别官方 HF 形态（<owner>/<name>/resolve/<branch>/<fname>，仓库固定
    两段）；镜像改写在 _download_file 里后置，键始终从官方 URL 推导，
    与实际域名无关。
    """
    key = _SHA256_URL_ALIASES.get(url)
    if key:
        return key
    prefix = HF_OFFICIAL + "/"
    if url.startswith(prefix):
        parts = url[len(prefix):].split("/")
        if len(parts) >= 5 and parts[2] == "resolve":
            return "/".join(parts[:2] + parts[4:])
    return None


# ── TLS 降级防线 ────────────────────────────────────────────────────────
# 企业代理重签 TLS 时降级为「不验证」只允许这些固定可信主机。使用者自设
# 的其他镜像站不在名单内 → 保持强制验证，证书失败原样报错，绝不向未知
# 主机静默放行。
_TLS_FALLBACK_HOSTS = frozenset({
    "huggingface.co",
    "hf-mirror.com",
    "github.com",
    "api.github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
})


def _url_host(url: str) -> str:
    import urllib.parse
    try:
        return urllib.parse.urlsplit(url).hostname or ""
    except ValueError:
        return ""


# ── TOFU pin（无官方哈希的 GitHub Release 可执行件）────────────────────
# 首次成功下载把 SHA256 记进 <scope>/download_sha256_pins.json；此后同
# URL 再下载必须吻合，否则视为损坏/被替换，删档报错。pin 按原始 URL 键
# 存（换版本=新 URL=重新 TOFU），随核心目录存放、卸载即随目录消失。

def _pins_path(scope: Path) -> Path:
    return Path(scope) / "download_sha256_pins.json"


def _load_pin(scope: Path, url: str) -> str | None:
    import json as _json
    try:
        d = _json.loads(_pins_path(scope).read_text(encoding="utf-8"))
        v = d.get(url)
        return v if isinstance(v, str) and len(v) == 64 else None
    except Exception:
        return None


def _save_pin(scope: Path, url: str, digest: str) -> None:
    import json as _json
    import os as _os
    try:
        f = _pins_path(scope)
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            d = _json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                d = {}
        except Exception:
            d = {}
        d[url] = digest
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(_json.dumps(d, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        _os.replace(tmp, f)
    except Exception:
        pass   # pin 写不进不影响下载本身（下次重新 TOFU）


def _get_paths(model_dir: Path) -> tuple[Path, Path]:
    """返回 (ov_dir, vad_path)。"""
    return model_dir / "qwen3_asr_int8", model_dir / "silero_vad_v4.onnx"


# ── Git LFS 指针文件检测 ────────────────────────────────────────────────
_LFS_MAGIC = b"version https://git-lfs.github.com/spec/v1"

# GGUF 完整性大小下限：模型主干最小也在 1GB 级，下载中断留下的残档
# 通常远小于此。低于下限视为残缺（存在性检查对中断残档无能为力）。
_GGUF_MIN_BYTES = 100 * 1024 * 1024   # 100 MB


def _file_is_real(path: Path) -> bool:
    """返回 True 表示文件存在且不是 Git LFS pointer。

    当使用者以「git clone」取得 HuggingFace 模型仓库但未安装
    git-lfs 时，所有 LFS 追踪的文件（*.bin、*.onnx、*.npy 等）
    在磁碟上会是约 130 bytes 的 pointer 文本文件：
        version https://git-lfs.github.com/spec/v1
        oid sha256:<hash>
        size <bytes>
    Path.exists() 对 pointer 返回 True，导致下载器误以为
    文件已完整下载而跳过，最终模型无法加载。
    本函数以读取前 43 bytes 来识别并拒绝 LFS pointer。
    """
    if not path.exists():
        return False
    try:
        with open(path, "rb") as f:
            header = f.read(len(_LFS_MAGIC))
        return header != _LFS_MAGIC
    except OSError:
        return False


def _gguf_is_real(path: Path) -> bool:
    """GGUF 模型完整性检查：_file_is_real ＋ 大小下限（拦截下载中断残档）。"""
    if not _file_is_real(path):
        return False
    try:
        return path.stat().st_size >= _GGUF_MIN_BYTES
    except OSError:
        return False


# ── ForcedAligner（chatllm main.exe 用的 .bin，单文件，无需 torch）───────
#   OpenVINO 核心的卡拉OK逐字模式：ChatLLMAligner 调 chatllm main.exe 做字级对齐。
#   文件名 _FA_BIN_NAME 收敛于 engine_types.py（FA_BIN_NAME，沿上游拼字 foced）。
_FA_BIN_URL  = (
    "https://huggingface.co/dseditor/Collection/resolve/main/"
    "qwen3-focedaligner-0.6b.bin"
)


def quick_check_aligner(model_dir: Path) -> bool:
    """快速检查 ForcedAligner .bin 是否存在且非残缺（大小下限同 GGUF）。"""
    return _gguf_is_real(Path(model_dir) / _FA_BIN_NAME)


def download_aligner(model_dir: Path, progress_cb=None):
    """下载 ForcedAligner .bin 至 model_dir（约 939 MB）。

    progress_cb(pct: float, msg: str)   pct ∈ [0, 1]
    下载失败时抛出例外。
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    dest = model_dir / _FA_BIN_NAME
    # 与 quick_check_aligner 同一口径（含 100MB 下限）：此前这里只看「存在」，
    # quick_check 判残缺 → 触发下载 → 下载入口又判「已存在」直接返回，残档
    # 永远补不完。残缺的落到 _download_file 按 .part 续传。
    if _gguf_is_real(dest):
        if progress_cb:
            progress_cb(1.0, "时间轴对齐模型已存在")
        return

    if progress_cb:
        progress_cb(0.0, "下载时间轴对齐模型…")

    def _cb(done: int, total: int):
        if progress_cb and total > 0:
            progress_cb(
                done / total,
                f"下载时间轴对齐模型… {done/1_048_576:.0f} / {total/1_048_576:.0f} MB",
            )

    _download_file(_FA_BIN_URL, dest, progress_cb=_cb)
    if progress_cb:
        progress_cb(1.0, "时间轴对齐模型下载完成！")


def quick_check_diarization(model_dir: Path) -> bool:
    """快速检查说话者分离模型是否存在且非 LFS pointer。"""
    diar_dir = model_dir / "diarization"
    return all(_file_is_real(diar_dir / fname) for fname in DIAR_FILES)


def download_diarization(diar_dir: Path, progress_cb=None):
    """
    下载说话者分离 ONNX 模型至 diar_dir。
    progress_cb(pct: float, msg: str)   pct ∈ [0, 1]
    下载失败时抛出例外。
    """
    diar_dir.mkdir(parents=True, exist_ok=True)
    total_tasks = len(DIAR_FILES)

    for idx, (fname, url) in enumerate(DIAR_FILES.items()):
        dest = diar_dir / fname
        if _file_is_real(dest):
            if progress_cb:
                progress_cb((idx + 1) / total_tasks, f"✅ {fname}（已存在）")
            continue

        base_pct = idx / total_tasks
        span_pct = 1.0 / total_tasks
        if progress_cb:
            progress_cb(base_pct, f"下载 {fname}…")

        def _file_cb(done: int, total: int,
                     _b=base_pct, _s=span_pct, _f=fname):
            if progress_cb and total > 0:
                progress_cb(
                    _b + _s * done / total,
                    f"下载 {_f}…  {done/1_048_576:.1f} / {total/1_048_576:.1f} MB",
                )

        _download_file(url, dest, progress_cb=_file_cb)
        if progress_cb:
            progress_cb(base_pct + span_pct, f"✅ {fname}")

    if progress_cb:
        progress_cb(1.0, "说话者分离模型下载完成！")


def quick_check_1p7b(model_dir: Path) -> bool:
    """快速检查 1.7B KV-cache INT8 模型是否完整（非 LFS pointer）。"""
    kv_dir = model_dir / "qwen3_asr_1p7b_kv_int8"
    for fname in _1P7B_REQUIRED_BIN + _1P7B_REQUIRED_OTHER:
        if not _file_is_real(kv_dir / fname):
            return False
    return True


def download_1p7b(model_dir: Path, progress_cb=None):
    """
    从 HuggingFace 下载 1.7B KV-cache INT8 模型至 model_dir/qwen3_asr_1p7b_kv_int8/。
    progress_cb(pct: float, msg: str)   pct ∈ [0, 1]
    下载失败时抛出例外。
    """
    kv_dir = model_dir / "qwen3_asr_1p7b_kv_int8"
    kv_dir.mkdir(parents=True, exist_ok=True)

    all_files = _1P7B_REQUIRED_BIN + _1P7B_REQUIRED_OTHER
    tasks = [f for f in all_files if not _file_is_real(kv_dir / f)]

    if not tasks:
        if progress_cb:
            progress_cb(1.0, "所有 1.7B 文件已存在")
        return

    total = len(tasks)
    for idx, fname in enumerate(tasks):
        dest     = kv_dir / fname
        base_pct = idx / total
        span_pct = 1.0 / total

        if progress_cb:
            progress_cb(base_pct, f"下载 {fname}…")

        def _file_cb(done: int, total_b: int,
                     _b=base_pct, _s=span_pct, _f=fname):
            if progress_cb and total_b > 0:
                progress_cb(
                    _b + _s * done / total_b,
                    f"下载 {_f}…  {done/1_048_576:.1f} / {total_b/1_048_576:.1f} MB",
                )

        url = f"{_HF_1P7B_BASE}/{fname}"
        _download_file(url, dest, progress_cb=_file_cb)

        if progress_cb:
            progress_cb(base_pct + span_pct, f"✅ {fname}")

    if progress_cb:
        progress_cb(1.0, "1.7B 模型下载完成！")


# ══════════════════════════════════════════════════════════════════════
# CrispASR 核心与各后端模型（按需下载，不进 EXE）
# ══════════════════════════════════════════════════════════════════════

# ── CrispASR 核心：多加速版本（Vulkan / CUDA / CPU）─────────────────────
# 不再固定版本：下载时向 GitHub API 查询最新 release（结果缓存于内存，
# 进程生命周期内只查一次），失败或离线时沿用本机已安装版本，没有安装纪录才
# 回退到 _CRISPASR_FALLBACK_VERSION。
# 资产命名跨版本一致（crispasr-windows-x86_64-<variant>.zip），故只需替换
# tag 段即可。GitHub 来源不套用 HF 镜像。
#
# Windows 官方只出 Vulkan / CUDA / CPU 三条路——**没有** HIP(ROCm) 也没有 SYCL，
# 所以 AMD 与 Intel 显卡的最佳解就是 Vulkan；只有 NVIDIA 才多一条 CUDA 可选。
# CUDA 包含 runtime DLL（cudart/cublas/cublasLt）故体积极大，是否值得换那点速度
# 由使用者自己在「推理加速版本」决定，我们只负责推荐。
# API 不可达（证书失败／限流／断网）且本机没有任何安装纪录时的保底版本。只在
# 查不到最新版本时才会被下载，所以取「对本工具验证得最充分的最新核心」，宁可
# 落后一个小版本也不押没验证过的发布：
#   • 下限 0.8.58：0.8.57+ 才有 Cohere Transcribe 2（--backend cohere_v2），
#     0.8.58+ 才有 FireRedASR2-AED（--backend firered-asr）；低于它，目录里
#     这两个后端必然起不来；
#   • 0.8.59 修了 Qwen3 `-l auto` 解码失控与 Windows 非 ASCII 路径；
#   • 0.8.60 修了 Cohere Transcribe 2 的复读循环——v2.5.2 的真机与冻结包实测
#     用的就是它（见 docs/release-notes-v2.5.2.md）；
#   • 0.8.61（当前最新）对本工具没有功能增量：新模型不在目录里；`--server`
#     的改动只涉及本工具不用的 WebSocket 端点（实测仍只监听 127.0.0.1）。
#   0.8.60 与 0.8.61 均已在 GTX 1660 SUPER / Vulkan 版上经本工具引擎实测通过：
#   Qwen3+对齐器、Cohere Transcribe 2 Nano、FireRed+标点的文件转录（中英文）
#   与常驻 --server 实时分段。取 0.8.60 是因为它另有 v2.5.2 的真机与冻结包
#   实测记录（Cohere 全系量化、FireRed、命令行）；要改成 0.8.61 只是换这一行。
# 换值前先确认五个加速版本的 zip 都在该 release 里（资产名跨版本一致）：
#   https://github.com/CrispStrobe/CrispASR/releases/tag/v<版本>
# 旧值 0.8.33 是「核心固定版本」时代的遗留（见 version.py 2.4.0 条）。
_CRISPASR_FALLBACK_VERSION = "0.8.60"      # API 不可达时的保底版本
_CRISPASR_REPO_API = ("https://api.github.com/repos/CrispStrobe/CrispASR/"
                      "releases/latest")
_crispasr_ver_cache: str | None = None     # 进程级缓存；None＝尚未解析
# 缓存值是否来自一次**失败**的查询（保底版本／已装版本）。为 True 时
# refresh_crispasr_version() 会丢掉缓存让下次重新查询；查询成功的缓存照旧
# 进程内只查一次。
_crispasr_ver_failed = False
_crispasr_ver_failed_at = 0.0              # 那次失败的时刻（monotonic），重试节流用
_CRISPASR_VER_RETRY_SECS = 300             # 查询失败后，显式加载时至少隔这么久才重查
_CRISPASR_API_TIMEOUT = 10                 # 秒；启动页查询不能久等


def crispasr_version() -> str:
    """当前应下载的 CrispASR 版本号（不带 v 前缀）。

    优先取 GitHub 最新 release 的 tag（v0.8.34 → 0.8.34）；网络失败／超时／
    响应异常时回退：① 本机已安装版本（crispasr_build.json 纪录）——版本查询
    失败常是 API 限流（403）或断网，此时假定已装版本即所需版本，避免触发
    quick_check 判「过期」→ 把刚装好的核心重复下载一遍，或离线时把能用的核心
    判成「需要下载」（用户反馈实录：403 → 回退 0.8.33 → 已装的 0.8.38 每次加载
    都重下 35MB zip）；② 没有任何安装纪录时才用 _CRISPASR_FALLBACK_VERSION
    （它只管「什么都没装」的机器，所以已装版本再旧也不拿它去顶）。结果缓存，
    进程内只查一次（GPU 页／自检页／下载会重复调用，不能每次都打 API）。

    回退只记日志、界面上看不出来，所以失败得来的缓存可被显式作废：
    refresh_crispasr_version()（使用者发起加载、打开「允许证书不受信任」时
    调用）。否则启动时失败一次，整个进程都钉在保底版本上——issue #13 的
    日志正是如此：证书失败 → 回退 0.8.33 → 随后下载的就是 0.8.33。
    """
    global _crispasr_ver_cache, _crispasr_ver_failed, _crispasr_ver_failed_at
    if _crispasr_ver_cache is not None:
        return _crispasr_ver_cache
    ver = _CRISPASR_FALLBACK_VERSION
    failed = False
    try:
        import json as _json
        req = urllib.request.Request(
            _CRISPASR_REPO_API, headers={"User-Agent": _UA, "Accept": "application/vnd.github+json"})
        try:
            resp = urllib.request.urlopen(req, timeout=_CRISPASR_API_TIMEOUT,
                                          context=_ssl_ctx())
        except urllib.error.URLError as e:
            # 证书验证失败（企业代理重签 TLS）→ 仅在使用者显式允许时降级重试
            # （版本号没有哈希保护，被篡改即可把人钉在任意旧版本上、反复重下）。
            # 「仅此一次」的同一次加载里也算允许（线程级，见 set_tls_insecure_once）。
            # 其他网络错误原样抛出走 fallback。
            reason = getattr(e, "reason", None)
            is_cert = isinstance(reason, ssl.SSLCertVerificationError) or \
                "CERTIFICATE_VERIFY_FAILED" in str(reason)
            if not is_cert:
                raise
            if not _tls_insecure_ok():
                raise
            from applog import log_warn
            log_warn("GitHub API 证书验证失败，按设置降级为不验证查询版本")
            resp = urllib.request.urlopen(req, timeout=_CRISPASR_API_TIMEOUT,
                                          context=_ssl_ctx_unverified())
        with resp:
            tag = (_json.loads(resp.read().decode("utf-8")).get("tag_name") or "").strip()
        if tag.lower().startswith("v") and tag[1:].replace(".", "").isdigit():
            ver = tag[1:]
        else:
            # 响应里没有可识别的 tag_name（限流页／接口变更）：旧实现不声不响地
            # 用保底版本，这里同样记为「查询失败」并留痕。
            failed = True
            from applog import log_error
            log_error(f"CrispASR 版本查询：响应里没有可识别的 tag_name（{tag!r}），"
                      f"回退保底版本 {ver}", exc=None)
    except Exception as err:
        failed = True
        # 离线／限流 → 先看本机已装版本（与已装核心一致即不必重下），哪怕它低于
        # 保底版本：查询失败多半伴随断网／被墙，这时升级本来就下不动，装好的
        # 核心能用就用（保底版本只管「什么都没装」的机器）。没有任何安装纪录才
        # 退回保底版本。留痕以便诊断。
        from applog import log_error
        installed = installed_crispasr_info(_CRISPASR_DEFAULT_DIR).get("version")
        if installed:
            ver = str(installed)
            log_error(f"CrispASR 版本查询失败，沿用已安装版本 {ver}", exc=err)
        else:
            log_error(f"CrispASR 版本查询失败，回退保底版本 {ver}", exc=err)
    _crispasr_ver_failed = failed
    if failed:
        _crispasr_ver_failed_at = time.monotonic()
    _crispasr_ver_cache = ver
    return ver


def refresh_crispasr_version(force: bool = False) -> None:
    """上次版本查询失败过 → 丢掉缓存，下次 crispasr_version() 重新查询。

    查询成功的缓存不动（进程内只查一次的约定不变）。失败得来的缓存默认
    **节流**：距那次失败不到 _CRISPASR_VER_RETRY_SECS 秒不再重查——GitHub
    不可达时每次重查都要等到超时，不能让每次显式加载都白等这么久。
    force=True（使用者刚改变了网络策略：「仅此一次」／打开开关）立即作废。
    """
    global _crispasr_ver_cache
    if not _crispasr_ver_failed:
        return
    if force or time.monotonic() - _crispasr_ver_failed_at >= _CRISPASR_VER_RETRY_SECS:
        _crispasr_ver_cache = None


def crispasr_version_lookup_failed() -> bool:
    """当前版本号是否来自一次失败的查询（界面据此提示「最新版本」不可靠）。"""
    crispasr_version()                  # 尚未解析过 → 先解析，再看标志
    return bool(_crispasr_ver_failed)


def _crispasr_rel_base() -> str:
    """当前版本的 release 资产基 URL（…/releases/download/vX.Y.Z）。"""
    return ("https://github.com/CrispStrobe/CrispASR/releases/"
            f"download/v{crispasr_version()}")


def __getattr__(name: str):
    """模块级 __getattr__：旧调用端 `from downloader import _CRISPASR_VERSION`
    改走动态版本解析（PEP 562）。保留旧名字以免逐处改动调用端。"""
    if name == "_CRISPASR_VERSION":
        return crispasr_version()
    raise AttributeError(name)

# variant → 中继数据。gpu_backend 直接喂给 crispasr.exe 的 `--gpu-backend`
# （None＝不给 GPU 后端、改挂 `-ng` 纯 CPU 推理）。
_CRISPASR_VARIANTS: dict[str, dict] = {
    "vulkan": {
        "zip":         "crispasr-windows-x86_64-vulkan.zip",
        "label":       "Vulkan（通用 GPU）",
        "short":       "Vulkan",
        "size_mb":     35,
        "gpu_backend": "vulkan",
        "desc":        "NVIDIA / AMD / Intel 通吃，体积最小。已长期实测稳定，"
                       "无独立显卡时亦可走核显。",
    },
    "cuda12": {
        "zip":         "crispasr-windows-x86_64-cuda.zip",
        "label":       "CUDA 12（NVIDIA 专用）",
        "short":       "CUDA 12",
        "size_mb":     750,
        "gpu_backend": "cuda",
        "desc":        "同 CUDA 13 但用较旧的 runtime，给 580 以下驱动的"
                       " NVIDIA 显卡；自带 CUDA 12 runtime。",
    },
    "cuda13": {
        "zip":         "crispasr-windows-x86_64-cuda13.zip",
        "label":       "CUDA 13（NVIDIA 新驱动）",
        "short":       "CUDA 13",
        "size_mb":     543,
        "gpu_backend": "cuda",
        "desc":        "NVIDIA 用户首选：原生 CUDA 加速，自带 CUDA 13 runtime"
                       "（无需另装 Toolkit）；需要 580 以上的 NVIDIA 驱动。",
    },
    "cpu": {
        "zip":         "crispasr-windows-x86_64-cpu.zip",
        "label":       "CPU（纯处理器）",
        "short":       "CPU",
        "size_mb":     9,
        "gpu_backend": None,
        "desc":        "完全不碰显卡。速度最慢，但在显卡驱动有问题时最不会出事。",
    },
    "cpu-legacy": {
        "zip":         "crispasr-windows-x86_64-cpu-legacy.zip",
        "label":       "CPU 兼容版（无 AVX2 的老 CPU）",
        "short":       "CPU 兼容版",
        "size_mb":     8,
        "gpu_backend": None,
        "desc":        "给 2013 年前、不支持 AVX2 的老处理器；一般 CPU 版开不起来"
                       "（闪退／非法指令）时才选这个。",
    },
}
_CRISPASR_DEFAULT_VARIANT = "vulkan"

# 安装纪录：记下这份 crispasr/ 目录「实际装了哪个版本／哪个加速版本」，
# 用来判断是否需要重新下载（升版或使用者换加速版本）。
_CRISPASR_MARKER = "crispasr_build.json"
_CRISPASR_DEFAULT_DIR = BASE_DIR / "crispasr"   # 版本查询失败时找已装版本用


def crispasr_variants() -> dict[str, dict]:
    """返回可选的加速版本表（唯读副本，供 UI 列菜单）。"""
    return {k: dict(v) for k, v in _CRISPASR_VARIANTS.items()}


def crispasr_gpu_backend(variant: str | None) -> str | None:
    """variant → crispasr.exe 的 `--gpu-backend` 值（None＝纯 CPU）。"""
    v = _CRISPASR_VARIANTS.get(variant or _CRISPASR_DEFAULT_VARIANT)
    return (v or _CRISPASR_VARIANTS[_CRISPASR_DEFAULT_VARIANT])["gpu_backend"]


# ── 硬件检测（零依赖，且必须在下载 crispasr 之前就能跑）─────────────────
#   注意：既有的 probe_crispasr_devices() 是跑 `crispasr.exe --diagnostics`
#   得到的，但我们得在「还没下载核心」时就决定要抓哪个 zip → 先有鸡先有蛋。
#   故这里改走 OS 自带的管道：Win32_VideoController(CIM) 认厂商、nvidia-smi
#   认驱动版本。两者都不需要预先安装任何东西。
# _CREATE_NO_WINDOW 收敛于 common.py（import 于文件头部）


def _run_hidden(cmd: list[str], timeout: int = 12) -> str:
    """执行外部指令并取回 stdout（隐藏控制台窗口）；失败回空字符串。"""
    import subprocess
    si = None
    # 用字面 sys.platform：mypy 依此收窄平台分支（_sys 别名不触发收窄，
    # Linux 上分析 win32 专有属性会报 attr-defined——CI 实录）
    if sys.platform == "win32":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    try:
        r = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, creationflags=_CREATE_NO_WINDOW,
                           startupinfo=si)
        return r.stdout or ""
    except Exception:
        return ""


def _vendor_of(name: str, compat: str) -> str:
    """由显卡名称／厂商字符串判断 vendor 代号。"""
    s = f"{compat} {name}".lower()
    if "nvidia" in s:
        return "nvidia"
    if "amd" in s or "advanced micro" in s or "ati " in s or "radeon" in s:
        return "amd"
    if "intel" in s:
        return "intel"
    if "microsoft basic" in s or "remote" in s:
        return "virtual"          # 远程桌面／基本显卡，不算真 GPU
    return "other"


def _hw_finalize(info: dict) -> dict:
    """补全 vendors / has_discrete（Windows 与 Linux 枚举共用）。"""
    info["vendors"] = sorted({g["vendor"] for g in info["gpus"]})
    # Intel/AMD 的核显也会出现在清单里；「有独立显卡」以 NVIDIA 或 AMD 独显字样判断
    info["has_discrete"] = any(
        g["vendor"] == "nvidia" or
        (g["vendor"] == "amd" and "radeon" in g["name"].lower()
         and "graphics" not in g["name"].lower())
        for g in info["gpus"])
    return info


def _parse_nvidia_driver(ver: str) -> float | None:
    """'595.71.05' → 595.71（前两段）；解析失败回 None。"""
    parts = (ver or "").strip().split(".")
    try:
        return float(f"{parts[0]}.{parts[1]}" if len(parts) > 1 else parts[0])
    except Exception:
        return None


def _detect_hardware_linux(info: dict) -> dict:
    """Linux 分支：NVIDIA 走 nvidia-smi（跨平台同款管道），其余厂商走 lspci。"""
    # ① NVIDIA：一次取回名称／驱动／显存
    out = _run_hidden(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                       "--format=csv,noheader,nounits"])
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0]:
            continue
        try:
            vram = int(float(parts[2]))
        except Exception:
            vram = 0
        info["gpus"].append({"vendor": "nvidia", "name": parts[0],
                             "vram_mb": vram, "driver": parts[1]})
        if info["nvidia_driver"] is None:
            info["nvidia_driver"] = _parse_nvidia_driver(parts[1])

    # ② AMD/Intel 核显／独显：lspci 的显示类控制器（VGA / 3D / Display）。
    #    nvidia 行已由 nvidia-smi 报过（信息更全），跳过避免重复。无 lspci 时
    #    只有 NVIDIA。行格式「[域:]总线:槽.功能 类别: 厂商 型号」——地址含冒号但
    #    不含「冒号＋空白」，故以第一个 ": " 切出类别与描述。
    out = _run_hidden(["lspci"])
    for line in out.splitlines():
        head, sep, desc = line.partition(": ")
        if not sep or not any(k in head for k in ("VGA compatible controller",
                                                  "3D controller",
                                                  "Display controller")):
            continue
        desc = desc.strip()
        vendor = _vendor_of(desc, desc)
        if vendor in ("nvidia", "virtual") or not desc:
            continue
        info["gpus"].append({"vendor": vendor, "name": desc,
                             "vram_mb": 0, "driver": ""})
    return _hw_finalize(info)


def detect_hardware() -> dict:
    """检测显卡与 NVIDIA 驱动版本（Windows / Linux）。

    返回：
      {"gpus": [{"vendor","name","vram_mb","driver"}...],   # 已排除虚拟显卡
       "vendors": ["nvidia","intel"],                        # 去重后的厂商清单
       "nvidia_driver": 581.15 | None,                       # 主版号.次版号
       "has_discrete": bool,
       "error": str | None}
    """
    info: dict = {"gpus": [], "vendors": [], "nvidia_driver": None,
                  "has_discrete": False, "error": None}
    if _sys.platform == "linux":
        return _detect_hardware_linux(info)
    if _sys.platform != "win32":
        info["error"] = "目前仅支持 Windows / Linux 的硬件检测"
        return info

    # ① 显卡清单（CIM/WMI）。AdapterRAM 对 4GB 以上的卡会溢位，仅供参考。
    ps = ("Get-CimInstance Win32_VideoController | "
          "Select-Object Name,AdapterCompatibility,DriverVersion,AdapterRAM | "
          "ConvertTo-Json -Compress")
    out = _run_hidden(["powershell", "-NoProfile", "-NonInteractive",
                       "-Command", ps])
    try:
        import json as _json
        data = _json.loads(out) if out.strip() else []
        if isinstance(data, dict):
            data = [data]
        for d in data:
            name   = (d.get("Name") or "").strip()
            compat = (d.get("AdapterCompatibility") or "").strip()
            vendor = _vendor_of(name, compat)
            if vendor == "virtual" or not name:
                continue
            ram = d.get("AdapterRAM") or 0
            info["gpus"].append({
                "vendor": vendor, "name": name,
                "vram_mb": int(ram) // (1024 * 1024) if ram and ram > 0 else 0,
                "driver": (d.get("DriverVersion") or "").strip(),
            })
    except Exception as e:
        info["error"] = f"显卡列举失败：{e}"

    _hw_finalize(info)

    # ② NVIDIA 驱动版本（决定 CUDA 12 还是 13）
    if "nvidia" in info["vendors"]:
        smi = _run_hidden(["nvidia-smi",
                           "--query-gpu=driver_version",
                           "--format=csv,noheader"])
        for line in smi.splitlines():
            line = line.strip()
            if not line:
                continue
            info["nvidia_driver"] = _parse_nvidia_driver(line)
            break
    return info


# CUDA 13 在 Windows 需要 580 以上的 NVIDIA 驱动；再旧就只能走 CUDA 12。
_CUDA13_MIN_DRIVER = 580.0


def recommend_crispasr_variant(hw: dict | None = None) -> dict:
    """依硬件推荐加速版本，并返回整份可选清单（供 UI 直接渲染）。

    返回 {"recommended": "cuda13", "reason": "…", "hardware": {...},
          "options": [{"key","label","size_mb","desc","recommended":bool,
                       "suitable":bool,"note":str}, …]}

    推荐政策：
      • 有 NVIDIA（Windows）→ 默认 CUDA（依驱动版本选 CUDA 13 / CUDA 12）：
                      NVIDIA 用户原生加速路线，Flash Attention／GEMM 走原生核心，
                      大模型（Qwen3-1.7B、Cohere Transcribe 2）推理速度普遍优于
                      Vulkan。
      • 没有 NVIDIA → 一律 Vulkan（Windows 没有 ROCm/SYCL 版，Vulkan 就是最佳解）
      • 非 Windows  → 不推荐 CUDA：安装包（crispasr-windows-*.zip）目前仅出
                      Windows 版，推荐了也下载不到可用核心；硬件检测仍照常回报。
    """
    hw = hw or detect_hardware()
    vendors = hw.get("vendors", [])
    drv     = hw.get("nvidia_driver")
    has_nv  = "nvidia" in vendors
    on_win  = _sys.platform == "win32"

    # NVIDIA 使用者可选的 CUDA 版本：驱动够新才给 13，否则 12（仅 Windows）。
    # 驱动版本查不到（nvidia-smi 不可用等）时无从证明够新 → 按 12 处理：不能
    # 默认把人往 543MB 的 CUDA 13 包上推，驱动不够时那个后端根本起不来。
    cuda_key = None
    if has_nv and on_win:
        cuda_key = "cuda13" if (drv is not None and drv >= _CUDA13_MIN_DRIVER) else "cuda12"

    # 推荐：NVIDIA（Windows）→ CUDA；其余 → Vulkan
    recommended = cuda_key if has_nv and cuda_key else _CRISPASR_DEFAULT_VARIANT
    if not hw.get("gpus"):
        reason = ("未检测到显卡信息，先以 Vulkan 版为默认——它在没有独立显卡时"
                  "会自动退回 CPU 推理，最不会出事。")
    elif has_nv and cuda_key:
        names = "、".join(g["name"] for g in hw["gpus"] if g["vendor"] == "nvidia")
        reason = (f"检测到 NVIDIA 显卡（{names}）。已为你推荐原生 CUDA 加速"
                  f"（{_CRISPASR_VARIANTS[cuda_key]['label']}，自带 CUDA runtime，"
                  f"无需另装 CUDA Toolkit）；若下载量大或驱动兼容有顾虑，可改选 "
                  f"Vulkan（仅 35 MB）。")
    elif has_nv:
        names = "、".join(g["name"] for g in hw["gpus"] if g["vendor"] == "nvidia")
        reason = (f"检测到 NVIDIA 显卡（{names}）。加速版安装包目前仅提供 "
                  f"Windows 版；本平台请自行放置对应的 crispasr 核心"
                  f"（上游 Linux 构建可从 GitHub release 取得）。")
    elif "amd" in vendors or "intel" in vendors:
        names = "、".join(g["name"] for g in hw["gpus"]
                          if g["vendor"] in ("amd", "intel"))
        reason = (f"检测到 {'AMD' if 'amd' in vendors else 'Intel'} 显卡"
                  f"（{names}）。CrispASR 的 Windows 版没有 ROCm／SYCL，"
                  f"Vulkan 就是这张卡的最佳解。")
    else:
        reason = "未检测到可加速的显卡，使用 Vulkan 版（会自动退回 CPU 推理）。"

    options = []
    for key, meta in _CRISPASR_VARIANTS.items():
        suitable, note = True, ""
        if key in ("cuda12", "cuda13"):
            if not has_nv:
                suitable, note = False, "需要 NVIDIA 显卡"
            elif not on_win:
                suitable, note = False, "安装包目前仅提供 Windows 版"
            elif key == "cuda13" and drv is not None and drv < _CUDA13_MIN_DRIVER:
                suitable, note = False, (f"需要 {_CUDA13_MIN_DRIVER:.0f} 以上的驱动"
                                         f"（目前 {drv:.2f}）")
            elif key != cuda_key:
                note = "驱动版本建议改用另一个 CUDA 版本"
        elif key == "cpu-legacy":
            note = "只有在一般 CPU 版闪退时才需要"
        elif key == "vulkan" and has_nv and on_win:
            note = "体积最小的通用备选；NVIDIA 用户建议优先 CUDA"
        options.append({"key": key, "label": meta["label"],
                        "size_mb": meta["size_mb"], "desc": meta["desc"],
                        "recommended": key == recommended,
                        "suitable": suitable, "note": note})

    return {"recommended": recommended, "reason": reason,
            "hardware": hw, "options": options}


def installed_crispasr_info(crispasr_dir: Path) -> dict:
    """读取 crispasr/ 的安装纪录；没有纪录档时返回 version=None。

    0.8.8 以前的旧安装没有纪录档 → 回 {"version": None, "variant": None}，
    调用端据此判定「需要升级」。
    """
    import json as _json
    f = Path(crispasr_dir) / _CRISPASR_MARKER
    try:
        d = _json.loads(f.read_text(encoding="utf-8"))
        return {"version": d.get("version"), "variant": d.get("variant")}
    except Exception:
        return {"version": None, "variant": None}


def _write_crispasr_marker(crispasr_dir: Path, variant: str):
    import json as _json
    try:
        (Path(crispasr_dir) / _CRISPASR_MARKER).write_text(
            _json.dumps({"version": crispasr_version(), "variant": variant},
                        ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def quick_check_crispasr(crispasr_dir: Path, variant: str | None = None) -> bool:
    """CrispASR 核心是否就绪。

    variant 为 None（旧调用端）：只看 crispasr.exe 在不在，维持原行为。
    variant 有值：另外要求安装纪录的版本与加速版本都吻合——版本升级或使用者
    改选加速版本时就会回 False，触发重新下载。
    """
    crispasr_dir = Path(crispasr_dir)
    exists = ((crispasr_dir / "crispasr.exe").exists()
              or any(crispasr_dir.glob("**/crispasr.exe")))
    if not exists or variant is None:
        return exists
    info = installed_crispasr_info(crispasr_dir)
    return info["version"] == crispasr_version() and info["variant"] == variant


# 跨进程锁等待上限（秒）：两个实例同时要同一份下载/解压时，先到的做完，
# 后到的等这么久仍拿不到就回可读错误（反馈 #6：并发解压会删掉对方正在跑的 exe）。
_XPROC_LOCK_WAIT_SECS = 120


def download_crispasr_core(crispasr_dir: Path, progress_cb=None,
                           variant: str | None = None):
    """下载 CrispASR 核心并解压（跨进程串行；实作见 _download_crispasr_core_locked）。

    解压前会清掉旧的 .exe/.dll 再 copy，两个实例同时做会把对方正在运行的
    crispasr.exe 删掉/覆盖（反馈 #6）。故整段持一把跨进程命名锁。
    """
    from instance_lock import FileLock
    lock = FileLock.named("crispasr-core", timeout=_XPROC_LOCK_WAIT_SECS)
    if not lock.acquire():
        raise _lock_refused(lock, "另一个实例正在解压 CrispASR 核心，请等它完成后重试。")
    try:
        return _download_crispasr_core_locked(crispasr_dir, progress_cb, variant)
    finally:
        lock.release()


def _download_crispasr_core_locked(crispasr_dir: Path, progress_cb=None,
                                   variant: str | None = None):
    """下载指定加速版本的 CrispASR zip 并解压（扁平化）至 crispasr_dir。

    progress_cb(pct: float, msg: str)。GitHub 来源不套用 HF 镜像。
    variant 省略时用默认的 Vulkan 版（维持旧调用端行为）。

    换版本／升版时会**先清掉旧的 .exe/.dll**：不同加速版本（例如 Vulkan 版的
    ggml-vulkan.dll）与不同 CrispASR 版本的 DLL 混在同一个文件夹会载到不兼容
    的 ggml，症状是启动即闪退。模型文件（.bin/.gguf）不动，换版本不必重新下载模型。
    """
    import shutil
    import tempfile
    import zipfile

    variant = variant if variant in _CRISPASR_VARIANTS else _CRISPASR_DEFAULT_VARIANT
    meta    = _CRISPASR_VARIANTS[variant]
    version = crispasr_version()           # 下载时才解析最新版本（含缓存）
    url     = f"{_crispasr_rel_base()}/{meta['zip']}"

    crispasr_dir = Path(crispasr_dir)
    crispasr_dir.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(0.0, f"下载 CrispASR 核心（{meta['label']}，"
                         f"约 {meta['size_mb']} MB）…")

    def _cb(done: int, total_b: int):
        if progress_cb and total_b > 0:
            progress_cb(
                0.9 * done / total_b,
                f"下载核心…  {done/1_048_576:.0f} / {total_b/1_048_576:.0f} MB",
            )

    # ignore_cleanup_errors：Windows 杀软常对刚写完的 zip 短暂加锁，退出清理
    # unlink 会偶发 PermissionError——不能因此让已完成的安装整个报错（临时档
    # 留在 %TEMP% 由系统清理，代价远小于安装失败）。
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        zpath = Path(td) / meta["zip"]
        # GitHub Release 无官方哈希 → TOFU pin 存核心目录，同 URL 重下
        # 必须吻合首次记录（防 zip 被静默替换）
        _download_file(url, zpath, progress_cb=_cb, pin_scope=crispasr_dir)
        if progress_cb:
            progress_cb(0.92, "解压 CrispASR 核心…")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(td)

        # 旧的可执行文件／DLL 全清（模型文件保留）
        try:
            (crispasr_dir / _CRISPASR_MARKER).unlink(missing_ok=True)
            for old in crispasr_dir.iterdir():
                if old.is_file() and old.suffix.lower() in (".exe", ".dll"):
                    old.unlink(missing_ok=True)
        except Exception:
            pass                      # 文件被占用时就让 copy 覆盖，不中断流程

        # 扁平化：所有 .exe / .dll 移到 crispasr_dir 根目录
        for f in Path(td).glob("**/*"):
            if f.is_file() and f.suffix.lower() in (".exe", ".dll"):
                shutil.copy(f, crispasr_dir / f.name)

    if not quick_check_crispasr(crispasr_dir):
        raise RuntimeError("CrispASR 核心解压后仍找不到 crispasr.exe")
    _write_crispasr_marker(crispasr_dir, variant)
    if progress_cb:
        progress_cb(1.0, f"CrispASR {version}（{meta['label']}）就绪")


# ── ffmpeg（按需下载，不随安装包附带）──────────────────────────────────
#   桌面 CTk 版走 BtbN essentials（ffmpeg_utils.FFmpegDownloadDialog）；webview /
#   EXE 版改抓我们自备的精简 zip（只含 ffmpeg.exe[/ffprobe.exe]），体积小、来源稳定。
_FFMPEG_ZIP_URL = "https://huggingface.co/dseditor/Collection/resolve/main/ffmpeg.zip"


def quick_check_ffmpeg(dest_dir: Path) -> bool:
    """ffmpeg.exe 是否已就绪（dest_dir 根目录或子文件夹）。"""
    dest_dir = Path(dest_dir)
    if (dest_dir / "ffmpeg.exe").exists():
        return True
    return any(dest_dir.glob("**/ffmpeg.exe"))


def download_ffmpeg(dest_dir: Path, progress_cb=None):
    """下载 ffmpeg 并解压（跨进程串行；实作见 _download_ffmpeg_locked）。

    解压后 copy 覆盖 exe：两个实例同时做会互相占用文件，持命名锁串行。
    """
    from instance_lock import FileLock
    lock = FileLock.named("ffmpeg", timeout=_XPROC_LOCK_WAIT_SECS)
    if not lock.acquire():
        raise _lock_refused(lock, "另一个实例正在准备 ffmpeg，请稍后重试。")
    try:
        return _download_ffmpeg_locked(dest_dir, progress_cb)
    finally:
        lock.release()


def _download_ffmpeg_locked(dest_dir: Path, progress_cb=None):
    """下载 ffmpeg.zip（HF）并解压 ffmpeg.exe/ffprobe.exe 至 dest_dir（扁平化）。

    progress_cb(pct: float, msg: str)。仿 download_crispasr_core 的流程。
    """
    import shutil
    import tempfile
    import zipfile

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(0.0, "下载 ffmpeg（视频音轨提取）…")

    def _cb(done: int, total_b: int):
        if progress_cb and total_b > 0:
            progress_cb(
                0.9 * done / total_b,
                f"下载 ffmpeg…  {done/1_048_576:.0f} / {total_b/1_048_576:.0f} MB",
            )

    # ignore_cleanup_errors：与 CrispASR 核心同一理由——杀软常对刚解压出的
    # ffmpeg.exe 短暂加锁，退出清理抛 PermissionError；此时 exe 其实已装好，
    # 不该把一次成功的安装报成失败。
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        zpath = Path(td) / "ffmpeg.zip"
        _download_file(_FFMPEG_ZIP_URL, zpath, progress_cb=_cb)
        if progress_cb:
            progress_cb(0.92, "解压 ffmpeg…")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(td)
        # 扁平化：把 ffmpeg.exe / ffprobe.exe 移到 dest_dir 根目录（忽略 zip 内层级）
        for f in Path(td).glob("**/*"):
            if f.is_file() and f.name.lower() in ("ffmpeg.exe", "ffprobe.exe"):
                shutil.copy(f, dest_dir / f.name)

    if not quick_check_ffmpeg(dest_dir):
        raise RuntimeError("ffmpeg 解压后仍找不到 ffmpeg.exe")
    if progress_cb:
        progress_cb(1.0, "ffmpeg 就绪")





# ── qwen3 ForcedAligner GGUF（CrispASR -am 对齐器，CrispASR 核心专用 FA）──
# crispasr.exe -am <gguf> -falign：用 CTC 对齐器的字级时间轴覆盖后端自带的
# （较粗）时间戳。同作者(cstr)上传，与 crispasr 的 -am 界面兼容。
#
# 存放位置：**模型目录**（model_dir，默认 ov_models/），与 Qwen／Cohere 等模型
# 同层。旧版放在 crispasr/ 核心目录里——换加速版本／升版时该目录的 exe/dll 会
# 先被清掉（见 _download_crispasr_core_locked），用户「卸载重装保留配置」时也
# 容易把这个 643 MB 的档一起删掉（issue #7）。迁移后：核心目录只放核心，
# 用户模型一律在模型目录。旧位置既有的档仍照用（find_aligner_gguf 兼容）。
_ALIGNER_GGUF_REPO  = "cstr/qwen3-forced-aligner-0.6b-GGUF"
_ALIGNER_GGUF_BASE  = f"https://huggingface.co/{_ALIGNER_GGUF_REPO}/resolve/main"
_ALIGNER_GGUF_FILES = {
    "q4": "qwen3-forced-aligner-0.6b-q4_k.gguf",   # 轻量 ~529 MB
    "q5": "qwen3-forced-aligner-0.6b-q5_0.gguf",   # 标准 ~643 MB
    "q8": "qwen3-forced-aligner-0.6b-q8_0.gguf",   # 精确 ~986 MB
    "f16": "qwen3-forced-aligner-0.6b-f16.gguf",   # 全精度（参考档）~1.84 GB
}
# 上游权重的全精度档只有 F16、无 BF16 GGUF（上游 BF16 checkpoint 转 GGUF 后
# 即以 F16 存储与加载，数值等效）——设置里选 bf16 时落到同一份 f16 档。
_ALIGNER_GGUF_ALIASES = {"bf16": "f16"}
# 对齐（CTC）对量化不敏感，标准 q5 即足够精确，默认用之。
_ALIGNER_GGUF_DEFAULT = "q5"


def aligner_gguf_filename(quant: str = _ALIGNER_GGUF_DEFAULT) -> str:
    """量化代码（q4/q5/q8/f16，bf16 视同 f16）→ ForcedAligner GGUF 文件名
    （未知时返回 q5）。"""
    key = _ALIGNER_GGUF_ALIASES.get(quant, quant)
    return _ALIGNER_GGUF_FILES.get(key, _ALIGNER_GGUF_FILES[_ALIGNER_GGUF_DEFAULT])


def quick_check_aligner_gguf(model_dir: Path,
                             quant: str = _ALIGNER_GGUF_DEFAULT) -> bool:
    """指定量化的 ForcedAligner GGUF 是否存在于模型目录（排除 LFS pointer）。"""
    return _file_is_real(Path(model_dir) / aligner_gguf_filename(quant))


def find_aligner_gguf(model_dir: Path, quant: str = _ALIGNER_GGUF_DEFAULT,
                      *legacy_dirs: Path) -> Path | None:
    """定位 ForcedAligner GGUF：模型目录优先，其后依次查旧位置。

    返回实际路径（找不到回 None）。旧版把 gguf 下载到 crispasr/ 核心目录内，
    已在旧位置的档照样沿用，避免升级后重下 643 MB。
    """
    fname = aligner_gguf_filename(quant)
    for d in (model_dir, *legacy_dirs):
        if not d:
            continue
        p = Path(d) / fname
        if _file_is_real(p):
            return p
    return None


def missing_files_aligner_gguf(model_dir: Path,
                               quant: str = _ALIGNER_GGUF_DEFAULT) -> list[str]:
    """指定量化的 ForcedAligner GGUF 缺了哪些（相对 model_dir）。"""
    fname = aligner_gguf_filename(quant)
    return [] if _file_is_real(Path(model_dir) / fname) else [fname]


def download_aligner_gguf(model_dir: Path,
                          quant: str = _ALIGNER_GGUF_DEFAULT, progress_cb=None):
    """下载 qwen3 ForcedAligner GGUF 至模型目录（与其它模型同层）。

    progress_cb(pct: float, msg: str)。支持断点续传与 HF 镜像。
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    fname = aligner_gguf_filename(quant)
    dest  = model_dir / fname
    if _file_is_real(dest):
        if progress_cb:
            progress_cb(1.0, f"{fname} 已存在")
        return

    def _cb(done: int, total_b: int):
        if progress_cb and total_b > 0:
            progress_cb(
                done / total_b,
                f"下载 {fname}…  {done/1_048_576:.0f} / {total_b/1_048_576:.0f} MB",
            )

    _download_file(f"{_ALIGNER_GGUF_BASE}/{fname}", dest, progress_cb=_cb)
    if progress_cb:
        progress_cb(1.0, f"✅ {fname}")


# ── Qwen3-ASR-1.7B GGUF（CrispASR -casr 后端，Qwen 核心跑在 crispasr.exe）──
# crispasr.exe --backend qwen3-1.7b：把 Qwen3-ASR 1.7B 当作 CrispASR 的后端，
# 走 Vulkan（Intel/AMD/NVIDIA 通吃），繁体断句质量佳（见 crispasr-nemotron-eval）。
# 同作者(cstr)上传的 GGUF；crisp_engine._infer_backend 依文件名含 "1.7b" 自动推断。
_QWEN3_ASR_GGUF_REPO = "cstr/qwen3-asr-1.7b-GGUF"
_QWEN3_ASR_GGUF_BASE = f"https://huggingface.co/{_QWEN3_ASR_GGUF_REPO}/resolve/main"
_QWEN3_ASR_GGUF_FILES = {
    "q4": "qwen3-asr-1.7b-q4_k.gguf",   # 轻量
    "q8": "qwen3-asr-1.7b-q8_0.gguf",   # 精确
    "f16": "qwen3-asr-1.7b-f16.gguf",   # 全精度（参考档）~4.38 GB
}
_QWEN3_ASR_GGUF_DEFAULT = "q8"


def qwen3_asr_gguf_filename(quant: str = _QWEN3_ASR_GGUF_DEFAULT) -> str:
    """量化代码（q4/q8）→ Qwen3-ASR-1.7B GGUF 文件名（未知时返回 q8 精确）。"""
    return _QWEN3_ASR_GGUF_FILES.get(quant, _QWEN3_ASR_GGUF_FILES[_QWEN3_ASR_GGUF_DEFAULT])


def quick_check_qwen3_asr_gguf(model_dir: Path,
                               quant: str = _QWEN3_ASR_GGUF_DEFAULT) -> bool:
    """指定量化的 Qwen3-ASR-1.7B GGUF 是否存在且非残缺。

    除 LFS pointer 外再设大小下限（100MB）：下载中断会留下同名残档，
    存在性检查会误判「已下载」→ 加载时 crispasr 报 failed to initialise
    backend（无任何提示是文件残缺）。
    """
    return _gguf_is_real(Path(model_dir) / qwen3_asr_gguf_filename(quant))


def download_qwen3_asr_gguf(model_dir: Path,
                            quant: str = _QWEN3_ASR_GGUF_DEFAULT, progress_cb=None):
    """下载指定量化的 Qwen3-ASR-1.7B GGUF 至 model_dir（通常为 ov_models/）。

    progress_cb(pct: float, msg: str)。支持断点续传与 HF 镜像。
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    fname = qwen3_asr_gguf_filename(quant)
    dest  = model_dir / fname
    if _gguf_is_real(dest):      # 大小下限：残档不放行，落到 _download_file 断点续传补全
        if progress_cb:
            progress_cb(1.0, f"{fname} 已存在")
        return

    def _cb(done: int, total_b: int):
        if progress_cb and total_b > 0:
            progress_cb(
                done / total_b,
                f"下载 {fname}…  {done/1_048_576:.0f} / {total_b/1_048_576:.0f} MB",
            )

    _download_file(f"{_QWEN3_ASR_GGUF_BASE}/{fname}", dest, progress_cb=_cb)
    if progress_cb:
        progress_cb(1.0, f"✅ {fname}")


# ── Qwen3-ASR-1.7B 日本动漫特化 GGUF（cstr，日语识别增强）──────────────────
# 与标准 qwen3-asr-1.7b 同架构（crisp_engine._infer_backend 依文件名含 "1.7b" 一样
# 推断 --backend qwen3-1.7b），差别只在权重针对日语／动漫语音微调 → 日文歌词、
# 台词识别明显较佳。同置 ov_models/；缺文件按需下载。只有 q4/q8 两量化。
_QWEN3_ASR_JA_GGUF_REPO = "cstr/qwen3-asr-1.7b-ja-anime-GGUF"
_QWEN3_ASR_JA_GGUF_BASE = f"https://huggingface.co/{_QWEN3_ASR_JA_GGUF_REPO}/resolve/main"
_QWEN3_ASR_JA_GGUF_FILES = {
    "q4": "qwen3-asr-1.7b-ja-anime-q4_k.gguf",   # 轻量 ~1.33 GB
    "q8": "qwen3-asr-1.7b-ja-anime-q8_0.gguf",   # 精确 ~2.51 GB
}
_QWEN3_ASR_JA_GGUF_DEFAULT = "q8"


def qwen3_asr_ja_gguf_filename(quant: str = _QWEN3_ASR_JA_GGUF_DEFAULT) -> str:
    """量化代码（q4/q8）→ Qwen3-ASR-1.7B ja-anime GGUF 文件名（未知时返回 q8）。"""
    return _QWEN3_ASR_JA_GGUF_FILES.get(quant, _QWEN3_ASR_JA_GGUF_FILES[_QWEN3_ASR_JA_GGUF_DEFAULT])


def quick_check_qwen3_asr_ja_gguf(model_dir: Path,
                                  quant: str = _QWEN3_ASR_JA_GGUF_DEFAULT) -> bool:
    """指定量化的 ja-anime GGUF 是否存在且非残缺（同 q4_k 的大小下限防线）。"""
    return _gguf_is_real(Path(model_dir) / qwen3_asr_ja_gguf_filename(quant))


def download_qwen3_asr_ja_gguf(model_dir: Path,
                               quant: str = _QWEN3_ASR_JA_GGUF_DEFAULT, progress_cb=None):
    """下载指定量化的 Qwen3-ASR-1.7B ja-anime GGUF 至 model_dir（通常为 ov_models/）。

    progress_cb(pct: float, msg: str)。支持断点续传与 HF 镜像。
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    fname = qwen3_asr_ja_gguf_filename(quant)
    dest  = model_dir / fname
    if _gguf_is_real(dest):      # 同上：残档不放行
        if progress_cb:
            progress_cb(1.0, f"{fname} 已存在")
        return

    def _cb(done: int, total_b: int):
        if progress_cb and total_b > 0:
            progress_cb(
                done / total_b,
                f"下载 {fname}…  {done/1_048_576:.0f} / {total_b/1_048_576:.0f} MB",
            )

    _download_file(f"{_QWEN3_ASR_JA_GGUF_BASE}/{fname}", dest, progress_cb=_cb)
    if progress_cb:
        progress_cb(1.0, f"✅ {fname}")


# ── Cohere Transcribe 2 GGUF（crispasr --backend cohere_v2，需核心 0.8.57+）──
# CohereLabs/cohere-transcribe-2.0（2.15B）与 -2.0-nano（0.45B）的 GGUF 转换，
# 同作者(cstr)上传。conformer 编码器 + LLM 解码器，14 语（含中文）＋原生
# word timestamps（10ms，模型自带 timestamp heads，各量化档中保持全精度）。
# ⚠ 不支持流式：录音实时模式走常驻 server 的逐段 HTTP POST，仍可用。
# 存放位置：模型目录（ov_models/），与 Qwen GGUF 同层。crisp_engine 依文件名
# 含 "cohere" 推断 --backend cohere_v2。
_COHERE_V2_GGUF_REPOS = {
    "cohere2":      "cstr/cohere-transcribe-2.0-GGUF",
    "cohere2-nano": "cstr/cohere-transcribe-2.0-nano-GGUF",
}
_COHERE_V2_GGUF_FILES = {
    "cohere2": {
        "q4":  "cohere-transcribe-2-q4_k.gguf",    # 轻量 ~1.25 GB
        "q8":  "cohere-transcribe-2-q8_0.gguf",    # 推荐 ~2.3 GB
        "f16": "cohere-transcribe-2-f16.gguf",     # 全精度 ~4.3 GB
    },
    "cohere2-nano": {
        "q4":  "cohere-transcribe-2-nano-q4_k.gguf",   # 轻量 ~284 MB
        "q8":  "cohere-transcribe-2-nano-q8_0.gguf",   # 推荐 ~504 MB
        "f16": "cohere-transcribe-2-nano-f16.gguf",    # 全精度 ~919 MB
    },
}
# 上游 README 推荐档：Q8_0 基本无损（对标 5010 段基准 WER 与 fp32 持平）。
_COHERE_V2_GGUF_DEFAULT = "q8"


def cohere2_gguf_filename(model: str = "cohere2",
                          quant: str = _COHERE_V2_GGUF_DEFAULT) -> str:
    """(模型代码 cohere2/cohere2-nano, 量化 q4/q8/f16) → GGUF 文件名（未知回 q8）。"""
    files = _COHERE_V2_GGUF_FILES.get(model) or _COHERE_V2_GGUF_FILES["cohere2"]
    return files.get(quant, files[_COHERE_V2_GGUF_DEFAULT])


def _cohere2_repo(model: str) -> str:
    return _COHERE_V2_GGUF_REPOS.get(model, _COHERE_V2_GGUF_REPOS["cohere2"])


def quick_check_cohere2_gguf(model_dir: Path, model: str = "cohere2",
                             quant: str = _COHERE_V2_GGUF_DEFAULT) -> bool:
    """指定模型的 Cohere GGUF 是否存在且非残缺（大小下限同 qwen3 系）。"""
    return _gguf_is_real(Path(model_dir) / cohere2_gguf_filename(model, quant))


def missing_files_cohere2_gguf(model_dir: Path, model: str = "cohere2",
                               quant: str = _COHERE_V2_GGUF_DEFAULT) -> list[str]:
    """指定模型的 Cohere GGUF 缺了哪些（相对 model_dir）。"""
    fname = cohere2_gguf_filename(model, quant)
    return [] if _gguf_is_real(Path(model_dir) / fname) else [fname]


def download_cohere2_gguf(model_dir: Path, model: str = "cohere2",
                          quant: str = _COHERE_V2_GGUF_DEFAULT, progress_cb=None):
    """下载指定模型／量化的 Cohere Transcribe 2 GGUF 至 model_dir。

    progress_cb(pct: float, msg: str)。支持断点续传与 HF 镜像。
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    fname = cohere2_gguf_filename(model, quant)
    dest  = model_dir / fname
    if _gguf_is_real(dest):      # 残档不放行，落到 _download_file 断点续传补全
        if progress_cb:
            progress_cb(1.0, f"{fname} 已存在")
        return

    def _cb(done: int, total_b: int):
        if progress_cb and total_b > 0:
            progress_cb(
                done / total_b,
                f"下载 {fname}…  {done/1_048_576:.0f} / {total_b/1_048_576:.0f} MB",
            )

    _download_file(f"https://huggingface.co/{_cohere2_repo(model)}/resolve/main/{fname}",
                   dest, progress_cb=_cb)
    if progress_cb:
        progress_cb(1.0, f"✅ {fname}")


# ── FireRedASR2-AED GGUF（crispasr --backend firered-asr，需核心 0.8.58+）──
# FireRedTeam/FireRedASR2-AED（1.1B，Apache-2.0）：Conformer 编码器 + 自回归
# 解码器（核心 0.8.58 运行日志 beam=3）。普通话／英语／20+ 中文方言与中英混说，
# Mandarin 平均 CER 3.05%（官方评测优于 Qwen3-ASR-1.7B 的 3.76%）。
#   • 英文输出全大写（上游以大写英文语料训练）→ crisp_engine 还原常规大小写；
#   • 原生不出标点 → FireRedPunc 后处理恢复（见下方 _FIRERED_PUNC_*）；
#   • 原生不输出 token 时间戳 → 强制挂 qwen3 ForcedAligner 才有字级时间轴；
#   • 输入上限 60 秒（上游说明：更长会幻觉、>200 秒位置编码报错）→ 显式切片。
# 存放位置：模型目录（ov_models/），与 Qwen／Cohere GGUF 同层；crisp_engine 依
# 文件名含 "firered" 推断后端。
_FIRERED_ASR2_GGUF_REPO = "cstr/firered-asr2-aed-GGUF"
_FIRERED_ASR2_GGUF_BASE = f"https://huggingface.co/{_FIRERED_ASR2_GGUF_REPO}/resolve/main"
_FIRERED_ASR2_GGUF_FILES = {
    "q4": "firered-asr2-aed-q4_k.gguf",   # 轻量 ~919 MB（上游推荐档）
    "q8": "firered-asr2-aed-q8_0.gguf",   # 精确 ~1.4 GB
    "f16": "firered-asr2-aed.gguf",       # 全精度（参考档）~2.3 GB
}
_FIRERED_ASR2_GGUF_DEFAULT = "q4"


def firered_asr2_gguf_filename(quant: str = _FIRERED_ASR2_GGUF_DEFAULT) -> str:
    """量化代码（q4/q8/f16）→ FireRedASR2-AED GGUF 文件名（未知时返回 q4）。"""
    return _FIRERED_ASR2_GGUF_FILES.get(quant, _FIRERED_ASR2_GGUF_FILES[_FIRERED_ASR2_GGUF_DEFAULT])


def quick_check_firered_asr2_gguf(model_dir: Path,
                                  quant: str = _FIRERED_ASR2_GGUF_DEFAULT) -> bool:
    """指定量化的 FireRedASR2-AED GGUF 是否存在且非残缺（大小下限同 qwen3 系）。"""
    return _gguf_is_real(Path(model_dir) / firered_asr2_gguf_filename(quant))


def missing_files_firered_asr2_gguf(model_dir: Path,
                                    quant: str = _FIRERED_ASR2_GGUF_DEFAULT) -> list[str]:
    """指定量化的 FireRedASR2-AED GGUF 缺了哪些（相对 model_dir）。"""
    fname = firered_asr2_gguf_filename(quant)
    return [] if _gguf_is_real(Path(model_dir) / fname) else [fname]


def download_firered_asr2_gguf(model_dir: Path,
                               quant: str = _FIRERED_ASR2_GGUF_DEFAULT, progress_cb=None):
    """下载指定量化的 FireRedASR2-AED GGUF 至 model_dir（通常为 ov_models/）。

    progress_cb(pct: float, msg: str)。支持断点续传与 HF 镜像。
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    fname = firered_asr2_gguf_filename(quant)
    dest  = model_dir / fname
    if _gguf_is_real(dest):      # 残档不放行，落到 _download_file 断点续传补全
        if progress_cb:
            progress_cb(1.0, f"{fname} 已存在")
        return

    def _cb(done: int, total_b: int):
        if progress_cb and total_b > 0:
            progress_cb(
                done / total_b,
                f"下载 {fname}…  {done/1_048_576:.0f} / {total_b/1_048_576:.0f} MB",
            )

    _download_file(f"{_FIRERED_ASR2_GGUF_BASE}/{fname}", dest, progress_cb=_cb)
    if progress_cb:
        progress_cb(1.0, f"✅ {fname}")


# ── FireRedPunc GGUF（FireRedASR2 路径的标点恢复，crispasr --punc-model）──
# FireRedASR2-AED 原生不出标点；FireRedPunc（FireRedTeam，BERT-base 12 层、
# 21128 词表、5 类标点分类器，Apache-2.0）负责补回「，。？！」。
# 不显式指定时 crispasr 会自行联网拉档到 ~/.cache/crispasr，失败要等三路
# 超时；故由本工具下载到模型目录并显式传路径。上游推荐 Q8_0（Q4_K 偶尔漏逗号）。
_FIRERED_PUNC_REPO   = "cstr/fireredpunc-GGUF"
_FIRERED_PUNC_BASE   = f"https://huggingface.co/{_FIRERED_PUNC_REPO}/resolve/main"
_FIRERED_PUNC_FILES  = {
    "q8": "fireredpunc-q8_0.gguf",   # 推荐 108,664,800 B（标点分类对量化敏感）
    "f16": "fireredpunc.gguf",       # 全精度 203,873,216 B
}
_FIRERED_PUNC_DEFAULT = "q8"
# 完整性大小下限（略低于上游字节数）。不用 _gguf_is_real 的 100 MB 通用下限：
# Q8 档只有 108 MB，下到 101 MB 的残档也会被通用下限当成完整文件。
_FIRERED_PUNC_MIN_BYTES = {"q8": 108_000_000, "f16": 200_000_000}


def firered_punc_filename(quant: str = _FIRERED_PUNC_DEFAULT) -> str:
    return _FIRERED_PUNC_FILES.get(quant, _FIRERED_PUNC_FILES[_FIRERED_PUNC_DEFAULT])


def _firered_punc_is_real(path: Path, quant: str) -> bool:
    key = quant if quant in _FIRERED_PUNC_MIN_BYTES else _FIRERED_PUNC_DEFAULT
    return _file_is_real(path) and path.stat().st_size >= _FIRERED_PUNC_MIN_BYTES[key]


def quick_check_firered_punc(model_dir: Path,
                             quant: str = _FIRERED_PUNC_DEFAULT) -> bool:
    """FireRedPunc GGUF 是否存在且非残缺（非 LFS 指针 ＋ 大小不低于该档下限）。"""
    return _firered_punc_is_real(Path(model_dir) / firered_punc_filename(quant), quant)


def download_firered_punc(model_dir: Path,
                          quant: str = _FIRERED_PUNC_DEFAULT, progress_cb=None):
    """下载 FireRedPunc GGUF 至 model_dir（通常为 ov_models/）。支持断点续传与 HF 镜像。"""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    fname = firered_punc_filename(quant)
    dest  = model_dir / fname
    if _firered_punc_is_real(dest, quant):
        if progress_cb:
            progress_cb(1.0, f"{fname} 已存在")
        return

    def _cb(done: int, total_b: int):
        if progress_cb and total_b > 0:
            progress_cb(
                done / total_b,
                f"下载 {fname}…  {done/1_048_576:.0f} / {total_b/1_048_576:.0f} MB",
            )

    _download_file(f"{_FIRERED_PUNC_BASE}/{fname}", dest, progress_cb=_cb)
    if progress_cb:
        progress_cb(1.0, f"✅ {fname}")


# ══════════════════════════════════════════════════════════════════════
# 完整性检查
# ══════════════════════════════════════════════════════════════════════

def _sha256(path: Path, progress_cb=None) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done  = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            h.update(buf)
            done += len(buf)
            if progress_cb:
                progress_cb(done, total)
    return h.hexdigest()


def quick_check(model_dir: Path) -> bool:
    """快速存在性检查（排除 Git LFS pointer，不计算哈希）。"""
    ov_dir, vad_path = _get_paths(model_dir)
    if not _file_is_real(vad_path):
        return False
    for fname in list(REQUIRED_BIN) + REQUIRED_OTHER:
        if not _file_is_real(ov_dir / fname):
            return False
    return True


def full_verify(model_dir: Path, progress_cb=None,
                purge_bad: bool = False) -> tuple[bool, str]:
    """存在 + SHA256 完整验证。

    purge_bad=True：把哈希不符的文件（连同 .part）删掉再返回失败——随后的
    download_all 只下「不存在」的文件，不删就等于「正在重新下载」是句空话。
    """
    ov_dir, vad_path = _get_paths(model_dir)
    if not _file_is_real(vad_path):
        return False, f"遗失：{vad_path.name}"
    for fname in list(REQUIRED_BIN) + REQUIRED_OTHER:
        if not _file_is_real(ov_dir / fname):
            return False, f"遗失：{fname}"

    total_files = len(REQUIRED_BIN)
    for i, (fname, expected) in enumerate(REQUIRED_BIN.items()):
        fpath = ov_dir / fname
        if progress_cb:
            progress_cb(i / total_files * 0.9, f"验证 {fname}…")

        def _inner(done, total, _i=i, _f=fname):
            if progress_cb:
                progress_cb((_i + done / total) / total_files * 0.9, f"验证 {_f}…")

        actual = _sha256(fpath, _inner)
        if actual != expected:
            if purge_bad:
                _discard(fpath, fpath.with_name(fpath.name + ".part"))
            return False, (f"{fname} 哈希不符（文件可能损坏"
                           f"{'，已删除、将重新下载' if purge_bad else ''}）")

    if progress_cb:
        progress_cb(1.0, "✅ 所有模型完整")
    return True, "OK"


# ══════════════════════════════════════════════════════════════════════
# 缺失文件清单（诊断用）
#   quick_check 只回真假；「明明有模型却说未下载」这类反馈需要看得见
#   判定依据：程序查的是哪个目录、具体缺了哪些文件（用户反馈实录：
#   ov_models 有模型仍提示重新下载）。清单与各 quick_check 完全同一套
#   必要文件口径，路径相对各自根目录，空清单 = 对应 quick_check 通过。
# ══════════════════════════════════════════════════════════════════════

def missing_files(model_dir: Path) -> list[str]:
    """0.6B 必要文件缺了哪些（相对 model_dir；VAD onnx 在根层）。"""
    ov_dir, vad_path = _get_paths(model_dir)
    reqs = [(vad_path.name, vad_path)]
    reqs += [(f"{ov_dir.name}/{n}", ov_dir / n) for n in REQUIRED_BIN]
    reqs += [(f"{ov_dir.name}/{n}", ov_dir / n) for n in REQUIRED_OTHER]
    return [rel for rel, p in reqs if not _file_is_real(p)]


def missing_files_1p7b(model_dir: Path) -> list[str]:
    """1.7B KV-cache 必要文件缺了哪些（相对 model_dir）。"""
    kv_dir = model_dir / "qwen3_asr_1p7b_kv_int8"
    names = _1P7B_REQUIRED_BIN + _1P7B_REQUIRED_OTHER
    return [f"{kv_dir.name}/{n}" for n in names if not _file_is_real(kv_dir / n)]


def missing_files_qwen3_asr_gguf(model_dir: Path,
                                 quant: str = _QWEN3_ASR_GGUF_DEFAULT) -> list[str]:
    """指定量化的 Qwen3-ASR-1.7B GGUF 缺了哪些（相对 model_dir）。"""
    fname = qwen3_asr_gguf_filename(quant)
    return [] if _gguf_is_real(Path(model_dir) / fname) else [fname]


def missing_files_qwen3_asr_ja_gguf(model_dir: Path,
                                    quant: str = _QWEN3_ASR_JA_GGUF_DEFAULT) -> list[str]:
    """指定量化的 ja-anime GGUF 缺了哪些（相对 model_dir）。"""
    fname = qwen3_asr_ja_gguf_filename(quant)
    return [] if _gguf_is_real(Path(model_dir) / fname) else [fname]


def crispasr_core_issue(crispasr_dir: Path, variant: str | None = None) -> str:
    """CrispASR 核心不就绪的原因（就绪回空串）。

    quick_check_crispasr 只回真假；诊断展示要区分「缺 exe」与「版本／
    加速版本不符」——后者正是「重启后提示重新下载」的常见来源（上游发了
    新 release）。判定口径与 quick_check_crispasr 一致。
    """
    crispasr_dir = Path(crispasr_dir)
    if not ((crispasr_dir / "crispasr.exe").exists()
            or any(crispasr_dir.glob("**/crispasr.exe"))):
        return "缺 crispasr.exe"
    if variant is None:
        return ""
    info = installed_crispasr_info(crispasr_dir)
    if info["version"] != crispasr_version():
        return (f"版本不符：已装 {info['version'] or '未知'}，"
                f"需 {crispasr_version()}")
    if info["variant"] != variant:
        return f"加速版本不符：已装 {info['variant'] or '未知'}，当前选 {variant}"
    return ""


# ══════════════════════════════════════════════════════════════════════
# 直接 HTTP 下载（断点续传）
# ══════════════════════════════════════════════════════════════════════

def _lock_refused(lock, busy_msg: str) -> RuntimeError:
    """acquire 失败时的报错。

    锁文件本身打不开（state 目录不可写）≠ 已被别的实例占用：FileLock 会把
    前者标在 unavailable 上，这里据此给出对的提示，别让人对着空气排查并发。
    """
    if getattr(lock, "unavailable", False):
        return RuntimeError(
            "下载锁目录不可写（state 目录下的 locks/），无法做跨进程互斥。"
            "请检查该目录权限，或用环境变量 STTMINITOOL_STATE_DIR 指到可写位置。")
    return RuntimeError(busy_msg)


def _discard(dest: Path, part: Path) -> None:
    """删掉下载产物与残档（截断／校验失败时调用；删不掉也不挡住报错）。"""
    for p in (part, dest):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _promote(part: Path, dest: Path) -> None:
    """校验通过的 .part 原子替换成正式文件（没有 .part 时无事可做）。

    用 instance_lock.atomic_replace：Windows 上杀软可能正扫着刚写完的文件，
    瞬时 EACCES/EPERM/EBUSY 重试掉即可，不该让一次已完整的下载报失败。
    """
    if not part.exists():
        return
    try:
        from instance_lock import atomic_replace
        atomic_replace(str(part), str(dest))
    except ImportError:
        import os
        os.replace(part, dest)


def _download_file(url: str, dest: Path, progress_cb=None,
                   pin_scope: Path | None = None):
    """下载单一文件（跨进程互斥；实作见 _download_file_impl）。

    两个实例同时下同一目标文件会互相截断、把对方的残档当续传起点
    （反馈 #6）。按目标路径取锁；同一文件被别的实例占用则最多等
    _XPROC_LOCK_WAIT_SECS 秒，仍在下载就给可读错误。
    """
    try:
        from instance_lock import FileLock
    except Exception:                     # 锁模块不可用 → 维持旧行为
        return _download_file_impl(url, dest, progress_cb, pin_scope)
    lock = FileLock.for_artifact(dest, timeout=_XPROC_LOCK_WAIT_SECS)
    if not lock.acquire():
        raise _lock_refused(lock, f"另一个实例正在下载 {Path(dest).name}，请等它完成后重试。")
    try:
        return _download_file_impl(url, dest, progress_cb, pin_scope)
    finally:
        lock.release()


def _download_file_impl(url: str, dest: Path, progress_cb=None,
                        pin_scope: Path | None = None):
    """
    下载单一文件至 dest，支持断点续传（Resume）。
    progress_cb(done_bytes: int, total_bytes: int)

    完整性校验（依序）：
      0. 未下完的内容只落 <dest>.part，长度与哈希都通过才原子替换成 dest——
         正式路径上出现的文件一定是校验过的；
      1. Content-Length 对账——连接中断的静默截断 → 删残档抛错；
      2. SHA256 对账——有清单哈希（HF 模型/可执行档）或 TOFU pin
         （CrispASR 核心 zip，经 pin_scope 传入）时，下载后整档算哈希，
         不符即删残档抛错；
      3. TLS 降级为不验证只允许固定可信主机，且默认只对「有哈希保护」的
         下载开放；无哈希保护的须使用者显式开启（set_tls_insecure）。

    pin_scope: TOFU pin 存放目录（无清单哈希的可执行件用）；None 不启用。
    """
    import os
    from applog import log_download, log_error, log_warn

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest = Path(dest)
    # 旧实现直接往 dest 写：连接被重置／进程被杀（关窗即 os._exit）时残档留在
    # 最终路径，而各 download_* 入口与 quick_check_* 只看存在性 → 残档被永久
    # 当成「已下载」，既不再续传也不再校验（实测 0 字节残留也通过）。
    part = dest.with_name(dest.name + ".part")

    # 哈希键 / pin 键从原始 URL 推导（逻辑身份）；镜像改写只换域名不影响键
    sha_key = _sha_key_for_url(url)
    expected = _SHA256_MANIFEST.get(sha_key) if sha_key else None
    if expected is None and pin_scope is not None:
        expected = _load_pin(pin_scope, url)
    pin_url = url   # pin 按原始 URL 键存（镜像改写后域名会变）

    # 续传起点只认 .part。正式路径上已有文件只可能是旧版留下的残档（或
    # git clone 未装 git-lfs 时的 LFS 指针）：指针直接删掉重下——旧实现会从
    # 指针末尾「续传」，把真文件接在 130 字节指针文本后面；其余先按「可能已
    # 完整」发 Range 探一次：服务器回 416 即已完整（有哈希就顺手核对），
    # 回 206 才把它改名成 .part 续写。
    existing = part.stat().st_size if part.exists() else 0
    legacy = False
    if existing == 0 and dest.exists():
        if not _file_is_real(dest):
            _discard(dest, part)
        else:
            legacy = True
            existing = dest.stat().st_size

    url = _apply_mirror(url)   # 套用镜像站改写（若有设置）
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    if existing > 0:
        req.add_header("Range", f"bytes={existing}-")

    try:
        resp = urllib.request.urlopen(req, timeout=30, context=_ssl_ctx())
    except urllib.error.HTTPError as e:
        if e.code == 416:
            # 416 Range Not Satisfiable = 服务器按 existing 判断本地内容已完整。
            # 有清单哈希/pin 时顺手核对一次——历史中断留下的「恰好完整」
            # 残档这里是最后防线；无哈希可比时维持原行为直接放行。
            if existing > 0:
                if expected is not None:
                    actual = _sha256(part if part.exists() else dest)
                    if actual != expected:
                        _discard(dest, part)
                        log_error(f"{dest.name} SHA256 校验不符（已删除残档）",
                                  exc=None)
                        raise RuntimeError(
                            f"{dest.name} 的 SHA256 与预期值不符"
                            f"（可能被篡改或此前下载损坏，残档已删除）。")
                    log_download(f"{dest.name}: SHA256 OK (already complete)")
                _promote(part, dest)
            return
        raise
    except urllib.error.URLError as e:
        # 证书验证失败（企业代理重签 TLS、系统缺根证书）→ 降级不验证重试一次。
        # 来源全为固定可信主机（HF / GitHub），风险可控；留痕供诊断。
        # 只接 URLError（SSLCertVerificationError 的 urllib 包装），
        # 其他网络错误（超时/DNS）交由上层备援逻辑处理。
        reason = getattr(e, "reason", None)
        is_cert = isinstance(reason, ssl.SSLCertVerificationError) or \
            "CERTIFICATE_VERIFY_FAILED" in str(reason)
        if not is_cert:
            raise
        # 降级为不验证只允许固定可信主机：其他主机（如自设镜像站不在
        # 名单内）保持强制验证，证书失败原样抛错，绝不静默放行。
        if _url_host(url) not in _TLS_FALLBACK_HOSTS:
            raise
        # 「证书验证失败」本身正是中间人可主动制造的现象：无哈希保护的下载
        # 一旦自动降级，攻击者就能原样替换内容（首次下载的 CrispASR 核心
        # zip 是 TOFU、尚无 pin；OpenVINO 的 xml/vocab 等小文件不在清单里）。
        # 默认只对「有清单哈希或 pin」的下载自动降级——完整性由 SHA256 保证；
        # 其余必须使用者显式开启（设置里的「允许证书不受信任时继续下载」），
        # 或在加载失败后点「仅此一次」（本线程一次性放行，见 set_tls_insecure_once）。
        if expected is None and not _tls_insecure_ok():
            log_error("HTTPS 证书验证失败，且该文件没有哈希保护，已拒绝自动降级："
                      f"{url}", exc=None)
            raise TlsUntrustedError(
                "HTTPS 证书验证失败（企业／校园网的 HTTPS 代理重签了证书，或网络"
                "被劫持）。这个文件没有哈希校验保护，为防止被替换，不再自动改为"
                "「不验证」下载。确认所在网络可信后，可在设置里开启「允许证书不受"
                "信任时继续下载」再重试。") from e
        if expected:
            log_warn(f"HTTPS 证书验证失败，降级为不验证下载：{url}"
                     f"（完整性由下载后 SHA256 校验保证）")
        else:
            log_warn(f"HTTPS 证书验证失败，按设置降级为不验证下载：{url}"
                     f"（⚠ 无哈希清单/pin，来源身份未经验证）")
        resp = urllib.request.urlopen(req, timeout=30,
                                      context=_ssl_ctx_unverified())

    content_length = int(resp.headers.get("Content-Length", 0))

    # 追加写入（resume）或全新写入
    mode = "ab" if existing > 0 and resp.status == 206 else "wb"
    if mode == "wb":
        existing = 0
    elif legacy:
        # 服务器确认还有后续字节 → 正式路径上的是旧版残档：改名成 .part 续写
        os.replace(dest, part)
        legacy = False
    # total 必须在 existing 归零之后计算：服务器忽略 Range 返回 200 完整内容时，
    # Content-Length 即全文件大小，残档大小不能重复计入（否则对账必失败、误删完整文件）。
    total = existing + content_length if content_length else 0

    done = existing
    try:
        with open(part, mode) as f:
            while True:
                chunk = resp.read(1 << 16)   # 64 KB
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if progress_cb and total:
                    progress_cb(done, total)
    finally:
        resp.close()

    # ── 完整性对账 ────────────────────────────────────────────────
    #   服务器有声明长度且收到的字节数不符 → 连接中断的静默截断。
    #   删除残档（下次重下）并抛错；断点续传场景 done 应等于 total。
    #   （读循环中途抛异常——连接重置／超时——时不走这里：.part 留着下次续传，
    #   正式路径上本来就没有文件，不会被误当成已下载。）
    if total and done != total:
        _discard(dest, part)
        log_error(f"下载完整性校验失败（已删除残档）", exc=None)
        log_download(f"{dest.name}: received {done}/{total} bytes — file removed")
        raise RuntimeError(
            f"下载中断：{dest.name} 只收到 {done/1_048_576:.0f}/{total/1_048_576:.0f} MB"
            "（残档已删除，重试将重新下载）。")

    # ── SHA256 校验 / TOFU pin ────────────────────────────────────
    if expected:
        log_download(f"{dest.name}: verifying SHA256…")
        actual = _sha256(part)
        if actual != expected:
            _discard(dest, part)
            log_error(f"{dest.name} SHA256 校验不符（已删除残档）", exc=None)
            raise RuntimeError(
                f"{dest.name} 的 SHA256 与预期值不符"
                f"（官方清单或首次下载记录；可能被篡改或下载损坏，"
                f"残档已删除）。")
        log_download(f"{dest.name}: SHA256 OK")
    elif pin_scope is not None and done > 0:
        # TOFU：无官方哈希的可执行件（CrispASR 核心 zip），首次成功下载
        # 记录 pin；此后同 URL 再下载必须吻合，防止内容被静默替换。
        actual = _sha256(part)
        prev = _load_pin(pin_scope, pin_url)
        if prev and prev != actual:
            _discard(dest, part)
            log_error(f"{dest.name} 与首次下载记录的 SHA256 不符（已删除残档）",
                      exc=None)
            raise RuntimeError(
                f"{dest.name} 的 SHA256 与首次下载记录不符"
                f"（来源内容已变化或下载损坏，残档已删除）。")
        if not prev:
            _save_pin(pin_scope, pin_url, actual)
    # 全部对账通过 → 正式文件此刻才出现
    _promote(part, dest)
    log_download(f"{dest.name}: download OK ({done/1_048_576:.1f} MB)")


def _safe_print(*args, **kwargs):
    """GBK 等非 Unicode 控制台安全的 print。

    消息含 ⚠✅❌ 等字符时，简体中文 Windows（GBK）的 print 会抛
    UnicodeEncodeError——下载备援逻辑里的提示 print 反而把原始网络错误
    取代掉（用户反馈实录：加载失败显示的正是这个编码错误）。
    编码不了的字符替换为 '?'，保证消息能出去、异常不再上抛。
    """
    import sys as _sys
    out = kwargs.get("file") or _sys.stdout
    enc = getattr(out, "encoding", None) or "utf-8"
    msg = " ".join(str(a) for a in args)
    try:
        msg.encode(enc, errors="strict")
    except UnicodeEncodeError:
        msg = msg.encode(enc, errors="replace").decode(enc, errors="replace")
    kwargs.pop("file", None)
    print(msg, **kwargs)


def _download_file_with_fallback(
    fname: str,
    dest: Path,
    progress_cb=None,
):
    """
    先尝试主要 HF 来源，若连接失败则自动切换至备用来源。
    VAD 等非 HF 文件（url 已为完整 URL）直接下载，不套用备援。
    """
    primary_url  = f"{_HF_BASE_PRIMARY}/{fname}"
    fallback_url = f"{_HF_BASE_FALLBACK}/{fname}"

    try:
        _download_file(primary_url, dest, progress_cb)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as primary_err:
        # 主要来源失败，切换备用
        _safe_print(f"\n⚠ 主要来源失败（{primary_err}），切换至备用来源…")
        _download_file(fallback_url, dest, progress_cb)


# ══════════════════════════════════════════════════════════════════════
# 批量下载所有模型
# ══════════════════════════════════════════════════════════════════════

def download_all(model_dir: Path, progress_cb=None):
    """
    下载所有缺少的模型至 model_dir。
    progress_cb(pct: float, msg: str)   pct ∈ [0, 1]
    下载失败时抛出例外。
    """
    ov_dir, vad_path = _get_paths(model_dir)
    ov_dir.mkdir(parents=True, exist_ok=True)

    # 建立下载任务清单 (dest, hf_fname_or_direct_url, is_direct_url)
    # _file_is_real() 同时排除「不存在」与「Git LFS pointer」两种情况
    tasks: list[tuple[Path, str, bool]] = []
    for fname in list(REQUIRED_BIN.keys()) + REQUIRED_OTHER:
        dest = ov_dir / fname
        # 小型配置文件若已存在则跳过；大型 .bin 若存在也先跳过（full_verify 再补）
        # 使用 _file_is_real() 避免将 Git LFS 指标档误判为有效文件
        if not _file_is_real(dest):
            tasks.append((dest, fname, False))   # HF 相对路径，使用备援机制
    if not _file_is_real(vad_path):
        tasks.append((vad_path, _VAD_URL, True))  # 直接 URL，不需备援

    if not tasks:
        if progress_cb:
            progress_cb(1.0, "所有文件已存在")
        return

    total_tasks = len(tasks)
    for idx, (dest, fname_or_url, is_direct) in enumerate(tasks):
        fname = dest.name
        base_pct = idx / total_tasks
        span_pct = 1.0 / total_tasks

        if progress_cb:
            progress_cb(base_pct, f"下载 {fname}…")

        def _file_cb(done: int, total: int,
                     _b=base_pct, _s=span_pct, _f=fname):
            if progress_cb and total > 0:
                progress_cb(
                    _b + _s * done / total,
                    f"下载 {_f}…  {done/1_048_576:.1f} / {total/1_048_576:.1f} MB",
                )

        if is_direct:
            _download_file(fname_or_url, dest, progress_cb=_file_cb)
        else:
            _download_file_with_fallback(fname_or_url, dest, progress_cb=_file_cb)

        if progress_cb:
            progress_cb(base_pct + span_pct, f"✅ {fname}")

    if progress_cb:
        progress_cb(1.0, "下载完成！")


# ══════════════════════════════════════════════════════════════════════
# 命令行界面
# ══════════════════════════════════════════════════════════════════════

def _cli_bar(pct: float, msg: str):
    filled = int(pct * 40)
    bar    = "█" * filled + "░" * (40 - filled)
    _safe_print(f"\r[{bar}] {pct*100:5.1f}%  {msg:<45}", end="", flush=True)


if __name__ == "__main__":
    check_only = "--check" in sys.argv
    model_dir  = _DEFAULT_MODEL_DIR

    _safe_print("=== Qwen3-ASR 模型完整性检查 ===\n")
    _safe_print(f"模型路径：{model_dir}\n")

    if quick_check(model_dir):
        _safe_print("所有文件存在，正在验证哈希…")
        ok, msg = full_verify(model_dir, progress_cb=_cli_bar,
                              purge_bad=not check_only)
        _safe_print()
        if ok:
            _safe_print("✅ 模型完整，无需下载")
        else:
            _safe_print(f"❌ {msg}")
            if not check_only:
                _safe_print("正在重新下载损坏的文件…")
                download_all(model_dir, _cli_bar)
                _safe_print("\n✅ 完成")
    else:
        _safe_print("模型不完整或尚未下载")
        if check_only:
            sys.exit(1)
        _safe_print(f"从 HuggingFace 下载（约 1.2 GB）：{_HF_REPO_PRIMARY}（备用：{_HF_REPO_FALLBACK}）")
        _safe_print("首次下载视网络速度可能需要 5–30 分钟\n")
        download_all(model_dir, _cli_bar)
        _safe_print("\n✅ 下载完成")
