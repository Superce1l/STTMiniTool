"""downloader 完整性防线：SHA256 清单、TLS 降级防线、TOFU pin、HTTP 下载流程

分层：
  • 纯函数（清单覆盖 / 主机名单 / pin 读写）——无网络无磁盘依赖（pin 用临时目录）
  • HTTP 流程（本机 ThreadingHTTPServer 回环）——成功 / 截断 / TOFU 篡改 / 断点续传
"""
import hashlib
import json
import re
import socket
import struct
import sys
import tempfile
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入
import downloader as D


class TestSha256Manifest(unittest.TestCase):
    def test_hashes_wellformed(self):
        for key, digest in D._SHA256_MANIFEST.items():
            self.assertRegex(key, r"^[^/]+/[^/]+/.+$", key)
            self.assertRegex(digest, r"^[0-9a-f]{64}$", key)

    def test_all_model_download_urls_covered(self):
        """项目实际使用的每个 HF 下载 URL 都必须能推导出清单内的键。"""
        urls = [
            D._VAD_URL, D._FA_BIN_URL, D._FFMPEG_ZIP_URL,
            f"{D._HF_1P7B_BASE}/audio_encoder_model.bin",
            f"{D._HF_1P7B_BASE}/decoder_kv_model.bin",
            f"{D._DIAR_BASE}/segmentation-community-1.onnx",
            f"{D._DIAR_BASE}/embedding_model.onnx",
            "https://huggingface.co/dseditor/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO/resolve/main/decoder_model.bin",
            "https://huggingface.co/Echo9Zulu/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO/resolve/main/decoder_model.bin",
            f"{D._ALIGNER_GGUF_BASE}/qwen3-forced-aligner-0.6b-q5_0.gguf",
            f"{D._ALIGNER_GGUF_BASE}/qwen3-forced-aligner-0.6b-f16.gguf",
            f"{D._QWEN3_ASR_GGUF_BASE}/qwen3-asr-1.7b-q8_0.gguf",
            f"{D._QWEN3_ASR_GGUF_BASE}/qwen3-asr-1.7b-f16.gguf",
            f"{D._QWEN3_ASR_JA_GGUF_BASE}/qwen3-asr-1.7b-ja-anime-q4_k.gguf",
            # Cohere Transcribe 2（两个模型 × 三量化）
            *[
                f"https://huggingface.co/{D._cohere2_repo(m)}/resolve/main/{D.cohere2_gguf_filename(m, q)}"
                for m in ("cohere2", "cohere2-nano") for q in ("q4", "q8", "f16")
            ],
            # FireRedASR2-AED（三量化）＋ FireRedPunc 标点模型
            *[f"{D._FIRERED_ASR2_GGUF_BASE}/{f}" for f in D._FIRERED_ASR2_GGUF_FILES.values()],
            *[f"{D._FIRERED_PUNC_BASE}/{f}" for f in D._FIRERED_PUNC_FILES.values()],
        ]
        for u in urls:
            self.assertIn(D._sha_key_for_url(u), D._SHA256_MANIFEST, u)

    def test_github_release_zip_uncovered_goes_tofu(self):
        self.assertIsNone(D._sha_key_for_url(
            "https://github.com/CrispStrobe/CrispASR/releases/download/"
            "v0.8.44/crispasr-windows-x86_64-vulkan.zip"))

    def test_mirror_rewrite_keeps_key(self):
        """镜像只换域名：哈希键始终从**官方 URL** 推导，与实际请求的域名无关。

        旧版这条断言对同一个 URL 调两次再比较——恒真，什么都锁不住。
        """
        official = "https://huggingface.co/cstr/qwen3-asr-1.7b-GGUF/resolve/main/x.gguf"
        self.addCleanup(D.set_mirror, "")
        D.set_mirror("https://hf-mirror.com")
        mirrored = D._apply_mirror(official)
        self.assertEqual(
            mirrored, "https://hf-mirror.com/cstr/qwen3-asr-1.7b-GGUF/resolve/main/x.gguf")
        self.assertIsNone(D._sha_key_for_url(mirrored))     # 镜像域名推不出清单键
        self.assertEqual(D._sha_key_for_url(official),
                         "cstr/qwen3-asr-1.7b-GGUF/x.gguf")
        # GitHub 来源不套镜像
        gh = "https://github.com/a/b/releases/download/v1/x.zip"
        self.assertEqual(D._apply_mirror(gh), gh)

    def test_set_mirror_normalizes_scheme(self):
        """填裸域名要补 https://；空串恢复官方来源；解析不出主机的当作没设。"""
        self.addCleanup(D.set_mirror, "")
        D.set_mirror("hf-mirror.com/")
        self.assertEqual(D._apply_mirror("https://huggingface.co/x/y"),
                         "https://hf-mirror.com/x/y")
        D.set_mirror("")
        self.assertEqual(D._apply_mirror("https://huggingface.co/x/y"),
                         "https://huggingface.co/x/y")
        D.set_mirror("://")
        self.assertEqual(D._MIRROR_BASE, "")


class TestTlsFallbackGuard(unittest.TestCase):
    def test_used_hosts_allowlisted(self):
        for host in ("huggingface.co", "hf-mirror.com", "github.com",
                     "raw.githubusercontent.com"):
            self.assertIn(host, D._TLS_FALLBACK_HOSTS)

    def test_url_host_extraction(self):
        self.assertEqual(D._url_host("https://hf-mirror.com/a/b"), "hf-mirror.com")
        self.assertEqual(D._url_host("https://github.com/x"), "github.com")
        self.assertEqual(D._url_host("garbage"), "")

    def test_cert_failure_on_unknown_host_reraises(self):
        """非名单内主机证书失败必须原样抛错（绝不静默降级为不验证）。"""
        err = urllib.error.URLError(reason=ssl_cert_error())
        req = object()
        with mock.patch.object(D.urllib.request, "urlopen", side_effect=err) as m:
            with self.assertRaises(urllib.error.URLError):
                D._download_file("https://evil.example.com/x.bin",
                                 Path(tempfile.gettempdir()) / "unused")
        m.assert_called_once()   # 未发生第二次（降级）请求

    # ── 证书失败时「降不降级」的判定 ────────────────────────────────
    # 「证书验证失败」本身正是中间人可主动制造的现象，所以降级与否取决于这次
    # 下载有没有哈希保护（清单哈希 / TOFU pin），而不是只看主机名单。
    _NOHASH_URL = "https://huggingface.co/someone/some-repo/resolve/main/config.json"

    def _cert_fail_once(self, body=b"payload"):
        """首次 urlopen 抛证书错误；记录每次调用拿到的 context。"""
        calls = []

        def fake(req, timeout=None, context=None):
            calls.append(context)
            if len(calls) == 1:
                raise urllib.error.URLError(reason=ssl_cert_error())
            return _FakeResp(body)

        return calls, fake

    def _tmp_dest(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        return Path(td.name) / "cfg.bin"

    def test_cert_failure_without_hash_refused_by_default(self):
        """名单内主机 + 无哈希保护 → 默认拒绝降级：只请求一次、不落盘、给出可读原因。"""
        import ssl as _ssl
        self.assertFalse(D._tls_insecure_ok())
        calls, fake = self._cert_fail_once()
        dest = self._tmp_dest()
        with mock.patch.object(D.urllib.request, "urlopen", side_effect=fake):
            with self.assertRaisesRegex(RuntimeError, "没有哈希校验保护"):
                D._download_file(self._NOHASH_URL, dest)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].verify_mode, _ssl.CERT_REQUIRED)   # 首次照常验证
        self.assertFalse(dest.exists())

    def test_cert_failure_without_hash_downgrades_only_when_opted_in(self):
        """使用者显式开启后才降级，且第二次请求确实用「不验证」的 context。"""
        import ssl as _ssl
        self.addCleanup(D.set_tls_insecure, False)
        D.set_tls_insecure(True)
        calls, fake = self._cert_fail_once(b"cfg-data")
        dest = self._tmp_dest()
        with mock.patch.object(D.urllib.request, "urlopen", side_effect=fake):
            D._download_file(self._NOHASH_URL, dest)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1].verify_mode, _ssl.CERT_NONE)
        self.assertEqual(dest.read_bytes(), b"cfg-data")

    def test_tls_switch_is_strictly_boolean(self):
        """bool("false") 是 True：字符串形式的「关」不能把开关打开（设置层先归一成布尔）。"""
        self.addCleanup(D.set_tls_insecure, False)
        for v in ("false", "0", "true", "yes", "", None, 0, 2):
            D.set_tls_insecure(v)
            self.assertFalse(D._tls_insecure_ok(), repr(v))
        D.set_tls_insecure(True)
        self.assertTrue(D._tls_insecure_ok())
        D.set_tls_insecure(1)
        self.assertTrue(D._tls_insecure_ok())

    def test_cert_failure_with_manifest_hash_downgrades_by_default(self):
        """有清单哈希的下载仍自动降级：完整性由下载后的 SHA256 校验保证。"""
        import ssl as _ssl
        body = b"model-weights"
        key = D._sha_key_for_url(
            "https://huggingface.co/cstr/qwen3-asr-1.7b-GGUF/resolve/main/x.gguf")
        calls, fake = self._cert_fail_once(body)
        dest = self._tmp_dest()
        url = "https://huggingface.co/cstr/qwen3-asr-1.7b-GGUF/resolve/main/x.gguf"
        with mock.patch.dict(D._SHA256_MANIFEST, {key: hashlib.sha256(body).hexdigest()}):
            with mock.patch.object(D.urllib.request, "urlopen", side_effect=fake):
                D._download_file(url, dest)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1].verify_mode, _ssl.CERT_NONE)
        self.assertEqual(dest.read_bytes(), body)

    def test_manifest_hash_mismatch_after_downgrade_deleted(self):
        """降级通道上拿到的内容与清单不符 → 删档抛错（清单哈希是这条通道的唯一防线）。"""
        key = D._sha_key_for_url(
            "https://huggingface.co/cstr/qwen3-asr-1.7b-GGUF/resolve/main/x.gguf")
        calls, fake = self._cert_fail_once(b"TAMPERED")
        dest = self._tmp_dest()
        url = "https://huggingface.co/cstr/qwen3-asr-1.7b-GGUF/resolve/main/x.gguf"
        with mock.patch.dict(D._SHA256_MANIFEST, {key: hashlib.sha256(b"real").hexdigest()}):
            with mock.patch.object(D.urllib.request, "urlopen", side_effect=fake):
                with self.assertRaisesRegex(RuntimeError, "与预期值不符"):
                    D._download_file(url, dest)
        self.assertFalse(dest.exists())
        self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_ssl_ctx_never_returns_unverified(self):
        """_ssl_ctx 的兜底不得再是 CERT_NONE（那条路没有主机名单也没有哈希）。"""
        import ssl as _ssl
        ctx = D._ssl_ctx()
        self.assertEqual(ctx.verify_mode, _ssl.CERT_REQUIRED)
        self.assertTrue(ctx.check_hostname)


class TestPins(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            scope = Path(td)
            self.assertIsNone(D._load_pin(scope, "http://x/y.zip"))
            D._save_pin(scope, "http://x/y.zip", "a" * 64)
            self.assertEqual(D._load_pin(scope, "http://x/y.zip"), "a" * 64)

    def test_corrupt_or_malformed_pin_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            f = D._pins_path(Path(td))
            f.write_text("not json", encoding="utf-8")
            self.assertIsNone(D._load_pin(Path(td), "http://x"))
            f.write_text(json.dumps({"http://x": "short"}), encoding="utf-8")
            self.assertIsNone(D._load_pin(Path(td), "http://x"))


def ssl_cert_error():
    import ssl
    try:
        return ssl.SSLCertVerificationError(
            "CERTIFICATE_VERIFY_FAILED", "self signed certificate")
    except AttributeError:   # 极老 Python 兜底（项目要求 3.10+，不会走到）
        return OSError("CERTIFICATE_VERIFY_FAILED")


class _FakeResp:
    """urlopen 的替身：够 _download_file_impl 读 headers / read / close 即可。"""

    def __init__(self, body=b"", status=200):
        self._body = body
        self.status = status
        self.headers = {"Content-Length": str(len(body))}

    def read(self, n=-1):
        n = len(self._body) if n is None or n < 0 else n
        chunk, self._body = self._body[:n], self._body[n:]
        return chunk

    def close(self):
        pass


class _Server(ThreadingHTTPServer):
    """可编程回环服务器：按 payload/mode 应答。daemon_threads = True。"""
    daemon_threads = True
    payload = b""
    declare_extra = 0        # Content-Length 多声明的字节数（模拟静默截断）
    support_range = False    # 是否支持 Range（断点续传 206）
    rst_after = None         # 发这么多字节后强制 RST（模拟连接被重置；None = 不用）


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):      # 静音测试输出
        pass

    def do_GET(self):
        payload = type(self.server).payload
        rng = self.headers.get("Range")
        if rng and type(self.server).support_range and rng.startswith("bytes="):
            start = int(rng.removeprefix("bytes=").split("-")[0])
            body = payload[start:]
            self.send_response(206)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        total = len(payload) + type(self.server).declare_extra
        self.send_response(200)
        self.send_header("Content-Length", str(total))
        self.end_headers()
        cut = type(self.server).rst_after
        if cut is not None:
            self.wfile.write(payload[:cut])
            self.wfile.flush()
            # SO_LINGER=0 再 close → 对端收到 RST（读循环抛 ConnectionResetError），
            # 而不是读到 EOF 的「静默截断」——这是残档留在磁盘上的那条真实路径。
            self.connection.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER,
                struct.pack("hh", 1, 0) if sys.platform == "win32" else struct.pack("ii", 1, 0))
            self.connection.close()
            self.close_connection = True
            return
        self.wfile.write(payload)


class TestDownloadFileHttp(unittest.TestCase):
    """经真实回环 HTTP 验证 _download_file 的完整性与断点续传。"""

    def setUp(self):
        self.srv = _Server(("127.0.0.1", 0), _Handler)
        self.port = self.srv.server_address[1]
        self._thread = None
        self.url = f"http://127.0.0.1:{self.port}/core.zip"   # 非 HF 形态 → TOFU
        self._td = tempfile.TemporaryDirectory()
        self.scope = Path(self._td.name)
        self.dest = self.scope / "core.zip"

    def tearDown(self):
        if self._thread:
            self.srv.shutdown()
            self._thread.join(timeout=5)
        self._td.cleanup()

    def _serve(self, payload, declare_extra=0, support_range=False, rst_after=None):
        type(self.srv).payload = payload
        type(self.srv).declare_extra = declare_extra
        type(self.srv).support_range = support_range
        type(self.srv).rst_after = rst_after
        import threading
        self._thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self._thread.start()

    def test_success_and_tofu_pin_recorded(self):
        payload = b"crispasr-core" * 1000
        self._serve(payload)
        D._download_file(self.url, self.dest, pin_scope=self.scope)
        self.assertEqual(self.dest.read_bytes(), payload)
        pin = D._load_pin(self.scope, self.url)
        self.assertIsInstance(pin, str)
        self.assertEqual(pin, D._sha256(self.dest))

    def test_tofu_tamper_detected_on_redownload(self):
        """同 URL 内容被替换（同长度）→ 哈希与首下载 pin 不符，删档报错。"""
        self._serve(b"A" * 4096)
        D._download_file(self.url, self.dest, pin_scope=self.scope)
        first = self.dest.read_bytes()
        first_hash = hashlib.sha256(first).hexdigest()
        self.dest.unlink()
        self._serve(b"B" * 4096)     # 同长度、不同内容
        with self.assertRaises(RuntimeError) as ctx:
            D._download_file(self.url, self.dest, pin_scope=self.scope)
        self.assertFalse(self.dest.exists())          # 残档已删除
        self.assertIn("首次下载", str(ctx.exception))
        # pin 本身未被篡改值覆盖
        self.assertEqual(D._load_pin(self.scope, self.url), first_hash)

    def test_truncated_download_deleted(self):
        """声明长度 > 实发字节（连接中断静默截断）→ 删档抛错。"""
        payload = b"Z" * 8192
        self._serve(payload, declare_extra=1024)
        with self.assertRaises(RuntimeError) as ctx:
            D._download_file(self.url, self.dest)
        self.assertFalse(self.dest.exists())
        self.assertIn("只收到", str(ctx.exception))

    def test_resume_completes_partial_file(self):
        """断点续传：本地已有前半段 + 服务器支持 Range → 补全后内容完整。"""
        payload = bytes(range(256)) * 64        # 16KB，可切片
        self._serve(payload, support_range=True)
        partial = self.scope / "core.zip"
        partial.write_bytes(payload[:8000])     # 预置残档（模拟上次中断）
        D._download_file(self.url, self.dest)
        self.assertEqual(self.dest.read_bytes(), payload)

    # ── 残档不得出现在正式路径上 ────────────────────────────────────
    def test_reset_midstream_never_leaves_file_at_final_path(self):
        """回归：连接中途被重置 → 正式路径上不能留下任何文件。

        旧实现直接写 dest：异常路径不清理，残档留在最终路径；而各下载入口与
        quick_check 只看存在性，一次连接重置就能让模型被永久当成「已下载」。
        """
        payload = b"Q" * 65536
        self._serve(payload, rst_after=30000)
        with self.assertRaises((OSError, RuntimeError)):
            D._download_file(self.url, self.dest)
        self.assertFalse(self.dest.exists(), "残档出现在了正式路径上")
        self.assertFalse(D._file_is_real(self.dest))

    def test_reset_midstream_keeps_part_and_resumes(self):
        """被重置后 .part 留着（下次续传），续传完成后才出现正式文件。"""
        payload = bytes(range(256)) * 256       # 64KB
        self._serve(payload, rst_after=30000)
        try:
            D._download_file(self.url, self.dest)
            raised = None
        except (OSError, RuntimeError) as e:    # RST → OSError；个别平台可能是 FIN
            raised = e
        part = self.dest.with_name(self.dest.name + ".part")
        self.assertFalse(self.dest.exists())
        if raised is None:                      # 整档竟已收全（不应发生）
            self.fail("server reset but download reported success")
        # 第二次：服务器恢复正常并支持 Range → 补全
        if self._thread:
            self.srv.shutdown()
            self._thread.join(timeout=5)
            self._thread = None
        self._serve(payload, support_range=True)
        D._download_file(self.url, self.dest)
        self.assertEqual(self.dest.read_bytes(), payload)
        self.assertFalse(part.exists(), "落成正式文件后 .part 应消失")

    def test_lfs_pointer_at_dest_is_replaced_not_appended(self):
        """git clone 未装 git-lfs 留下的 130 字节指针：必须整个重下，
        不能从指针末尾「续传」把真文件接在指针文本后面。"""
        payload = bytes(range(128)) * 300
        pointer = (b"version https://git-lfs.github.com/spec/v1\n"
                   b"oid sha256:" + b"a" * 64 + b"\nsize " +
                   str(len(payload)).encode() + b"\n")
        self.dest.write_bytes(pointer)
        self._serve(payload, support_range=True)
        D._download_file(self.url, self.dest)
        self.assertEqual(self.dest.read_bytes(), payload)

    def test_qwen3_short_circuit_ignores_leftover_part(self):
        """下载中断后 quick_check 必须判「未下载」（.part 不算数）。"""
        fname = D.qwen3_asr_gguf_filename("q8")
        d = self.scope / "ov_models"
        d.mkdir()
        (d / (fname + ".part")).write_bytes(b"half")
        self.assertFalse(D.quick_check_qwen3_asr_gguf(d, "q8"))
        self.assertEqual(D.missing_files_qwen3_asr_gguf(d, "q8"), [fname])

    def test_qwen3_quick_check_only_accepts_root_file(self):
        """与 download / missing_files / 引擎加载同口径：只看模型目录根目录。

        模型只在子目录里时这里报「已就绪」、加载时就不下载，随后因根目录没有文件
        而失败（v2.5.1 修过的同类问题，原用例挂在 Whisper 上，改挂到 qwen3）。
        """
        fname = D.qwen3_asr_gguf_filename("q8")
        d = self.scope / "ov_models"
        (d / "models").mkdir(parents=True)
        with open(d / "models" / fname, "wb") as f:
            f.truncate(D._GGUF_MIN_BYTES + 1)              # 稀疏文件，瞬间生成
        self.assertFalse(D.quick_check_qwen3_asr_gguf(d, "q8"))
        self.assertEqual(D.missing_files_qwen3_asr_gguf(d, "q8"), [fname])
        with open(d / fname, "wb") as f:
            f.truncate(D._GGUF_MIN_BYTES + 1)
        self.assertTrue(D.quick_check_qwen3_asr_gguf(d, "q8"))

    def test_firered_punc_partial_file_is_not_real(self):
        """FireRedPunc Q8 只有 108 MB：下到 101 MB 的残档不能被 100 MB 通用下限放行。"""
        d = self.scope / "ov_models"
        d.mkdir()
        p = d / D.firered_punc_filename()
        with open(p, "wb") as f:
            f.truncate(101 * 1024 * 1024)                  # 稀疏文件，瞬间生成
        self.assertFalse(D.quick_check_firered_punc(d))
        with open(p, "wb") as f:
            f.truncate(D._FIRERED_PUNC_MIN_BYTES["q8"])
        self.assertTrue(D.quick_check_firered_punc(d))

    def test_whisper_downloads_are_gone(self):
        """OpenAI Whisper 系列已移除：下载器不再有其下载/检查入口，哈希清单也不含其键。"""
        for name in ("download_whisper_ggml", "quick_check_whisper_ggml",
                     "missing_files_whisper_ggml", "whisper_ggml_filename",
                     "_WHISPER_SIZES"):
            self.assertFalse(hasattr(D, name), name)
        self.assertFalse(any("whisper.cpp" in k for k in D._SHA256_MANIFEST))


class TestAlignerLocation(unittest.TestCase):
    """ForcedAligner GGUF 的存放位置（issue #7）。

    契约：下载／检查一律指向**模型目录**；旧版遗留的 crispasr/ 位置仍能找到
    （升级不重下 643MB），且模型目录里的档优先。
    """

    def test_find_prefers_model_dir_then_legacy(self):
        with tempfile.TemporaryDirectory() as td:
            model, legacy = Path(td) / "ov_models", Path(td) / "crispasr"
            model.mkdir()
            legacy.mkdir()
            name = D.aligner_gguf_filename("q5")
            (legacy / name).write_bytes(b"x" * 1024)
            self.assertEqual(D.find_aligner_gguf(model, "q5", legacy), legacy / name)
            (model / name).write_bytes(b"y" * 1024)
            self.assertEqual(D.find_aligner_gguf(model, "q5", legacy), model / name)

    def test_absent_returns_none_and_lists_missing(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(D.find_aligner_gguf(Path(td), "q5"))
            self.assertFalse(D.quick_check_aligner_gguf(Path(td), "q5"))
            self.assertEqual(D.missing_files_aligner_gguf(Path(td), "q5"),
                             [D.aligner_gguf_filename("q5")])

    def test_download_targets_model_dir(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "models"
            calls = []

            def fake_dl(url, dest, progress_cb=None, pin_scope=None):
                calls.append((url, Path(dest)))
                Path(dest).parent.mkdir(parents=True, exist_ok=True)
                Path(dest).write_bytes(b"gguf" * 512)

            with mock.patch.object(D, "_download_file", side_effect=fake_dl):
                D.download_aligner_gguf(model, "q5")
            want = model / D.aligner_gguf_filename("q5")
            self.assertEqual(calls[0][1], want)
            self.assertTrue(D.quick_check_aligner_gguf(model, "q5"))
            self.assertEqual(D.missing_files_aligner_gguf(model, "q5"), [])


if __name__ == "__main__":
    unittest.main()
