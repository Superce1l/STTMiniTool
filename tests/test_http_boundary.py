"""webview_server 的 HTTP 边界：真实的本机 socket，假的业务后端

WebViewServer 用 __new__ 装配、backend 换成桩：这里只验证「线上」行为——
Host/Origin 校验、目录穿越、残缺/超限上传、坏 JSON、Range 语义、异常兜底与
keep-alive 连接处理、/api/shutdown 的响应与收尾顺序。
业务语义见 test_queue_backend / test_transcribe_orchestration。
"""
import glob
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入
import webview_server as ws


BND = b"----TestBoundaryXYZ"


def multipart(fields=None, fname="clip.wav", data=b"RIFFdata", closing=True):
    out = []
    for k, v in (fields or {}).items():
        out.append(b"--" + BND + b"\r\n"
                   + f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode()
                   + v.encode("utf-8") + b"\r\n")
    out.append(b"--" + BND + b"\r\n"
               + f'Content-Disposition: form-data; name="file"; filename="{fname}"\r\n'
               .encode("utf-8")
               + b"Content-Type: application/octet-stream\r\n\r\n" + data + b"\r\n")
    if closing:
        out.append(b"--" + BND + b"--\r\n")
    return b"".join(out)


def _remove_when_free(path, attempts=60, delay=0.05):
    """删临时文件：还被人占着（处理线程刚读完、杀毒在扫）就稍等重试；最终删不掉
    也不抛——清理失败不该让用例变红。"""
    p = Path(path)
    for _ in range(attempts):
        try:
            p.unlink(missing_ok=True)
            return
        except OSError:
            time.sleep(delay)


class StubBackend:
    """只实现 handler 会调用的方法，并记录调用。"""

    def __init__(self):
        self.engine = types.SimpleNamespace(ready=True)
        self.calls = []
        self.fail_status = False
        self.audio = None                  # queue-audio 返回的文件路径

    def get_status(self):
        if self.fail_status:
            raise RuntimeError("status exploded")
        return {"ok": True}

    def get_settings(self):
        return {"scale": 100}

    def set_settings(self, patch):
        self.calls.append(("set_settings", patch))
        return dict(patch)

    def request_load(self, allow_unverified_once=False):
        self.calls.append(("load", allow_unverified_once))
        return {"ok": True, "loading": True, "alreadyLoaded": False, "wasBusy": False}

    def enqueue_from_upload(self, src, name, fields):
        self.calls.append(("enqueue", name, Path(src).read_bytes()))
        return "job-1"

    def queue_status(self):
        return {"jobs": [], "current": None, "paused": False}

    def queue_result(self, jid):
        return None

    def queue_audio_path(self, jid):
        return str(self.audio) if self.audio else None

    def queue_on_client_gone(self):
        self.calls.append(("client_gone",))

    def cancel(self):
        return True

    def close_queue(self):
        pass

    # 自选外部 GGUF（issue #12）相关路由的桩：只记录调用
    def set_custom_model(self, model="", backend="auto", aligner=""):
        self.calls.append(("custom_model", model, backend, aligner))
        return {"ok": True, "echo": [model, backend, aligner]}

    def browse_file(self, start="", title="选择文件", kind="exe"):
        self.calls.append(("browse_file", start, title, kind))
        return {"ok": False, "path": "", "kind": kind}


class _ServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.be = StubBackend()
        srv = ws.WebViewServer.__new__(ws.WebViewServer)     # 不构造真 WebBackend
        srv.host, srv.hub, srv.backend = "127.0.0.1", ws._EventHub(), cls.be
        srv._httpd = srv._thread = None
        srv._want_port = srv.port = 0
        srv.start()
        cls.srv = srv
        cls.port = srv.port

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def setUp(self):
        self.be.calls.clear()
        self.be.fail_status = False

    def _send(self, method, path, body=b"", headers=None, host=None, ctype=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", host or f"127.0.0.1:{self.port}")
            if ctype:
                conn.putheader("Content-Type", ctype)
            for k, v in (headers or {}).items():
                conn.putheader(k, v)
            if body or method == "POST":
                conn.putheader("Content-Length", str(len(body)))
            conn.endheaders()
            if body:
                conn.send(body)
            r = conn.getresponse()
            data = r.read()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, data
        finally:
            conn.close()

    def _upload(self, path="/api/enqueue", **kw):
        return self._send("POST", path, ctype=f"multipart/form-data; boundary={BND.decode()}",
                          **kw)

    def _spool_dirs(self):
        return set(glob.glob(str(Path(tempfile.gettempdir()) / "asr_*")))


class TestHostOrigin(_ServerCase):
    def test_health_and_api_pass_with_loopback_host(self):
        for host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
            st, _h, body = self._send("GET", "/health", host=host)
            self.assertEqual(st, 200, host)
            self.assertEqual(json.loads(body), {"status": "ok", "model_ready": True})

    def test_bad_host_rejected_before_touching_backend(self):
        st, h, body = self._send("GET", "/api/settings", host="attacker.example")
        self.assertEqual(st, 403)
        self.assertIn("bad host", body.decode())
        st, _h, _b = self._send("POST", "/api/settings", b'{"scale": 50}',
                                host="attacker.example", ctype="application/json")
        self.assertEqual(st, 403)
        self.assertEqual(self.be.calls, [])            # DNS rebinding 碰不到后端

    def test_cross_origin_post_rejected(self):
        st, _h, _b = self._send("POST", "/api/settings", b'{"scale": 50}',
                                headers={"Origin": "http://evil.example"},
                                ctype="application/json")
        self.assertEqual(st, 403)
        self.assertEqual(self.be.calls, [])
        # 同源 Origin 放行
        st, _h, _b = self._send("POST", "/api/settings", b'{"scale": 50}',
                                headers={"Origin": f"http://127.0.0.1:{self.port}"},
                                ctype="application/json")
        self.assertEqual(st, 200)
        self.assertEqual(self.be.calls, [("set_settings", {"scale": 50})])


class TestStatic(_ServerCase):
    def test_index_served(self):
        st, h, body = self._send("GET", "/")
        self.assertEqual(st, 200)
        self.assertEqual(h["content-type"], "text/html; charset=utf-8")
        self.assertIn(b"<html", body.lower())

    def test_fonts_served_from_web_dir(self):
        """字体随程序内置：页面走的就是这条静态路径（打包后是 webview_assets/fonts/）。"""
        st, h, body = self._send("GET", "/css/fonts.css")
        self.assertEqual(st, 200)
        self.assertEqual(h["content-type"], "text/css; charset=utf-8")
        self.assertEqual(body, (ws.WEB_DIR / "css" / "fonts.css").read_bytes())
        urls = re.findall(r'url\("(\.\./fonts/[^"]+)"\)', body.decode("utf-8"))
        for prefix in ("space-grotesk", "noto-sans-sc", "space-mono"):
            path = "/" + next(u for u in urls if u.startswith(f"../fonts/{prefix}-")).removeprefix("../")
            st, h, body = self._send("GET", path)
            self.assertEqual(st, 200, path)
            self.assertEqual(h["content-type"], "font/woff2", path)
            self.assertEqual(body, (ws.WEB_DIR / path.lstrip("/")).read_bytes(), path)

    def test_directory_traversal_blocked(self):
        st, _h, _b = self._send("GET", "/../webview_backend.py")
        self.assertEqual(st, 403)
        # 编码过的穿越不会被解一次码再拼路径 → 当成不存在的文件名
        st, _h, body = self._send("GET", "/%2e%2e%2fwebview_backend.py")
        self.assertIn(st, (403, 404))
        self.assertNotIn(b"class WebBackend", body)
        st, _h, _b = self._send("GET", "/..%5cwebview_backend.py")
        self.assertIn(st, (403, 404))

    def test_unknown_api_is_404_json(self):
        st, _h, body = self._send("GET", "/api/nope")
        self.assertEqual(st, 404)
        self.assertIn("error", json.loads(body))


class TestUploadBoundary(_ServerCase):
    def test_good_upload_reaches_backend_and_tmp_is_cleaned(self):
        before = self._spool_dirs()
        body = multipart({"language": "Chinese", "hint": "术语"})
        st, _h, data = self._upload(body=body)
        self.assertEqual(st, 200, data)
        self.assertEqual(json.loads(data)["jobId"], "job-1")
        self.assertEqual(self.be.calls, [("enqueue", "clip.wav", b"RIFFdata")])
        # asr_enq_* 不残留。清理在 handler 的 finally 里，晚于响应写出 → 轮询等待
        deadline = time.monotonic() + 5
        while self._spool_dirs() != before and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self._spool_dirs(), before)

    def test_truncated_upload_is_rejected(self):
        """声明 100 字节只来一半（连接中途断开）→ 400，残档不入队。

        旧实现把 EOF 当正常结束：前半段文件被收下送去转录，用户拿到半版字幕。
        """
        body = multipart()
        st = self._send_truncated("/api/enqueue", body, len(body),
                                  send=body[: len(body) // 2])
        self.assertEqual(st, 400)
        self.assertEqual(self.be.calls, [])

    def test_body_shorter_than_declared_without_closing_boundary_is_rejected(self):
        """连接干脆地关了但没发关闭边界：同样不能当完整上传。"""
        body = multipart(closing=False)
        st = self._send_truncated("/api/enqueue", body, len(body))
        self.assertEqual(st, 400)
        self.assertEqual(self.be.calls, [])

    def _send_truncated(self, path, body, declared, send=None):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        try:
            head = (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
                    f"Content-Type: multipart/form-data; boundary={BND.decode()}\r\n"
                    f"Content-Length: {declared}\r\n\r\n").encode()
            s.sendall(head + (body if send is None else send))
            s.shutdown(socket.SHUT_WR)               # 对端 EOF = 客户端断开
            resp = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                resp += chunk
        finally:
            s.close()
        self.assertTrue(resp.startswith(b"HTTP/1.1 "), resp[:80])
        return int(resp.split(b" ", 2)[1])

    def test_oversized_part_header_is_rejected(self):
        body = (b"--" + BND + b"\r\n" + b"X" * (300 * 1024))   # 始终没有 CRLFCRLF
        st, _h, _b = self._upload(body=body)
        self.assertEqual(st, 400)
        self.assertEqual(self.be.calls, [])

    def test_oversized_field_is_rejected(self):
        body = multipart({"hint": "x" * (2 * 1024 * 1024)})
        st, _h, _b = self._upload(body=body)
        self.assertEqual(st, 400)
        self.assertEqual(self.be.calls, [])

    def test_oversized_declared_length_is_413_without_reading_body(self):
        st, h, _b = self._send("POST", "/api/enqueue", body=b"",
                               ctype=f"multipart/form-data; boundary={BND.decode()}",
                               headers={"Content-Length": str(11 * 1024 ** 3)})
        self.assertEqual(st, 413)
        self.assertEqual(h.get("connection"), "close")     # 没读的 body 不能留在连接上
        self.assertEqual(self.be.calls, [])

    def test_bad_content_type_keeps_keepalive_connection_usable(self):
        """类型不对的小请求：读完丢弃再回 400，同一条连接还能继续用。"""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", "/api/enqueue", body=b"not multipart",
                         headers={"Content-Type": "text/plain"})
            r = conn.getresponse()
            self.assertEqual(r.status, 400)
            r.read()
            conn.request("GET", "/health")                 # 残留 body 不能被当成新请求
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read())["status"], "ok")
        finally:
            conn.close()


class TestJsonBody(_ServerCase):
    def _post(self, raw, ctype="application/json", **kw):
        return self._send("POST", "/api/settings", raw, ctype=ctype, **kw)

    def test_bad_json_is_400_not_silent_success(self):
        st, _h, body = self._post(b"{not json")
        self.assertEqual(st, 400)
        self.assertIn("bad request", body.decode())
        self.assertEqual(self.be.calls, [])     # 旧实现：回 {} → 当空 patch「成功」

    def test_non_object_top_level_is_400(self):
        for raw in (b"[1, 2]", b'"x"', b"null", b"3"):
            st, _h, _b = self._post(raw)
            self.assertEqual(st, 400, raw)     # 旧实现：.get() 抛 AttributeError → 500
        self.assertEqual(self.be.calls, [])

    def test_negative_content_length_is_400_not_hang(self):
        st, _h, _b = self._send("POST", "/api/settings", body=b"",
                                ctype="application/json",
                                headers={"Content-Length": "-1"})
        self.assertEqual(st, 400)               # 旧实现：read(-1) 等到 EOF 才返回
        self.assertEqual(self.be.calls, [])

    def test_garbage_content_length_is_400(self):
        st, _h, _b = self._send("POST", "/api/settings", body=b"",
                                ctype="application/json",
                                headers={"Content-Length": "abc"})
        self.assertEqual(st, 400)

    def test_oversized_json_is_400_and_closes(self):
        st, h, _b = self._send("POST", "/api/settings", body=b"",
                               ctype="application/json",
                               headers={"Content-Length": str(2 * 1024 * 1024)})
        self.assertEqual(st, 400)
        self.assertEqual(h.get("connection"), "close")

    def test_unknown_post_api_closes_connection(self):
        st, h, _b = self._send("POST", "/api/nope", b'{"a": 1}', ctype="application/json")
        self.assertEqual(st, 404)
        self.assertEqual(h.get("connection"), "close")     # body 未读 → 不能复用连接


class TestLoadEndpoint(_ServerCase):
    """POST /api/load：请求体现在会被读掉（此前原样留在连接上）；「仅此一次」只认真正的布尔。"""

    def test_allow_unverified_once_requires_real_boolean(self):
        for raw, want in ((b'{"allowUnverifiedOnce": true}', True),
                          (b'{"allowUnverifiedOnce": "yes"}', False),
                          (b'{"allowUnverifiedOnce": 1}', False),
                          (b"{}", False)):
            self.be.calls.clear()
            st, _h, _body = self._send("POST", "/api/load", raw, ctype="application/json")
            self.assertEqual(st, 200, raw)
            self.assertEqual(self.be.calls, [("load", want)], raw)

    def test_empty_body_ok_and_connection_stays_usable(self):
        st, _h, _b = self._send("POST", "/api/load", b"", ctype="application/json")
        self.assertEqual(st, 200)
        self.assertEqual(self.be.calls, [("load", False)])
        # 同一条 keep-alive 连接上紧接着的下一个请求不受残留请求体影响
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", "/api/load", body=b"{}",
                         headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 200)
            conn.request("GET", "/api/status")
            r = conn.getresponse()
            data = r.read()
            self.assertEqual(r.status, 200, data)
        finally:
            conn.close()


class TestErrorHandling(_ServerCase):
    def test_get_exception_becomes_structured_500(self):
        self.be.fail_status = True
        st, _h, body = self._send("GET", "/api/status")
        self.assertEqual(st, 500)               # 旧实现：异常逃逸，连接直接断
        self.assertIn("status exploded", json.loads(body)["error"]["message"])
        # 之后的请求照常
        self.be.fail_status = False
        self.assertEqual(self._send("GET", "/api/status")[0], 200)


class TestCustomModelRoutes(_ServerCase):
    """自选外部 GGUF（issue #12）：/api/custom-model 三参数透传；/api/browse-file 的 kind 透传。"""

    def _post_json(self, path, obj):
        return self._send("POST", path, json.dumps(obj).encode("utf-8"),
                          ctype="application/json")

    def test_custom_model_passes_three_fields(self):
        body = {"model": "D:/m/x.gguf", "backend": "qwen3-1.7b", "aligner": "off"}
        st, _h, raw = self._post_json("/api/custom-model", body)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw), {"ok": True, "echo": ["D:/m/x.gguf", "qwen3-1.7b", "off"]})
        self.assertEqual(self.be.calls, [("custom_model", "D:/m/x.gguf", "qwen3-1.7b", "off")])
        # 缺省：backend → auto、aligner → ""（None 也归一，不让 None 流进后端）
        self.be.calls.clear()
        st, _h, _raw = self._post_json("/api/custom-model", {"model": "D:/m/y.gguf"})
        self.assertEqual(st, 200)
        self.assertEqual(self.be.calls, [("custom_model", "D:/m/y.gguf", "auto", "")])

    def test_browse_file_kind_is_forwarded(self):
        st, _h, raw = self._post_json("/api/browse-file", {"start": "D:/m", "kind": "gguf"})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["kind"], "gguf")
        self.assertEqual(self.be.calls[-1], ("browse_file", "D:/m", "选择文件", "gguf"))
        # 不给 kind → 沿用旧的 exe 过滤（FFmpeg 路径选择）
        self._post_json("/api/browse-file", {})
        self.assertEqual(self.be.calls[-1], ("browse_file", "", "选择文件", "exe"))


class TestRange(_ServerCase):
    DATA = bytes(range(10))

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        f = tempfile.NamedTemporaryFile(prefix="stt_range_", suffix=".wav", delete=False)
        f.write(cls.DATA)
        f.close()
        cls.be.audio = f.name
        cls._audio = f.name

    @classmethod
    def tearDownClass(cls):
        # 先停服务再删临时文件。Windows 上文件被读着时（处理线程刚发完最后一次
        # 响应、还没走出 with open()）unlink 报 WinError 32——紧跟着最后一个用例
        # 就清理，机器一忙这个窗口就撞得上（单跑本类 150 次复现 4 次，还残留文件）。
        super().tearDownClass()
        _remove_when_free(cls._audio)

    def _get(self, rng=None):
        h = {"Range": rng} if rng else {}
        return self._send("GET", "/api/queue-audio?id=j", headers=h)

    def test_full(self):
        st, h, body = self._get()
        self.assertEqual((st, body), (200, self.DATA))
        self.assertEqual(h.get("accept-ranges"), "bytes")

    def test_open_and_closed_ranges(self):
        self.assertEqual(self._get("bytes=2-4")[0::2], (206, self.DATA[2:5]))
        st, h, _b = self._get("bytes=6-")
        self.assertEqual((st, h.get("content-range")), (206, "bytes 6-9/10"))

    def test_suffix_range_means_last_n_bytes(self):
        """bytes=-3 = 最后 3 字节。旧解析当成「开头 4 字节」。"""
        st, h, body = self._get("bytes=-3")
        self.assertEqual((st, body), (206, self.DATA[-3:]))
        self.assertEqual(h.get("content-range"), "bytes 7-9/10")
        st, _h, body = self._get("bytes=-100")           # N 大于文件 → 整个文件
        self.assertEqual((st, body), (206, self.DATA))

    def test_out_of_range_is_416(self):
        st, h, body = self._get("bytes=100-")
        self.assertEqual(st, 416)                        # 旧做法：钳成 1 字节的 206
        self.assertEqual(h.get("content-range"), "bytes */10")
        self.assertEqual(body, b"")

    def test_malformed_range_ignored(self):
        for rng in ("bytes=abc", "bytes=", "bytes=-", "bytes=-5-", "chunk=1-2"):
            st, _h, body = self._get(rng)
            self.assertEqual((st, body), (200, self.DATA), rng)


class TestShutdown(unittest.TestCase):
    """/api/shutdown：OK 要完整送达；收尾顺序固定（队列 → HTTP → 回调）；
    登记的回调（app_webview 清 instance.json）一定被调用。

    收尾最后一步是真的 os._exit，会把测试进程一起带走——线程内一律换成记录器；
    真退出另起子进程验证。
    """

    def setUp(self):
        self.be = StubBackend()
        self.be.close_queue = lambda: self.be.calls.append(("close_queue",))
        srv = ws.WebViewServer.__new__(ws.WebViewServer)
        srv.host, srv.hub, srv.backend = "127.0.0.1", ws._EventHub(), self.be
        srv._httpd = srv._thread = None
        srv._want_port = srv.port = 0
        srv.start()
        self.srv = srv

    def tearDown(self):
        self.srv.stop()

    def _send(self, body=b"{}"):
        # Connection: close = urllib／curl 这类客户端的默认写法：响应一读完
        # handler 就关连接。旧实现请求体没读完，这一关在 Windows 上是 RST，
        # 响应被截成「只有头」（IncompleteRead）。
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.port, timeout=10)
        try:
            ctype = "application/json" if body else None
            conn.request("POST", "/api/shutdown", body=body,
                         headers={"Content-Type": ctype} if ctype else {})
            r = conn.getresponse()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
        finally:
            conn.close()

    def _shutdown_with_fake_exit(self):
        """发 shutdown，等收尾线程跑完（os._exit 已被换成记录器）。"""
        calls = []
        with mock.patch.object(os, "_exit", side_effect=calls.append):
            sent = self._send()
            deadline = time.monotonic() + 5
            while not calls and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(calls, [0], "收尾必须走到 os._exit(0)")
        return sent

    def test_ok_response_is_delivered_and_connection_closes(self):
        st, h, body = self._shutdown_with_fake_exit()
        self.assertEqual((st, body), (200, b'{"ok": true}'))
        self.assertEqual(h.get("connection"), "close")
        self.assertEqual(h.get("content-length"), str(len(body)))

    def test_teardown_order_is_queue_then_http_then_callback(self):
        seen = []
        self.srv.set_shutdown_callback(
            lambda: seen.append(("callback", self.srv._httpd is None)))
        self._shutdown_with_fake_exit()
        self.assertEqual(self.be.calls, [("close_queue",)])
        self.assertEqual(seen, [("callback", True)])    # 回调时端口已经释放

    def test_exits_even_without_callback(self):
        self._shutdown_with_fake_exit()
        self.assertIsNone(self.srv._httpd)

    def test_failing_callback_does_not_block_exit(self):
        def boom():
            raise RuntimeError("clear_state exploded")
        self.srv.set_shutdown_callback(boom)
        self._shutdown_with_fake_exit()

    def test_real_exit_is_zero_and_response_survives_it(self):
        """子进程里走真实 os._exit：响应在读到进程退出码之前读完，回调落过盘。"""
        child = r'''
import sys, threading, types
sys.path.insert(0, sys.argv[1])                  # 项目根
import webview_server as ws
srv = ws.WebViewServer.__new__(ws.WebViewServer)
srv.host, srv.hub, srv.backend = "127.0.0.1", ws._EventHub(), types.SimpleNamespace(
    close_queue=lambda: None)
srv._httpd = srv._thread = None
srv._want_port = srv.port = 0
port = srv.start()
def cb():
    open(sys.argv[2], "w", encoding="utf-8").write("httpd_stopped=%s" % (srv._httpd is None))
srv.set_shutdown_callback(cb)
open(sys.argv[3], "w").write(str(port))
threading.Event().wait()
'''
        root = str(Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory(prefix="stt_shutdown_") as d:
            marker, portfile = Path(d) / "marker", Path(d) / "port"
            env = dict(os.environ, STTMINITOOL_BASE_DIR=str(Path(d) / "base"),
                       STTMINITOOL_STATE_DIR=str(Path(d) / "state"))
            p = subprocess.Popen([sys.executable, "-c", child, root, str(marker), str(portfile)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    text = portfile.read_text().strip() if portfile.exists() else ""
                    if text.isdigit():
                        break
                    time.sleep(0.05)
                self.assertTrue(text.isdigit(), "子进程 60 秒内没起来")
                conn = http.client.HTTPConnection("127.0.0.1", int(text), timeout=10)
                try:
                    conn.request("POST", "/api/shutdown", body=b"{}",
                                 headers={"Content-Type": "application/json",
                                          "Connection": "close"})
                    r = conn.getresponse()
                    status, body = r.status, r.read()
                finally:
                    conn.close()
                _out, err = p.communicate(timeout=60)
            finally:
                if p.poll() is None:
                    p.kill()
                    p.communicate()
            self.assertEqual(p.returncode, 0, err)
            self.assertEqual((status, body), (200, b'{"ok": true}'))
            self.assertEqual(marker.read_text(encoding="utf-8"), "httpd_stopped=True")


class TestEventHub(unittest.TestCase):
    def test_queue_is_bounded_and_keeps_newest(self):
        hub = ws._EventHub()
        q = hub.subscribe()
        for i in range(1000):
            hub.publish("progress", {"pct": i})
        self.assertLessEqual(q.qsize(), ws._SSE_QUEUE_MAX)
        last = None
        while not q.empty():
            last = q.get_nowait()
        self.assertEqual(last["payload"]["pct"], 999)    # 最新事件一定在队尾
        self.assertEqual(hub._dropped, 1000 - ws._SSE_QUEUE_MAX)

    def test_unsubscribed_or_idle_subscriber_never_accumulates(self):
        hub = ws._EventHub()
        q = hub.subscribe()
        hub.unsubscribe(q)
        for i in range(5000):
            hub.publish("progress", {"pct": i})
        self.assertEqual(hub._dropped, 0)
        self.assertEqual(q.qsize(), 0)

    def test_slow_subscriber_does_not_starve_fast_one(self):
        hub = ws._EventHub()
        slow, fast = hub.subscribe(), hub.subscribe()
        for i in range(300):
            hub.publish("progress", {"pct": i})
            if not fast.empty():                      # 模拟一直在读的订阅者
                fast.get_nowait()
        self.assertEqual(fast.qsize(), 0)             # 正常读取的订阅者一条不丢
        self.assertEqual(hub._dropped, 300 - ws._SSE_QUEUE_MAX)   # 丢的全是慢的那条
        self.assertEqual(slow.qsize(), ws._SSE_QUEUE_MAX)
        newest = None
        while not slow.empty():
            newest = slow.get_nowait()
        self.assertEqual(newest["payload"]["pct"], 299)


if __name__ == "__main__":
    unittest.main()
