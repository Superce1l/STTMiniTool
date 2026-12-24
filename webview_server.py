"""webview_server.py — 桌面 WebView 的本机 HTTP 服务器（纯标准库）

把 webview/ 静态前端与 /api/* 业务端点以同一个 stdlib HTTP 服务器提供，
并以 SSE（/api/events）把进度/状态主动推给前端。设计取向与 Eel /
flaskwebgui 相同（本机 server + 浏览器渲染），但零第三方相依，方便
PyInstaller 打包。

安全：只绑 127.0.0.1（loopback），外部连不到、且不触发防火墙提示，
故桌面用途免密钥。/api/* 与 /health 另校验 Host / Origin（防 DNS rebinding
与跨站 POST，见 _check_host）；静态文件不做 Host 校验（无副作用、无敏感内容）。

路由（节选，完整列表见 _Handler.do_GET / do_POST）：
  GET  /                      → webview/index.html
  GET  /css/* /js/* …         → webview/ 静态档
  GET  /health                → {"status","model_ready"}
  GET  /api/status            → 后端状态
  GET  /api/settings          → 设置；POST 改设置（json patch）
  GET  /api/devices           → 设备 + 诊断
  POST /api/backend           → {index} 切换推理核心
  POST /api/transcribe        → multipart 上传并同步转录（录音分段）
  POST /api/enqueue           → multipart 上传并入队（文件转录，立即返回 job_id）
  GET  /api/events            → SSE：data: {"event","payload"} 进度/状态推送
  GET  /api/window            → 自绘标题栏：{native, maximized}（页面据此显示窗口按钮）
  POST /api/window            → 自绘标题栏：{action: drag-start|move|minimize|toggle-max|close}
"""
from __future__ import annotations

import json
import queue
import select
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from webview_backend import WebBackend


def resolve_web_dir() -> Path:
    """前端资产目录：源码用项目 webview/；PyInstaller 冻结时用 _MEIPASS。

    冻结时刻意放在 `webview_assets/`，避免与 pywebview 包本身的
    `webview/` 目录在 _internal/ 撞名混在一起（两者皆名为 webview）。
    """
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        for name in ("webview_assets", "webview"):     # 优先干净的 webview_assets
            d = base / name
            if (d / "index.html").is_file():
                return d
        return base / "webview_assets"
    return Path(__file__).resolve().parent / "webview"


WEB_DIR = resolve_web_dir()

# ── 请求体上限 ────────────────────────────────────────────────────────
# JSON 端点（settings/model/history…）的 patch 都是几 KB 级 → 1 MB 足够，
# 超限即拒（防手滑/恶意巨包在 json.loads 全量进内存）。
_MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
# 转录上传（multipart）是真实视频文件 → 上限放宽到 10 GB；超过即 413，
# 不再无上限接受 Content-Length（此前的流式落盘只防内存膨胀，不防灌盘）。
_MAX_UPLOAD_BYTES = 10 * 1024 ** 3
# multipart 的单个部件头 / 普通字段的内存上限。文件部件是流式落盘的，但部件头
# 与字段值此前只有「整个请求体 10GB」这一道上限：一个不带 CRLFCRLF 的「部件头」
# 能把等量内存吃进来（实测 200MB 请求体 → 约 400MB 内存峰值）。
_MAX_PART_HEADER_BYTES = 64 * 1024
_MAX_FIELD_BYTES = 1024 * 1024
# 每个 SSE 订阅者的待发队列上限：订阅者停止读取（窗口被挂起、写阻塞）时，
# 无界队列会随进度事件无限增长。
_SSE_QUEUE_MAX = 256


class _BadBody(Exception):
    """请求体不合法（JSON 解析失败 / 超上限 / 上传被截断）→ HTTP 400。

    旧实现把解析失败静默回 {}，POST /api/settings 传坏 JSON 会被当成
    空 patch「成功」——客户端永远不知道自己发错了什么。
    """


def _split_disposition(value: str) -> list[str]:
    """按分号拆 Content-Disposition，引号内的分号不算分隔符。"""
    parts, buf, quoted, esc = [], [], False, False
    for ch in value:
        if esc:
            buf.append(ch)
            esc = False
        elif quoted and ch == "\\":
            esc = True
        elif ch == '"':
            quoted = not quoted
            buf.append(ch)
        elif ch == ";" and not quoted:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _disp_param(token: str, key: str) -> str | None:
    """取 Content-Disposition 里 key= 的值。

    规范形式 filename="lec; part 1.mp4"：取引号内的原文（分号、空格都是文件名的
    一部分）。旧实现按分号硬切，这种文件名会被截成 "lec"。引号没配对好的畸形值
    （例如 filename="a?".wav"）退回旧行为——只剥首尾引号，不丢后面的内容。
    """
    k, sep, raw = token.partition("=")
    if not sep or k.strip().lower() != key:
        return None
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == '"' == raw[-1]:
        inner = raw[1:-1]
        # 引号内不能再有没转义的引号，否则是畸形值（见上），退回旧行为
        if '"' not in inner.replace('\\"', ""):
            return inner.replace('\\"', '"')
    return raw.strip('"')


def _parse_multipart_stream(rfile, boundary: bytes, out_dir: Path,
                            content_length: int, chunk_size: int = 1 << 20):
    """流式解析 multipart/form-data，文件部件直接落盘（不全量进内存）。

    旧实现 `rfile.read(Content-Length)` 把整个请求体（几 GB 的视频）读进
    bytes，解析时 split 再复制一份——内存峰值 ≥ 2 倍文件大小。这里逐块读
    （受限 content_length，绝不越过请求体边界），文件内容边扫边界边写盘，
    任何时刻内存里只有 ≤ chunk_size + 一个边界长度的数据。

    返回 (fields: dict[str,str], files: dict[str,(filename, Path)])。
    请求体在关闭边界之前结束（连接中途断开 / 根本没有关闭边界）→ 抛 _BadBody：
    此时落盘的文件是残缺的。不含边界的垃圾请求体仍返回已解析到的部分（空），
    由调用端校验 file 部件。
    """
    fields: dict[str, str] = {}
    files: dict[str, tuple] = {}
    marker = b"--" + boundary              # 起始边界（首个部件前）
    delim = b"\r\n" + marker               # 部件间分隔（含内容尾部的 \r\n）
    remaining = content_length

    def _read(n: int) -> bytes:
        nonlocal remaining
        if remaining <= 0:
            return b""
        n = min(n, remaining)
        data = rfile.read(n)
        remaining -= len(data)
        return data

    def _finish(closed: bool):
        # 提前收尾。旧实现把 EOF 当正常结束返回：浏览器上传中途断开（网络抖动 /
        # 标签页被挂起）时，写了前半段的文件被当成完整上传收下并送去转录，
        # 用户拿到一版「只到一半」的字幕，且毫无提示。
        if not closed and (remaining > 0 or files):
            raise _BadBody("上传未完成：连接在请求体传完之前断开")
        return fields, files

    buf = b""
    # ── 对齐到第一个边界（preamble 一般为空，但要容忍）────────────────
    keep = len(marker) - 1
    while True:
        i = buf.find(marker)
        if i >= 0:
            buf = buf[i + len(marker):]
            break
        if len(buf) > keep:
            buf = buf[-keep:]
        chunk = _read(chunk_size)
        if not chunk:
            return _finish(False)          # 无边界：空表单
        buf += chunk

    # ── 逐部件 ────────────────────────────────────────────────────
    while True:
        while len(buf) < 2:
            chunk = _read(chunk_size)
            if not chunk:
                return _finish(False)
            buf += chunk
        if buf[:2] == b"--":
            return _finish(True)           # 关闭边界 → 正常结束
        buf = buf[2:]                      # 吃掉部件前的 \r\n

        # 头部（部件头很小，等凑齐 \r\n\r\n 再解析）。设上限：没有 CRLFCRLF 的
        # 请求体会一直往 buf 里堆，直到整个请求体进内存。
        while b"\r\n\r\n" not in buf:
            if len(buf) > _MAX_PART_HEADER_BYTES:
                raise _BadBody("multipart 部件头过大")
            chunk = _read(chunk_size)
            if not chunk:
                return _finish(False)
            buf += chunk
        header_blob, _, buf = buf.partition(b"\r\n\r\n")
        name = filename = None
        for line in header_blob.decode("utf-8", errors="replace").split("\r\n"):
            key, _, val = line.partition(":")
            key, val = key.strip().lower(), val.strip()
            if key == "content-disposition":
                for tok in _split_disposition(val):
                    v = _disp_param(tok, "name")
                    if v is not None:
                        name = v
                    v = _disp_param(tok, "filename")
                    if v is not None:
                        filename = v
        if name is None:
            name = ""

        # 内容：直到下一个 \r\n--boundary。边界可能跨块 → 永远压住末尾
        # len(delim)-1 字节不写出，直到确认不是边界前缀。
        sink = None
        acc: bytearray | None = None
        if filename is not None:
            ext = "".join(c for c in Path(filename).suffix
                          if c.isalnum() or c == ".")[:16]
            dest = out_dir / f"part_{len(files)}_upload{ext or '.bin'}"
            sink = open(dest, "wb")
            files[name] = (filename, dest)
        else:
            acc = bytearray()

        def _emit(piece: bytes):
            if sink is not None:
                sink.write(piece)
            elif acc is not None:
                if len(acc) + len(piece) > _MAX_FIELD_BYTES:
                    raise _BadBody(f"表单字段过大：{name!r}")
                acc.extend(piece)

        keep = len(delim) - 1
        terminated = False
        search_from = 0
        try:
            while True:
                i = buf.find(delim, search_from)
                if i >= 0:
                    # 真边界后面必须是 \r\n（下一部件）或 --（关闭）；其余是
                    # 内容里恰好出现的「伪边界」，按内容处理、继续找下一个。
                    nxt = buf[i + len(delim): i + len(delim) + 2]
                    if len(nxt) < 2:
                        chunk = _read(chunk_size)
                        if chunk:
                            buf += chunk
                            continue
                    if nxt[:2] in (b"\r\n", b"--"):
                        _emit(buf[:i])
                        buf = buf[i + len(delim):]
                        terminated = True
                        break
                    search_from = i + 1
                    continue
                if len(buf) > keep:
                    _emit(buf[:-keep])
                    buf = buf[-keep:]
                    search_from = 0     # 前缀已写出，偏移全部左移
                chunk = _read(chunk_size)
                if not chunk:
                    _emit(buf)             # 流提前结束：剩余全按内容处理
                    buf = b""
                    terminated = True
                    break
                buf += chunk
        finally:
            if sink is not None:
                sink.close()
        if acc is not None:
            fields[name] = bytes(acc).decode("utf-8", errors="replace")


def _client_disconnected(conn) -> bool:
    """非阻塞探测 HTTP 客户端连接是否已断开（对端关闭 → 可读且 recv 返回 b""）。

    转录是分钟级请求：浏览器侧 abort（超时／关标签页／关窗）后连接就断了，但
    服务端线程仍阻塞在 backend.transcribe 里。调用方据此取消「已无人接收结果」
    的转录，避免继续白烧 GPU（反馈 #4/#5）。读到的若不是 EOF（keep-alive 上
    恰好有后续请求数据）则视为仍在线。
    """
    try:
        r, _, _ = select.select([conn], [], [], 0)
        if not r:
            return False
        return conn.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True             # 连接已被重置／关闭
    except Exception:
        return False


_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class _EventHub:
    """SSE 广播：每个连接一个有界 Queue，publish() 推给全部订阅者。"""

    def __init__(self):
        self._subs: set[queue.Queue] = set()
        self._lock = threading.Lock()
        self._dropped = 0        # 队列满被丢弃的事件计数（节流告警用）

    def subscribe(self) -> queue.Queue:
        # 有界：订阅者停止读取（窗口最小化后被节流、写阻塞）时，无界队列会随
        # 进度事件无限增长——每条事件都带着完整 payload 常驻内存。
        q: queue.Queue = queue.Queue(maxsize=_SSE_QUEUE_MAX)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        with self._lock:
            self._subs.discard(q)

    def count(self) -> int:
        """当前 SSE 订阅者数量（「页面是否还连着」的判据）。"""
        with self._lock:
            return len(self._subs)

    def publish(self, event: str, payload: dict):
        msg = {"event": event, "payload": payload}
        with self._lock:
            subs = list(self._subs)
        dropped = 0
        for q in subs:
            try:
                q.put_nowait(msg)
                continue
            except queue.Full:
                pass
            except Exception:            # 队列已被 GC / 关闭：当作该订阅者收不到
                dropped += 1
                continue
            # 队列满：丢最旧的一条腾位置，新事件照发。旧实现的 maxsize=0 让
            # 这段丢弃逻辑永远不会触发；而若在满时丢「新的」，被丢的偏偏是
            # 订阅者恢复读取前最后到达的状态事件（任务完成/失败）——前端就停在
            # 过期状态。丢旧的只影响进度观感，快照类事件随后仍会补上。
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass
            dropped += 1
        if dropped:
            with self._lock:
                self._dropped += dropped
                total = self._dropped
            # 不逐条刷日志（进度事件每秒多条）；首次丢弃与每累计 200 条留痕一次。
            prev = total - dropped
            if prev == 0 or prev // 200 != total // 200:
                from applog import log_warn
                log_warn(f"SSE 订阅者队列已满，丢弃了最旧的事件（本次 {dropped} 条，"
                         f"累计 {total} 条，订阅者 {len(subs)} 个，"
                         f"事件 {event}）——前端可能错过进度，重连后自动补状态。")


class WebViewServer:
    """本机前端服务器。持有 WebBackend + EventHub。"""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.host = host
        self.hub = _EventHub()
        self.backend = WebBackend(on_event=self.hub.publish)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._want_port = port
        self.port = port
        self._on_shutdown = None        # set_shutdown_callback 登记；见 shutdown_now

    def start(self):
        if self._httpd:
            return
        server = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):    # 静音默认存取日志
                pass

            # ── 回应辅助 ──────────────────────────────────────
            def _json(self, obj, code=200):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                force_close = getattr(self, "_force_close", False)
                if force_close:
                    self.send_header("Connection", "close")   # 同时置 close_connection
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass             # 客户端已断开：没有可回应的对象
                finally:
                    if force_close:
                        self._lingering_close()

            def _lingering_close(self, drain_secs: float = 3.0):
                """响应发完后的收尾：先关写端（把响应送出去），再把客户端还在往里
                灌的请求体读掉，最后才 close。

                带未读数据直接 close，Windows 上发的是 RST 而不是 FIN：客户端可能
                连已经写出的错误响应都没读到，只看到「连接被中止」（WinError 10053）
                ——超限上传拿到的就是网络错误而不是「文件过大」提示。
                """
                conn = self.connection
                deadline = time.monotonic() + drain_secs
                drained = 0
                try:
                    conn.shutdown(socket.SHUT_WR)
                    conn.settimeout(drain_secs)
                    while time.monotonic() < deadline and drained < (64 << 20):
                        chunk = conn.recv(65536)
                        if not chunk:
                            return               # 对端关了：接收缓冲已空，close 发 FIN
                        drained += len(chunk)
                except OSError:
                    pass

            def _err(self, code, msg, *, close=False):
                # 请求体没读完就回错误时必须关连接：keep-alive 下残留的 body 会被
                # 当成下一个请求解析成垃圾 → 400 → RST，客户端可能连这条错误
                # 响应都没读到就报「网络错误」。403（Host/Origin 校验，body 未读）
                # 与 413（超限拒收）固定关；其余由调用端按需传 close=True。
                if close or code in (403, 413):
                    self._force_close = True
                self._json({"error": {"message": msg}}, code)

            def _reject_upload(self, code, msg, n=None):
                """上传端点的早退（类型不对 / 超限）：请求体还没读。

                小请求体读完丢掉再回错误，客户端能正常收到错误 JSON；大的不替
                客户端白读，直接关连接。n=None 时自行取 Content-Length。
                """
                if n is None:
                    try:
                        n = int(self.headers.get("Content-Length") or 0)
                    except ValueError:
                        n = -1
                if 0 < n <= _MAX_JSON_BODY_BYTES:
                    try:
                        self.rfile.read(n)
                    except OSError:
                        pass
                else:
                    self._force_close = True
                return self._err(code, msg)

            def _read_json_body(self) -> dict:
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    raise _BadBody("bad Content-Length") from None
                if n < 0:                 # 负数：rfile.read(-1) 会读到 EOF → 卡死
                    raise _BadBody("bad Content-Length")
                if n == 0:
                    return {}
                if n > _MAX_JSON_BODY_BYTES:
                    raise _BadBody("json body too large")
                try:
                    obj = json.loads(self.rfile.read(n).decode("utf-8"))
                except Exception as e:
                    raise _BadBody(f"bad json: {type(e).__name__}") from None
                # 顶层不是对象 → 下面的 .get() 抛 AttributeError → 500；
                # 坏请求该是 400
                if not isinstance(obj, dict):
                    raise _BadBody("json body must be an object")
                return obj

            # ── DNS rebinding / CSRF 防护 ─────────────────────
            #   恶意网站可能用 DNS rebinding 把网域指向 127.0.0.1，或跨站
            #   POST 到本机 /api（端点有副作用）。要求 Host/Origin 必须是
            #   本机回环位址 —— Edge --app 加载的就是 127.0.0.1:port，会通过。
            def _check_host(self) -> bool:
                allowed = {f"127.0.0.1:{server.port}", f"localhost:{server.port}"}
                if self.headers.get("Host", "") not in allowed:
                    self._err(403, "bad host")
                    return False
                origin = self.headers.get("Origin")
                if origin and origin not in {f"http://{a}" for a in allowed}:
                    self._err(403, "bad origin")
                    return False
                return True

            # ── GET ───────────────────────────────────────────
            def do_GET(self):
                # 与 do_POST 一致兜底：此前任何异常（读文件失败、后端抛错）都直接
                # 逃逸出 handler——前端只看到连接被断，拿不到结构化错误。
                try:
                    return self._do_GET()
                except Exception as e:
                    try:
                        return self._err(500, str(e))
                    except OSError:
                        return             # 客户端已断开，错误响应也发不出去

            def _do_GET(self):
                path = urlparse(self.path).path
                if (path.startswith("/api/") or path == "/health") and not self._check_host():
                    return
                if path == "/health":
                    b = server.backend
                    return self._json({"status": "ok",
                                       "model_ready": bool(getattr(b.engine, "ready", False))})
                if path == "/api/status":
                    return self._json(server.backend.get_status())
                if path == "/api/settings":
                    return self._json(server.backend.get_settings())
                if path == "/api/devices":
                    return self._json(server.backend.list_devices())
                if path == "/api/accel":          # 硬件检测 + CrispASR 加速版本清单
                    return self._json(server.backend.get_accel())
                if path == "/api/model-options":
                    return self._json(server.backend.get_model_options())
                if path == "/api/languages":
                    return self._json(server.backend.get_languages())
                if path == "/api/health-check":
                    return self._json(server.backend.health_check())
                if path == "/api/history":
                    return self._json(server.backend.list_history())
                if path == "/api/window":         # 自绘标题栏：是不是原生窗口 / 是否最大化
                    return self._json(server.backend.window_info())
                if path == "/api/queue":          # 批量转录队列快照
                    return self._json(server.backend.queue_status())
                if path == "/api/queue-result":   # 队列任务结果（内存/归档）
                    qs = parse_qs(urlparse(self.path).query)
                    jid = (qs.get("id") or [""])[0]
                    res = server.backend.queue_result(jid)
                    if res is None:
                        return self._err(404, "结果不存在或已过期")
                    return self._json(res)
                if path == "/api/queue-audio":    # 任务输入音轨（刷新/重启后回放）
                    qs = parse_qs(urlparse(self.path).query)
                    jid = (qs.get("id") or [""])[0]
                    p = server.backend.queue_audio_path(jid)
                    if not p or not Path(p).is_file():
                        return self._err(404, "音轨不存在或已清理")
                    return self._send_media(Path(p))
                if path == "/api/events":
                    return self._sse()
                if path.startswith("/api/"):
                    return self._err(404, "unknown api")
                return self._static(path)

            # ── POST ──────────────────────────────────────────
            def do_POST(self):
                path = urlparse(self.path).path
                if not self._check_host():        # 所有 POST 皆为 /api，一律验证
                    return
                try:
                    if path == "/api/settings":
                        return self._json(server.backend.set_settings(self._read_json_body()))
                    if path == "/api/backend":
                        return self._json(server.backend.set_backend(
                            self._read_json_body().get("index")))
                    if path == "/api/model":
                        body = self._read_json_body()
                        return self._json(server.backend.set_model(
                            body.get("core"), body.get("model")))
                    if path == "/api/custom-model":   # 自选外部 GGUF（issue #12）：主模型/架构/对齐器
                        body = self._read_json_body()
                        return self._json(server.backend.set_custom_model(
                            str(body.get("model", "")), str(body.get("backend", "auto") or "auto"),
                            str(body.get("aligner", "") or "")))
                    if path == "/api/accel":         # 选定加速版本（下次加载时下载）
                        return self._json(server.backend.set_accel(
                            self._read_json_body().get("variant")))
                    if path == "/api/load":           # 首次选定模型 → 就地下载并加载
                        # allowUnverifiedOnce：加载因「证书不受信任」失败后，使用者
                        # 在横幅上选了「仅此一次」。只认真正的布尔（字符串不算）。
                        body = self._read_json_body()
                        return self._json(server.backend.request_load(
                            allow_unverified_once=(body.get("allowUnverifiedOnce") is True)))
                    if path == "/api/browse-folder":  # 原生「选择文件夹」对话框
                        body = self._read_json_body()
                        return self._json(server.backend.browse_folder(
                            body.get("start", ""), body.get("title", "选择文件夹")))
                    if path == "/api/browse-file":    # 原生「选择文件」对话框（kind：exe / gguf）
                        body = self._read_json_body()
                        return self._json(server.backend.browse_file(
                            body.get("start", ""), body.get("title", "选择文件"),
                            str(body.get("kind", "exe") or "exe")))
                    if path == "/api/transcribe":
                        return self._transcribe()
                    if path == "/api/cancel":
                        return self._json({"ok": server.backend.cancel()})
                    if path == "/api/queue-cancel":   # 取消队列中的指定任务
                        body = self._read_json_body()
                        return self._json({"ok": server.backend.cancel_job(
                            str(body.get("id", "")))})
                    if path == "/api/enqueue":        # 上传并排队（立即返回 job_id）
                        return self._enqueue()
                    if path == "/api/queue-clear":    # 清空已结束的列表项
                        return self._json(server.backend.queue_clear_finished())
                    if path == "/api/queue-retry":    # 失败/取消任务重新排队
                        body = self._read_json_body()
                        return self._json(server.backend.queue_retry(
                            str(body.get("id", ""))))
                    if path == "/api/queue-reorder":  # 拖动排序（仅排队中）
                        body = self._read_json_body()
                        return self._json(server.backend.queue_reorder(
                            str(body.get("id", "")),
                            str(body.get("before", "")) or None))
                    if path == "/api/queue-pause":    # 暂停队列（刷新/断连）
                        return self._json({"ok": server.backend.queue_pause(),
                                           "queue": server.backend.queue_status()})
                    if path == "/api/queue-resume":   # 继续队列
                        r = server.backend.queue_resume()
                        r["queue"] = server.backend.queue_status()
                        return self._json(r)
                    if path == "/api/record-state":   # 录音开始/结束 → 后端同步（关窗确认用）
                        body = self._read_json_body()
                        server.backend.set_recording(bool(body.get("on")))
                        return self._json({"ok": True})
                    if path == "/api/shutdown":       # 用户确认关闭 → 立即结束进程
                        return self._shutdown()
                    if path == "/api/window":         # 自绘标题栏：拖动 / 最小化 / 最大化 / 关闭
                        if self.client_address[0] not in ("127.0.0.1", "::1"):
                            return self._err(403, "local only", close=True)   # body 未读
                        return self._json(server.backend.window_action(self._read_json_body()))
                    if path == "/api/open-output":
                        return self._json({"ok": server.backend.open_output_dir()})
                    if path == "/api/check-update":
                        return self._json(server.backend.check_update())
                    if path == "/api/history-load":
                        body = self._read_json_body()
                        return self._json(server.backend.load_history(
                            body.get("name", "")))
                    if path == "/api/history-delete":
                        body = self._read_json_body()
                        return self._json(server.backend.delete_history(
                            body.get("name", "")))
                    return self._err(404, "unknown api", close=True)   # body 未读
                except _BadBody as e:
                    return self._err(400, f"bad request：{e}", close=True)
                except Exception as e:
                    # 一律关连接：异常可能发生在请求体读到一半的时候，剩下的字节
                    # 留在连接上会被当成下一个请求
                    try:
                        return self._err(500, str(e), close=True)
                    except OSError:
                        return             # 客户端已断开（多半是它发起的任务刚被取消）

            # ── 用户已确认关闭：回个 OK，随后停队列、停 server、结束进程
            #    （收尾在 WebViewServer.shutdown_now）。
            def _shutdown(self):
                # 请求体读完丢掉再回应：带着未读数据关连接，Windows 发的是 RST
                # 而不是 FIN，客户端连这个 OK 都读不全（实测 IncompleteRead；
                # 见 _lingering_close）。body 没有内容，不解析。
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = -1
                if 0 < n <= _MAX_JSON_BODY_BYTES:
                    try:
                        self.rfile.read(n)
                    except OSError:
                        pass
                # 不走 _json：头与体合成一次写出并立刻半关写端——响应在收尾线程
                # 启动前就已完整交给系统，不赌「进程退出前第二个小包已经发出」。
                body = json.dumps({"ok": True}).encode("utf-8")
                head = ("HTTP/1.1 200 OK\r\n"
                        "Content-Type: application/json; charset=utf-8\r\n"
                        f"Content-Length: {len(body)}\r\n"
                        "Connection: close\r\n\r\n").encode("latin-1")
                self.close_connection = True
                try:
                    self.wfile.write(head + body)
                    self.connection.shutdown(socket.SHUT_WR)
                except OSError:
                    pass             # 客户端已断开：没有可回应的对象
                import threading as _t
                _t.Thread(target=server.shutdown_now, daemon=True).start()
                return None

            # ── 静态档 ────────────────────────────────────────
            def _static(self, path):
                if path in ("", "/"):
                    path = "/index.html"
                target = (WEB_DIR / path.lstrip("/")).resolve()
                # 防目录穿越：必须仍在 WEB_DIR 内
                if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
                    return self._err(403, "forbidden")
                if not target.is_file():
                    return self._err(404, "not found")
                data = target.read_bytes()
                ctype = _CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(data)

            # ── 音轨回放（支持 Range：<audio> 拖动进度条要 206）──────────
            def _send_media(self, target: Path):
                import mimetypes
                size = target.stat().st_size
                ctype = (mimetypes.guess_type(target.name)[0]
                         or _CONTENT_TYPES.get(target.suffix.lower())
                         or "application/octet-stream")
                start, end, status = 0, size - 1, 200
                rng = self.headers.get("Range", "")
                if rng.startswith("bytes=") and size > 0:     # 空文件无合法区间
                    try:
                        a, _, b = rng[6:].partition("-")
                        if a:
                            start = int(a)
                            end = int(b) if b else size - 1
                        elif b:
                            # 后缀形式 bytes=-N = 最后 N 字节。旧解析当成
                            # 「开头 N+1 字节」，拖到接近末尾时回的是开头一段。
                            start, end = max(0, size - int(b)), size - 1
                        else:
                            raise ValueError("empty range")
                        if start < 0 or start >= size:
                            # 区间落在文件之外 → 416（RFC 9110 §14.2）。旧做法
                            # 钳到最后一字节并回 206，客户端会把 1 字节当成
                            # 整个请求区间，解码出一段噪音。
                            self.send_response(416)
                            self.send_header("Content-Range", f"bytes */{size}")
                            self.send_header("Content-Length", "0")
                            self.end_headers()
                            return
                        end = max(start, min(end, size - 1))
                        status = 206
                    except ValueError:
                        start, end, status = 0, size - 1, 200   # 语法不对 → 忽略 Range
                length = end - start + 1
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-cache")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                with open(target, "rb") as f:
                    f.seek(start)
                    remain = length
                    while remain > 0:
                        chunk = f.read(min(262144, remain))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except OSError:
                            return         # 客户端中途断开（含 Windows 的 10053）
                        remain -= len(chunk)

            # ── SSE 进度/状态流式 ─────────────────────────────
            def _sse(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = server.hub.subscribe()
                # 连上时先补一次目前状态，避免错过加载完成事件
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    init = {"event": "status",
                            "payload": {"modelReady": bool(getattr(server.backend.engine, "ready", False))}}
                    self.wfile.write(f"data: {json.dumps(init, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15)
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")     # 心跳，维持连接
                            self.wfile.flush()
                            continue
                        self.wfile.write(f"data: {json.dumps(msg, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    server.hub.unsubscribe(q)
                    # 页面断开（刷新/关标签）→ 暂停队列：运行中的转 paused、
                    # 排队的保留（「刷新/断连=暂停」的拍板语义；关窗走 /api/shutdown，
                    # 磁盘上的暂存与归档同样保留，下次启动恢复）。
                    # 只有「最后一个页面连接」断开才算页面走了——否则多开一个
                    # 标签页/调试端口连一下再关，就会把正在跑的任务误暂停。
                    if server.hub.count() == 0:
                        server.backend.queue_on_client_gone()

            # ── 上传并排队（multipart → job spool，立即返回 job_id）──────
            #   与 /api/transcribe 的区别：请求不必等转录完成（几分钟级），
            #   因此也不会因「前端请求超时/断开」而误杀任务；文件搬进
            #   queue-spool/<job_id>/ 由 worker 异步读取，任务终态即清理。
            def _enqueue(self):
                ctype = self.headers.get("Content-Type", "")
                if "multipart/form-data" not in ctype or "boundary=" not in ctype:
                    return self._reject_upload(400, "需以 multipart/form-data 上传 file")
                boundary = ctype.split("boundary=", 1)[1].strip().strip('"').encode()
                try:
                    n = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    return self._reject_upload(400, "缺少 Content-Length")
                if n <= 0:
                    return self._reject_upload(400, "请求体为空")
                if n > _MAX_UPLOAD_BYTES:
                    return self._reject_upload(
                        413, f"文件过大：上限 {_MAX_UPLOAD_BYTES // (1024 ** 3)} GB", n)

                tmp_dir = Path(tempfile.mkdtemp(prefix="asr_enq_"))
                try:
                    fields, files = _parse_multipart_stream(
                        self.rfile, boundary, tmp_dir, n)
                    if "file" not in files:
                        return self._err(400, "缺少 file 部件")
                    filename, in_path = files["file"]
                    if not in_path.is_file() or in_path.stat().st_size == 0:
                        return self._err(400, "file 内容为空")
                    try:
                        jid = server.backend.enqueue_from_upload(in_path, filename, fields)
                    except RuntimeError as e:      # 队列已满 / 已关闭
                        return self._err(429, str(e))
                    except Exception as e:
                        from applog import log_error
                        log_error(f"入队失败：{filename}", exc=e)
                        head = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
                        return self._err(500, head)
                    return self._json({"ok": True, "jobId": jid,
                                       "queue": server.backend.queue_status()})
                finally:
                    import shutil
                    shutil.rmtree(tmp_dir, ignore_errors=True)

            # ── 转录（multipart 上传，流式落盘）────────────────
            def _transcribe(self):
                ctype = self.headers.get("Content-Type", "")
                if "multipart/form-data" not in ctype or "boundary=" not in ctype:
                    return self._reject_upload(400, "需以 multipart/form-data 上传 file")
                boundary = ctype.split("boundary=", 1)[1].strip().strip('"').encode()
                try:
                    n = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    return self._reject_upload(400, "缺少 Content-Length")
                if n <= 0:
                    return self._reject_upload(400, "请求体为空")
                if n > _MAX_UPLOAD_BYTES:
                    return self._reject_upload(
                        413, f"文件过大：上限 {_MAX_UPLOAD_BYTES // (1024 ** 3)} GB", n)

                tmp_dir = Path(tempfile.mkdtemp(prefix="asr_web_"))
                done = threading.Event()      # 转录结束/异常 → 停掉断连看门狗
                try:
                    # 此前「缺少 file 部件」/「内容为空」两个早退路径不清理
                    # tmp_dir，异常/恶意请求会在 %TEMP% 留垃圾——统一由
                    # 本 try/finally 兜底清理。
                    fields, files = _parse_multipart_stream(
                        self.rfile, boundary, tmp_dir, n)
                    if "file" not in files:
                        return self._err(400, "缺少 file 部件")
                    filename, in_path = files["file"]
                    if not in_path.is_file() or in_path.stat().st_size == 0:
                        return self._err(400, "file 内容为空")

                    # ── 断连看门狗：浏览器 abort（超时／关标签页）或关窗后连接
                    # 即断，但本线程还阻塞在 backend.transcribe 里。立刻取消，
                    # 避免「界面已报错、后端还在烧 GPU」跑完整档（反馈 #4/#5）。
                    # 取消走既有链路：_cancel + 引擎 cancel_event。
                    job_box: dict = {}
                    def _watch_client(_conn=self.connection, _name=filename,
                                      _box=job_box):
                        while not done.wait(1.0):
                            if not _client_disconnected(_conn):
                                continue
                            try:
                                jid = _box.get("jid")
                                if jid:
                                    server.backend.cancel_job(jid)
                                else:
                                    server.backend.cancel()
                            except Exception:
                                pass
                            try:
                                from applog import log_transcribe
                                log_transcribe(f"客户端已断开，取消转录：{_name}")
                            except Exception:
                                pass
                            return

                    threading.Thread(target=_watch_client, daemon=True,
                                     name="client-disconnect-watch").start()

                    opts = {
                        "path": str(in_path),
                        "name": filename,        # 原始上传文件名 → 输出字幕用它命名、落 subtitles/
                        "language": (fields.get("language") or "").strip() or None,
                        "diarize": (fields.get("diarize", "") or "").lower() in ("1", "true", "on", "yes"),
                        "nSpeakers": fields.get("n_speakers", ""),
                        "align": (fields.get("align", "1") or "").lower() in ("1", "true", "on", "yes"),
                        # 录音页逐段上传：走引擎常驻服务、不落字幕文件（见
                        # transcription_service.transcribe 的 realtime 分支）
                        "realtime": (fields.get("realtime", "") or "").lower()
                                    in ("1", "true", "on", "yes"),
                        "hint": fields.get("hint", ""),
                    }
                    try:
                        # 同步转录也走队列：与批量任务串行，避免「已有识别任务
                        # 进行中」把录音分段丢掉（任务标记 hidden，不进面板/归档）。
                        result = server.backend.transcribe_via_queue(
                            opts, progress_cb=lambda pct, status:
                            server.hub.publish("progress", {"pct": pct, "status": status}),
                            on_job=lambda jid: job_box.__setitem__("jid", jid))
                    except Exception as e:
                        from applog import log_error
                        log_error(f"转录失败：{filename}", exc=e)
                        # 回结构化的 500 而非 raise（raise 会让 HTTP 层打印
                        # traceback 并中断连接，前端只能看到网络错误）。
                        head = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
                        try:
                            self._err(500, head)
                        except OSError:
                            pass        # 客户端已断开（上面刚取消了它的任务）
                        return
                    try:
                        self._json(result)
                    except OSError:
                        pass            # 同上：结果无人接收
                    return
                finally:
                    done.set()          # 停掉断连看门狗
                    import shutil
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        self._httpd = ThreadingHTTPServer((self.host, self._want_port), _Handler)
        self.port = self._httpd.server_address[1]      # 取得实际绑定的端口（port=0 时）
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def stop(self):
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def set_shutdown_callback(self, cb):
        """由 app_webview 登记：/api/shutdown 停完队列与 HTTP 后调用 cb()，由它
        负责收尾并结束进程（app_webview._register_quit：清 instance.json →
        硬退出）。浏览器窗口（Edge --app）里用户确认关闭走的是这条路，不经过
        app_webview.main() 的 finally。"""
        self._on_shutdown = cb

    def shutdown_now(self) -> None:
        """/api/shutdown 的收尾，顺序与 app_webview.main() 的 finally 一致：
        停队列与引擎 → 停 HTTP（释放端口）→ 回调（清状态文件、硬退出）。

        没登记回调（独立运行本模块）时自己结束进程。"""
        import os

        try:
            # 停下队列与引擎；磁盘上的暂存/归档保留，下次启动恢复
            # （语义见 WebBackend.close_queue）
            self.backend.close_queue()
        except Exception:
            pass
        try:
            self.stop()
        except Exception:
            pass
        cb = getattr(self, "_on_shutdown", None)
        if cb is not None:
            try:
                cb()
            except Exception:
                pass
        # 与 app_webview._hard_exit 同样先冲标准流：重定向到文件时 print 是块缓冲，
        # 直接 os._exit 会把启动横幅之类整段丢掉。
        for s in (sys.stdout, sys.stderr):
            try:
                if s is not None:
                    s.flush()
            except Exception:
                pass
        os._exit(0)


if __name__ == "__main__":
    # 独立启动（除错用）：起 server，打印网址。只有「选择的模型已下载」才自动
    # 加载（与 app_webview 一致：首次/未下载 → 等使用者于模型页按下载，避免硬抓）。
    # 子程序（crispasr.exe 等）同样绑进 Job：/api/shutdown 直接结束进程，没有 Job
    # 就没人回收常驻的识别服务，会留下孤儿进程（占内存与显存）。
    from proc_guard import setup_kill_on_close_job
    setup_kill_on_close_job()
    srv = WebViewServer(port=8765)
    srv.start()
    if srv.backend.selected_model_present():
        srv.backend.start_load()
    print(f"WebView server: {srv.url}")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.stop()
