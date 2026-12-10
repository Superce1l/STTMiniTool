"""applog.py — 轻量应用日志（转录/下载/模型加载事件 → logs/ 目录）

设计：
  • 单文件模块、无第三方依赖；GUI 与 CLI 共用。
  • 日志目录：<程序目录>/logs/（frozen 时 EXE 旁；开发时项目根）。
  • 按月分文件（app-YYYYMM.log），UTF-8，逐行追加；同月重复打开复用句柄。
  • 行格式：`2026-09-22 16:20:33 [INFO] 转录完成 …`。
  • 写日志永不抛异常——磁盘满/权限问题静默忽略，绝不影响主流程。

用法：
    from applog import log_info, log_error, log_download
    log_info("转录完成：唯一.flac → 唯一 [...].srt（28 段，214.3s）")
    log_error("下载失败", exc=e)
"""
from __future__ import annotations

import datetime
import os
import sys
import threading
import traceback
from pathlib import Path

# RLock：_write 在同一次持锁里「取句柄 + 写入」（_get_fh 内部也拿这把锁，
# 可重入才不会自锁）。此前两步分开加锁，跨月换文件 / set_instance_suffix 时
# 另一线程会把旧句柄关掉，本线程随即对已关闭的句柄 write → 那行日志静默丢失。
_LOCK = threading.RLock()
_DIR: Path | None = None
_CURRENT_MONTH: str = ""
_SUFFIX: str = ""          # 并行实例的文件名后缀（"-pid1234"），空 = 共用
_FH = None


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    override = os.environ.get("STTMINITOOL_BASE_DIR")   # 测试隔离，见 engine_types.base_dir
    if override:
        return Path(override)
    return Path(__file__).parent


def _get_fh():
    """打开（或复用）当前月份的日志文件句柄；失败回 None。线程安全。"""
    global _DIR, _CURRENT_MONTH, _FH
    now = datetime.datetime.now()
    month = now.strftime("%Y%m")
    with _LOCK:
        if _FH is not None and month == _CURRENT_MONTH:
            return _FH
        try:
            if _FH is not None:
                try:
                    _FH.close()
                except Exception:
                    pass
                _FH = None
            if _DIR is None:
                _DIR = _base_dir() / "logs"
            _DIR.mkdir(parents=True, exist_ok=True)
            _FH = open(_DIR / f"app-{month}{_SUFFIX}.log", "a", encoding="utf-8")
            _CURRENT_MONTH = month
            return _FH
        except Exception:
            _FH = None
            return None


def _write(level: str, msg: str):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with _LOCK:
            fh = _get_fh()          # 与下面的 write 同一次持锁，句柄不会被并发关掉
            if fh is None:
                return
            fh.write(f"{ts} [{level}] {msg}\n")
            fh.flush()
    except Exception:
        pass


def log_info(msg: str):
    _write("INFO", msg)


def log_warn(msg: str):
    _write("WARN", msg)


def log_error(msg: str, exc: BaseException | None = None):
    if exc is not None:
        msg = f"{msg}：{type(exc).__name__}: {exc}"
        tb = "".join(traceback.format_exception(
            type(exc), exc, exc.__traceback__)).rstrip()
        # traceback 多行 → 整体缩进（含首行 "Traceback (most recent call last):"），
        # 使续行都可视上归属同一条日志：首行才有 ts [ERROR] 前缀，缩进避免
        # 续行像独立事件混入按行检索。
        msg += "\n    " + tb.replace("\n", "\n    ")
    _write("ERROR", msg)


def log_download(msg: str):
    """下载事件（开始/完成/重试），独立标记便于检索。"""
    _write("DOWN", msg)


def log_transcribe(msg: str):
    """转录事件（开始/完成/失败）。"""
    _write("ASR", msg)


def log_model(msg: str):
    """模型加载事件。"""
    _write("MODEL", msg)


def set_instance_suffix(suffix: str) -> None:
    """并行实例的日志文件后缀（如 "-pid1234"）；空串 = 与单实例共用 app-YYYYMM.log。

    两个实例同时写同一文件会把行交错（反馈 #6：作者要 log 时拿到的是一锅粥），
    故并行实例各写各的。切换会关闭当前句柄，下次写入按新名重开。
    """
    global _SUFFIX, _FH, _CURRENT_MONTH
    with _LOCK:
        _SUFFIX = suffix or ""
        try:
            if _FH is not None:
                _FH.close()
        except Exception:
            pass
        _FH = None
        _CURRENT_MONTH = ""


def shutdown() -> None:
    """关闭日志句柄（进程收尾时调用；之后的写入会按需重新打开）。

    Windows 上文件被占用着所在目录就删不掉——测试隔离用的临时目录要在退出时
    清掉，就得先关这个句柄（见 tests/common.py）。
    """
    global _FH
    with _LOCK:
        if _FH is not None:
            try:
                _FH.close()
            except Exception:
                pass
        _FH = None


def log_path() -> Path | None:
    """当前日志文件路径（启动横幅与诊断用；首调用会按需创建 logs/）。"""
    _get_fh()
    if _DIR is None or not _CURRENT_MONTH:
        return None
    return _DIR / f"app-{_CURRENT_MONTH}{_SUFFIX}.log"
