"""tests/ — 单元测试（stdlib unittest，无新增依赖）

运行：.venv/Scripts/python.exe -m unittest discover -s tests -v
覆盖：字幕分行、切片计划与合并、SRT 解析、分段工具、SettingsStore、
流式 multipart 解析、引擎契约、VAD 批量等价性（有随包模型时）。
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

_SCRATCH_PREFIXES = ("stt_state_", "stt_base_")


def _sweep_old_scratch(max_age_secs: float = 3600.0) -> None:
    """补删上一轮测试留下的隔离目录。

    atexit 的清理在 Windows 上常常删不干净：applog 的日志句柄、FileLock 的锁
    文件此时还开着，被占用的文件删不掉，目录就留了下来（每跑一次多几个）。
    本轮开始时再删一次；只动超过 max_age_secs 没改过的目录，免得误删正在
    并行运行的另一个测试进程的东西。
    """
    import glob
    import time
    now = time.time()
    for prefix in _SCRATCH_PREFIXES:
        for name in glob.glob(os.path.join(tempfile.gettempdir(), prefix + "*")):
            try:
                if now - os.path.getmtime(name) < max_age_secs:
                    continue
                shutil.rmtree(name, ignore_errors=True)
            except OSError:
                pass


def _release_applog() -> None:
    """关掉 applog 的日志句柄。

    atexit 按「后登记先执行」的顺序跑：这一步登记在下面的 rmtree 之后，会先于
    它执行——否则 Windows 上被占用的日志文件让整个 stt_base_ 目录删不掉。
    """
    try:
        import applog
        applog.shutdown()
    except Exception:
        pass


def _scratch(prefix: str) -> str:
    """进程级临时目录，进程退出时尽力清理。"""
    d = tempfile.mkdtemp(prefix=prefix)
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    return d


_sweep_old_scratch()

# 跨进程锁与单实例 state 落在临时目录：测试不写使用者的 %LOCALAPPDATA%
os.environ.setdefault("STTMINITOOL_STATE_DIR", _scratch("stt_state_"))

# 程序根目录同样指到临时目录（见 engine_types.base_dir）：settings.json、
# subtitles/、queue-spool/、queue-archive/、logs/ 都挂在它下面。此前多个测试
# 直接构造 WebBackend()，其 __init__ 会扫描仓库真实的 queue-spool/ 并把未完成
# 任务重新入队，还会往真实的 logs/app-YYYYMM.log 追加日志。
os.environ.setdefault("STTMINITOOL_BASE_DIR", _scratch("stt_base_"))

atexit.register(_release_applog)

# 让测试可以从任意 CWD 运行：把项目根加进 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
