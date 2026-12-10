"""模型页的设备行：CPU 名称给人读、哪一行标「使用中」

回归：
  • CPU 行显示的是 platform.processor() 的原始标识串
    （「Intel64 Family 6 Model 165 Stepping 5, GenuineIntel」）；
  • 「使用中」写死在 CPU 行上——CrispASR 核心明明跑在 GPU 上。

不起 crispasr、不读注册表：探测结果与名称来源都由测试给定。
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入
import webview_backend as wb

GB = 1024 ** 3
RAW_ID = "Intel64 Family 6 Model 165 Stepping 5, GenuineIntel"


def _gpu(idx, name, free_gb=5.0):
    return {"id": idx, "name": name, "vram_free": int(free_gb * GB), "backend": "CUDA",
            "is_cpu": False}


GPU0 = _gpu(0, "NVIDIA GeForce GTX 1660 SUPER")
CPU_LINE = {"id": 1, "name": "Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz", "is_cpu": True}


def _probe(*gpus):
    return ({"devices": list(gpus), "all_devices": list(gpus) + [CPU_LINE],
             "error": None, "raw": "", "exit_code": 0, "exe_found": True}, "CrispASR")


def _backend(active, probe=None, **settings):
    """只装配 list_devices 用到的东西，不构造真后端（不扫队列目录、不起线程）。"""
    be = wb.WebBackend.__new__(wb.WebBackend)
    be._active_backend = active
    be.settings = mock.Mock()
    be.settings.read.return_value = dict(settings)
    be._probe_gpu_devices = (lambda: probe) if probe is not None else (lambda: (None, None))
    return be


def _rows(active, probe=None, **settings):
    return [(d["kind"], d["note"]) for d in _backend(active, probe, **settings).list_devices()["devices"]]


class CpuNameTest(unittest.TestCase):
    def test_trademark_marks_and_cpu_suffix_are_dropped(self):
        self.assertEqual(wb._tidy_cpu_name("Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz"),
                         "Intel Core i7-10700 @ 2.90GHz")
        self.assertEqual(wb._tidy_cpu_name("13th Gen Intel® Core™ i5-13500 "),
                         "13th Gen Intel Core i5-13500")
        self.assertEqual(wb._tidy_cpu_name("AMD Ryzen 7 5800X 8-Core Processor"),
                         "AMD Ryzen 7 5800X 8-Core Processor")     # 无标记：原样

    def test_registry_name_wins_over_probe_and_platform(self):
        self.assertEqual(wb._cpu_model_name(probe_desc=CPU_LINE["name"],
                                            registry="Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz"),
                         "Intel Core i7-10700 @ 2.90GHz")

    def test_probe_line_is_used_when_registry_is_unreadable(self):
        self.assertEqual(wb._cpu_model_name(probe_desc=CPU_LINE["name"], registry=""),
                         "Intel Core i7-10700 @ 2.90GHz")

    def test_raw_identifier_from_registry_falls_through(self):
        # 个别系统注册表里存的也是标识串：不能拿它当名称，退给 diagnostics 的 CPU 行
        self.assertEqual(wb._cpu_model_name(probe_desc=CPU_LINE["name"], registry=RAW_ID),
                         "Intel Core i7-10700 @ 2.90GHz")

    def test_platform_identifier_is_the_last_resort(self):
        with mock.patch("platform.processor", return_value=RAW_ID):
            self.assertEqual(wb._cpu_model_name(probe_desc=None, registry=""), RAW_ID)
        with mock.patch("platform.processor", return_value=""):
            self.assertEqual(wb._cpu_model_name(probe_desc=None, registry=""), "CPU")

    @unittest.skipUnless(sys.platform == "win32", "注册表只在 Windows 上有")
    def test_real_registry_read_does_not_raise(self):
        self.assertTrue(wb._cpu_model_name())


class InUseRowTest(unittest.TestCase):
    def test_gpu_core_marks_the_gpu_and_releases_the_cpu(self):
        rows = _rows("crispasr", _probe(GPU0))
        self.assertEqual(rows, [("cpu", ""), ("gpu", "使用中 · 5.0 GB 可用")])

    def test_openvino_core_marks_the_cpu(self):
        rows = _rows("openvino", _probe(GPU0))
        self.assertEqual(rows, [("cpu", "使用中"), ("gpu", "5.0 GB 可用")])

    def test_selected_gpu_index_selects_the_row(self):
        gpu1 = _gpu(1, "NVIDIA GeForce RTX 3060", free_gb=11.5)
        rows = _rows("crispasr", _probe(GPU0, gpu1), device="GPU:1")
        self.assertEqual(rows, [("cpu", ""), ("gpu", "5.0 GB 可用"), ("gpu", "使用中 · 11.5 GB 可用")])

    def test_gpu_core_without_a_usable_gpu_falls_back_to_cpu(self):
        # 清单里没有设置指向的那块卡（核心退回 CPU 推理）→ 仍是 CPU 在干活
        self.assertEqual(_rows("crispasr", _probe(GPU0), device="GPU:3"),
                         [("cpu", "使用中"), ("gpu", "5.0 GB 可用")])
        self.assertEqual(_rows("crispasr", _probe()), [("cpu", "使用中")])
        self.assertEqual(_rows("crispasr"), [("cpu", "使用中")])     # 检测器都没就位

    def test_cpu_row_is_named_after_the_diagnostics_cpu_line(self):
        be = _backend("crispasr", _probe(GPU0))
        with mock.patch.object(wb, "_registry_cpu_name", return_value=""):
            name = be.list_devices()["devices"][0]["name"]
        self.assertEqual(name, "Intel Core i7-10700 @ 2.90GHz")

    def test_gpu_without_memory_info_only_says_in_use(self):
        rows = _rows("crispasr", _probe(_gpu(0, "NVIDIA GeForce RTX 3060", free_gb=0)))
        self.assertEqual(rows, [("cpu", ""), ("gpu", "使用中")])


if __name__ == "__main__":
    unittest.main()
