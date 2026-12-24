"""自选外部 GGUF（issue #12）：主模型 + 时间轴对齐器随心配

不起 crispasr.exe：验证的是「目录项 → 设置 → 加载参数」这条链——
  • 目录里有「自定义外部 GGUF」这一项，选中后 settings 落 crisp_model=custom；
  • set_custom_model 的校验与落库（文件在不在、架构认不认、auto 推断不出就挡）；
  • 身份识别码含文件路径（换文件即换模型）、就绪判定与缺失明细看外部文件；
  • _load_crispasr 把自选模型 / 显式架构 / 对齐器三态原样交给 CrispAsrEngine.load；
  • 引擎层 fa_mode 三态落到命令行（-am -falign 有无）；
  • 非 ASCII 路径的纯 ASCII 别名（目录联接 / 硬链接）。
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

from common import *  # noqa: F401,F403

import app as core_app
import crisp_engine
from crisp_engine import CrispAsrEngine
from model_catalog import _MODEL_CATALOG, _CUSTOM_CASR_LABEL, _CUSTOM_CASR_MODELS
from webview_backend import WebBackend


def _tmpdir(test, prefix):
    d = Path(tempfile.mkdtemp(prefix=prefix))
    test.addCleanup(shutil.rmtree, d, ignore_errors=True)
    return d


def _gguf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + b"\0" * 64)
    return path


class _CustomCase(unittest.TestCase):
    """固定 settings 的 WebBackend：CrispASR/Vulkan、临时核心目录（不含真核心）。"""

    def setUp(self):
        self._prev = core_app.SETTINGS_FILE
        self.d = _tmpdir(self, "stt_custom_")
        core_app.SETTINGS_FILE = self.d / "settings.json"
        core_app.SETTINGS_FILE.write_text(json.dumps({
            "backend": "crispasr", "crisp_model": "qwen3", "crisp_variant": "vulkan",
            "crispasr_dir": str(self.d / "crispasr"),
        }), encoding="utf-8")
        self.be = WebBackend()


class TestCatalog(_CustomCase):
    def test_catalog_has_custom_entry(self):
        ents = [e for e in _MODEL_CATALOG if e[1] == _CUSTOM_CASR_LABEL]
        self.assertEqual(len(ents), 1)
        core, label, backend, patch = ents[0]
        self.assertEqual((core, backend), ("CrispASR", "crispasr"))
        self.assertEqual(patch, {"crisp_model": "custom"})
        self.assertEqual(WebBackend._crisp_model({"crisp_model": "custom"}), "custom")
        self.assertIn("custom", _CUSTOM_CASR_MODELS)

    def test_set_model_selects_custom_and_guides_to_panel(self):
        res = self.be.set_model("CrispASR", _CUSTOM_CASR_LABEL)
        s = self.be.settings.read()
        self.assertEqual((s["backend"], s["crisp_model"]), ("crispasr", "custom"))
        self.assertEqual(res["core"], "CrispASR")
        self.assertEqual(res["custom"]["model"], "")                # 还没选文件
        self.assertIn("套用", res["message"])                       # 引导去面板
        self.assertEqual(self.be.get_status()["selectedModel"], f"CrispASR · {_CUSTOM_CASR_LABEL}")
        self.assertEqual(self.be._current_selection(), ("CrispASR", _CUSTOM_CASR_LABEL))
        opts = self.be.get_model_options()
        self.assertEqual(opts["custom"]["label"], _CUSTOM_CASR_LABEL)
        self.assertEqual(opts["custom"]["backends"][0], "qwen3-1.7b")
        self.assertIn("gguf", self.be._note_for(_CUSTOM_CASR_LABEL).lower())


class TestSetCustomModel(_CustomCase):
    def test_rejects_missing_or_invalid_input(self):
        r = self.be.set_custom_model("", "auto", "")
        self.assertFalse(r["ok"])
        r = self.be.set_custom_model(str(self.d / "nope.gguf"), "auto", "")
        self.assertFalse(r["ok"])
        m = _gguf(self.d / "m" / "my-ft-v2.gguf")
        r = self.be.set_custom_model(str(m), "whisper", "")
        self.assertFalse(r["ok"])                                    # 架构不在清单
        r = self.be.set_custom_model(str(m), "auto", "")             # 文件名推不出架构
        self.assertFalse(r["ok"])
        self.assertIn("架构", r["error"])
        r = self.be.set_custom_model(str(m), "qwen3-1.7b", str(self.d / "aligner.gguf"))
        self.assertFalse(r["ok"])                                    # 对齐器文件不在
        fr = _gguf(self.d / "m" / "firered-asr2-aed-q4_k.gguf")
        r = self.be.set_custom_model(str(fr), "auto", "off")
        self.assertFalse(r["ok"])                                    # FireRed 不能关对齐器
        # 全部被挡 → settings 一点没动
        self.assertEqual(self.be.settings.read().get("crisp_model"), "qwen3")
        self.assertNotIn("crisp_custom_model", self.be.settings.read())

    def test_persists_paths_and_identity(self):
        m = _gguf(self.d / "m" / "my-ft-qwen3-1.7b-q8_0.gguf")
        al = _gguf(self.d / "a" / "my-aligner-q8_0.gguf")
        r = self.be.set_custom_model(str(m), "auto", str(al))
        self.assertTrue(r["ok"])
        s = self.be.settings.read()
        self.assertEqual((s["backend"], s["crisp_model"]), ("crispasr", "custom"))
        self.assertEqual(Path(s["crisp_custom_model"]), m.resolve())   # 绝对化
        self.assertEqual(Path(s["crisp_custom_aligner"]), al.resolve())
        self.assertEqual(s["crisp_custom_backend"], "auto")
        self.assertEqual(r["custom"]["modelPresent"], True)
        self.assertEqual(r["custom"]["alignerPresent"], True)
        self.assertTrue(r["identityChanged"])
        self.assertIn(m.name, r["message"])
        ident = self.be._identity_for("crispasr", s)
        self.assertEqual(ident[:4], ("crispasr", "custom", str(m.resolve()).lower(), "auto"))
        self.assertEqual(ident[4], str(al.resolve()).lower())
        self.assertEqual(ident[5], "vulkan")
        # 换文件 / 换架构 / 换对齐器 → 身份变（要重新加载）
        self.assertNotEqual(self.be._identity_for("crispasr", {**s, "crisp_custom_model": str(self.d / "other.gguf")}), ident)
        self.assertNotEqual(self.be._identity_for("crispasr", {**s, "crisp_custom_backend": "qwen3"}), ident)
        self.assertNotEqual(self.be._identity_for("crispasr", {**s, "crisp_custom_aligner": "off"}), ident)
        # 路径大小写不同不算换模型（Windows）。从绝对化后的路径出发改大小写：CI 的
        # Windows runner 上 %TEMP% 本身是 8.3 短名（C:\RUNNER~1\…），resolve() 会把它
        # 展开成长名——拿未展开的短名去比，比出来的差异来自短名而非大小写。
        self.assertEqual(self.be._identity_for(
            "crispasr", {**s, "crisp_custom_model": str(m.resolve()).upper()}), ident)

    def test_presence_and_detail_follow_external_files(self):
        # 核心不在 → 一律未就绪；核心在 → 看自选文件
        self.assertFalse(self.be.selected_model_present())
        (self.d / "crispasr").mkdir()
        (self.d / "crispasr" / "crispasr.exe").write_bytes(b"MZ")
        self.be.settings.update({"crisp_model": "custom"})
        self.assertFalse(self.be.selected_model_present())            # 没选主模型
        self.assertEqual(self.be._selected_model_detail()["missing"], ["（尚未选择主模型 GGUF）"])
        m = _gguf(self.d / "m" / "x-qwen3-1.7b.gguf")
        self.be.settings.update({"crisp_custom_model": str(m)})
        self.assertTrue(self.be.selected_model_present())
        self.assertEqual(self.be._selected_model_detail()["missing"], [])
        self.assertTrue(self.be.get_status()["hasAnyModel"])         # 自选模型也算「已有模型」
        # 对齐器指向不存在的文件 → 未就绪，明细点名
        self.be.settings.update({"crisp_custom_aligner": str(self.d / "gone.gguf")})
        self.assertFalse(self.be.selected_model_present())
        self.assertEqual(self.be._selected_model_detail()["missing"], [str(self.d / "gone.gguf")])
        self.be.settings.update({"crisp_custom_aligner": "off"})
        self.assertTrue(self.be.selected_model_present())
        # 主模型被移走 → 明细给路径
        m.unlink()
        self.assertFalse(self.be.selected_model_present())
        self.assertEqual(self.be._selected_model_detail()["missing"], [str(m)])

    def test_health_check_lists_custom_only_when_configured(self):
        def keys():
            cores = self.be.health_check()["cores"]
            return [it["key"] for c in cores for it in c["items"]]
        self.assertNotIn("custom", keys())
        m = _gguf(self.d / "m" / "x-qwen3-1.7b.gguf")
        self.be.settings.update({"crisp_custom_model": str(m), "crisp_custom_aligner": "off"})
        self.assertIn("custom", keys())
        self.assertNotIn("custom_fa", keys())                        # off/default 不列对齐器行
        self.be.settings.update({"crisp_custom_aligner": str(self.d / "gone.gguf")})
        items = {it["key"]: it for c in self.be.health_check()["cores"] for it in c["items"]}
        self.assertEqual(items["custom"]["status"], "green")
        self.assertEqual(items["custom_fa"]["status"], "red")         # 外部文件缺了 → 不可自动补

    def test_filetypes(self):
        self.assertEqual(WebBackend._filetypes("gguf")[0], ("GGUF 模型", "*.gguf"))
        self.assertEqual(WebBackend._filetypes("exe")[0], ("可执行文件", "*.exe"))
        self.assertEqual(WebBackend._filetypes(None)[0], ("可执行文件", "*.exe"))
        self.assertEqual(WebBackend._filetypes("bogus")[0], ("可执行文件", "*.exe"))


class TestLoadCrispasrCustom(_CustomCase):
    """_load_crispasr 的自选分支：不下载目录模型；架构 / 对齐器三态交给引擎。"""

    def setUp(self):
        super().setUp()
        (self.d / "crispasr").mkdir()
        (self.d / "crispasr" / "crispasr.exe").write_bytes(b"MZ")
        self.m = _gguf(self.d / "m" / "my-ft-qwen3-1.7b-q8_0.gguf")
        self.al = _gguf(self.d / "a" / "my-aligner-q8_0.gguf")
        self.default_al = _gguf(self.d / "ov_models" / "qwen3-forced-aligner-0.6b-q5_0.gguf")
        # 核心检查放行、目录模型与对齐器下载一律不该被调用
        self.patches = [
            patch("downloader.quick_check_crispasr", return_value=True),
            patch("downloader.download_crispasr_core", side_effect=AssertionError("不该下载核心")),
            patch("downloader.find_aligner_gguf",
                  side_effect=lambda *a, **k: self.default_al),
            patch("downloader.download_aligner_gguf", side_effect=AssertionError("不该下载对齐器")),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def _load(self):
        self.be._load_crispasr()
        return self.be.engine

    def test_inferred_backend_and_default_aligner(self):
        self.be.settings.update({"crisp_model": "custom", "crisp_custom_model": str(self.m)})
        eng = self._load()
        self.assertIsInstance(eng, CrispAsrEngine)
        self.assertEqual(eng._model_path, self.m)
        self.assertEqual(eng._backend, "qwen3-1.7b")                 # 文件名推断
        self.assertEqual(eng._aligner_path, self.default_al)        # 留空 → 默认对齐器
        self.assertIsNone(eng._fa_mode)
        self.assertTrue(eng.use_aligner)

    def test_explicit_backend_and_custom_aligner(self):
        weird = _gguf(self.d / "m" / "release-v3.bin")
        self.be.settings.update({"crisp_model": "custom", "crisp_custom_model": str(weird),
                                 "crisp_custom_backend": "cohere_v2",
                                 "crisp_custom_aligner": str(self.al)})
        eng = self._load()
        self.assertEqual(eng._backend, "cohere_v2")                  # 显式架构优先
        self.assertEqual(eng._aligner_path, self.al)
        self.assertEqual(eng._fa_mode, "on")
        self.assertTrue(eng.use_aligner)
        cmd = eng._build_cmd(Path("a.wav"), Path("out"), "English", word_level=True)
        self.assertEqual(cmd[cmd.index("-m") + 1], str(weird))
        self.assertEqual(cmd[cmd.index("--backend") + 1], "cohere_v2")
        self.assertEqual(cmd[cmd.index("-am") + 1], str(self.al))
        self.assertIn("-falign", cmd)
        # 实时常驻服务同一套模型 / 架构
        argv = eng._server_argv()
        self.assertEqual(argv[argv.index("-m") + 1], str(weird))
        self.assertEqual(argv[argv.index("--backend") + 1], "cohere_v2")

    def test_aligner_off(self):
        self.be.settings.update({"crisp_model": "custom", "crisp_custom_model": str(self.m),
                                 "crisp_custom_aligner": "off"})
        eng = self._load()
        self.assertEqual(eng._fa_mode, "off")
        self.assertIsNone(eng._aligner_path)
        self.assertFalse(eng.use_aligner)
        cmd = eng._build_cmd(Path("a.wav"), Path("out"), "Chinese", word_level=True)
        self.assertNotIn("-am", cmd)
        self.assertNotIn("-falign", cmd)

    def test_missing_model_or_aligner_is_explicit_error(self):
        self.be.settings.update({"crisp_model": "custom"})            # 没选主模型
        with self.assertRaisesRegex(FileNotFoundError, "尚未选择主模型"):
            self._load()
        self.be.settings.update({"crisp_custom_model": str(self.d / "gone.gguf")})
        with self.assertRaisesRegex(FileNotFoundError, "找不到主模型文件"):
            self._load()
        self.be.settings.update({"crisp_custom_model": str(self.m),
                                 "crisp_custom_aligner": str(self.d / "gone-aligner.gguf")})
        with self.assertRaisesRegex(FileNotFoundError, "对齐器文件不存在"):
            self._load()

    def test_catalog_models_still_resolve_their_file(self):
        """回归：自选分支插入后，目录模型（Qwen / Cohere / FireRed）仍各自解析到模型目录下的
        量化档文件——此前「取文件名 + 缺则下载」那段被误缩进到 FireRed 分支里，Qwen /
        Cohere 加载时 model_path 未定义（UnboundLocalError）。"""
        from downloader import (qwen3_asr_gguf_filename, cohere2_gguf_filename,
                                firered_asr2_gguf_filename)
        cases = [
            ({"crisp_model": "qwen3", "crisp_qwen_quant": "q4"},
             "downloader.quick_check_qwen3_asr_gguf", qwen3_asr_gguf_filename("q4")),
            ({"crisp_model": "cohere2", "crisp_cohere_quant": "q8"},
             "downloader.quick_check_cohere2_gguf", cohere2_gguf_filename("cohere2", "q8")),
            ({"crisp_model": "firered2", "crisp_firered_quant": "q4"},
             "downloader.quick_check_firered_asr2_gguf", firered_asr2_gguf_filename("q4")),
        ]
        models = self.d / "models"
        self.be.settings.update({"model_dir": str(models)})
        for patch_s, check_name, fname in cases:
            with self.subTest(crisp_model=patch_s["crisp_model"]):
                # 先切到自选模型，再回到纯目录模型：确认自选的设置键被清掉后目录路径照常
                self.be.settings.update({"crisp_model": "custom", "crisp_custom_model": str(self.m),
                                         "crisp_custom_backend": "qwen3-1.7b",
                                         "crisp_custom_aligner": "off"})
                self.be.settings.remove("crisp_custom_model", "crisp_custom_backend",
                                        "crisp_custom_aligner")
                self.be.settings.update(patch_s)
                _gguf(models / fname)                            # 引擎会核对文件存在
                with patch(check_name, return_value=True), \
                     patch("downloader.quick_check_firered_punc", return_value=True):
                    eng = self._load()
                self.assertEqual(eng._model_path, models / fname)
                self.assertIsNone(eng._fa_mode)                 # 目录模型不走三态覆写

    def test_firered_backend_takes_firered_path(self):
        fr = _gguf(self.d / "m" / "firered-asr2-aed-q4_k.gguf")
        self.be.settings.update({"crisp_model": "custom", "crisp_custom_model": str(fr),
                                 "crisp_custom_aligner": "off"})
        # FireRed 路径会去取标点模型：这里让「检查不通过 + 下载空操作」
        with patch("downloader.quick_check_firered_punc", return_value=False), \
             patch("downloader.download_firered_punc", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "对齐器不能设为"):
                self._load()                                        # FireRed 不能关对齐器
        self.be.settings.update({"crisp_custom_aligner": ""})
        with patch("downloader.quick_check_firered_punc", return_value=False), \
             patch("downloader.download_firered_punc", return_value=None):
            eng = self._load()
        self.assertEqual(eng._backend, "firered-asr")
        self.assertIsNone(eng._punc_path)
        cmd = eng._build_cmd(Path("a.wav"), Path("out"), None, word_level=True)
        self.assertEqual(cmd[cmd.index("--punc-model") + 1], "none")
        self.assertIn("-ojf", cmd)


class TestEngineFaMode(unittest.TestCase):
    """引擎层 fa_mode 三态：on 无视文件名判断；off 不挂；firered 不接受 off。"""

    def _load(self, model: Path, aligner: Path | None, backend=None, fa_mode=None):
        d = _tmpdir(self, "stt_famode_")
        (d / "crispasr.exe").write_bytes(b"MZ")
        eng = CrispAsrEngine()
        eng.load(model, crispasr_dir=d, aligner_path=aligner, backend=backend,
                 fa_mode=fa_mode)
        return eng

    def test_external_file_with_explicit_backend(self):
        d = _tmpdir(self, "stt_ext_")
        m = _gguf(d / "out" / "some-random-name.gguf")              # 文件名推不出架构
        al = _gguf(d / "al" / "aligner.gguf")
        with self.assertRaisesRegex(ValueError, "架构"):
            self._load(m, al)                                       # 不给 backend → 明确报错
        eng = self._load(m, al, backend="qwen3-1.7b")
        self.assertEqual(eng._backend, "qwen3-1.7b")
        self.assertEqual(eng._aligner_path, al)
        cmd = eng._build_cmd(Path("a.wav"), Path("out"), "Chinese", word_level=True)
        self.assertEqual(cmd[cmd.index("--backend") + 1], "qwen3-1.7b")
        self.assertEqual(cmd[cmd.index("-am") + 1], str(al))
        self.assertIn("-falign", cmd)

    def test_fa_on_overrides_filename_heuristic(self):
        d = _tmpdir(self, "stt_tea_")
        m = _gguf(d / "tea-asr-1.1-q8_0.gguf")                      # 文件名命中「不兼容」清单
        al = _gguf(d / "al" / "aligner.gguf")
        eng = self._load(m, al, backend="qwen3-1.7b")                # 自动：挡掉
        self.assertFalse(eng.use_aligner)
        eng = self._load(m, al, backend="qwen3-1.7b", fa_mode="on")  # 显式 on：挂上
        self.assertTrue(eng.use_aligner)
        self.assertEqual(eng._aligner_path, al)

    def test_fa_off_and_errors(self):
        d = _tmpdir(self, "stt_faoff_")
        m = _gguf(d / "qwen3-asr-1.7b-q8_0.gguf")
        al = _gguf(d / "al" / "aligner.gguf")
        eng = self._load(m, al, fa_mode="off")
        self.assertFalse(eng.use_aligner)
        eng.use_aligner = True                                      # 被挡住：任何调用端都开不了
        self.assertFalse(eng.use_aligner)
        with self.assertRaisesRegex(FileNotFoundError, "找不到指定的时间轴对齐器"):
            self._load(m, d / "al" / "gone.gguf", fa_mode="on")
        fr = _gguf(d / "firered-asr2-aed-q4_k.gguf")
        with self.assertRaisesRegex(FileNotFoundError, "不能设为"):
            self._load(fr, al, fa_mode="off")
        with self.assertRaisesRegex(ValueError, "fa_mode"):
            self._load(m, al, fa_mode="maybe")


class TestAsciiAlias(unittest.TestCase):
    """非 ASCII 路径的纯 ASCII 别名（8.3 短名取不到时的第二道防线）。"""

    def setUp(self):
        if sys.platform != "win32":
            self.skipTest("Windows 目录联接 / 硬链接")
        base = crisp_engine.ascii_tmpdir()
        if base is None:
            self.skipTest("找不到纯 ASCII 临时目录")
        self.d = Path(base) / f"stt_别名_{next(tempfile._get_candidate_names())}"
        self.d.mkdir()
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.addCleanup(crisp_engine._cleanup_aliases)
        self.p = patch.object(crisp_engine, "_short_path", lambda p: None)   # 强制走别名分支
        self.p.start()
        self.addCleanup(self.p.stop)

    def test_ascii_file_name_gets_directory_junction(self):
        f = _gguf(self.d / "model.gguf")
        out = crisp_engine._cli(f)
        self.assertTrue(crisp_engine._is_ascii(out), out)
        self.assertTrue(Path(out).is_file())                        # 别名真的指到文件
        self.assertEqual(Path(out).read_bytes()[:4], b"GGUF")
        n = len(crisp_engine._ALIAS_LINKS)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(crisp_engine._cli(f), out)                 # 同一目标复用同一别名
        self.assertEqual(len(crisp_engine._ALIAS_LINKS), n)         # 不越建越多
        self.assertTrue(os_path_is_junction_or_link(Path(out).parent))

    def test_non_ascii_file_name_gets_hardlink(self):
        f = _gguf(self.d / "模型-q8_0.gguf")
        out = crisp_engine._cli(f)
        self.assertTrue(crisp_engine._is_ascii(out), out)
        self.assertTrue(Path(out).is_file())
        self.assertEqual(Path(out).read_bytes(), f.read_bytes())
        self.assertEqual(Path(out).suffix, ".gguf")                 # ASCII 扩展名保留
        self.assertEqual(crisp_engine._cli(f), out)

    def test_ascii_and_missing_paths_untouched(self):
        self.assertEqual(crisp_engine._cli("C:/plain/x.gguf"), "C:/plain/x.gguf")
        self.assertEqual(crisp_engine._cli(str(self.d / "不存在.gguf")), str(self.d / "不存在.gguf"))
        self.assertEqual(crisp_engine._ALIAS_LINKS, [])

    def test_cleanup_removes_links_only(self):
        f = _gguf(self.d / "model.gguf")
        out = crisp_engine._cli(f)
        link = Path(crisp_engine._ALIAS_LINKS[0])
        crisp_engine._cleanup_aliases()
        self.assertFalse(os_path_is_junction_or_link(link))
        self.assertTrue(f.exists())                                 # 目标文件原封不动
        self.assertEqual(crisp_engine._ALIAS_LINKS, [])


def os_path_is_junction_or_link(p: Path) -> bool:
    """目录联接 / 符号链接判定（不跟随）。"""
    try:
        return os.path.isjunction(p)            # Python 3.12+
    except AttributeError:
        return os.path.lexists(p) and bool(p.stat(follow_symlinks=False).st_file_attributes & 0x400)


if __name__ == "__main__":
    unittest.main()
