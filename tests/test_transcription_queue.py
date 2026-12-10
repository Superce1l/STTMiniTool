"""transcription_queue.TaskQueue：顺序 / 事件 / 失败 / 取消 / 上限 / 关闭

全部用普通函数作任务体（不碰磁盘与引擎），可在任何环境运行。
等待一律用条件轮询（上限 5s），不依赖脆弱的时序假设。
"""
import json
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入
from transcription_queue import TaskQueue


def wait_until(cond, timeout=5.0, msg="condition not met"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    raise AssertionError(msg)


class _QCase(unittest.TestCase):
    def setUp(self):
        self.events = []
        self._ev_lock = threading.Lock()
        self.q = TaskQueue(on_event=lambda kind, job: self._rec(kind, job))

    def _rec(self, kind, job):
        with self._ev_lock:
            self.events.append((kind, job["id"], job["state"]))

    def _events_for(self, jid):
        with self._ev_lock:
            return [k for k, jid2, _s in self.events if jid2 == jid]

    def tearDown(self):
        self.q.close()


class TestTaskQueue(_QCase):
    def test_fifo_order_and_event_sequence(self):
        done, lk = [], threading.Lock()

        def mk(tag):
            return lambda ce: (with_lock(lk, done.append, tag), tag)[1]

        ja = self.q.submit(mk("a"), label="a")
        jb = self.q.submit(mk("b"), label="b")
        jc = self.q.submit(mk("c"), label="c")
        wait_until(lambda: len(done) == 3, msg="not all jobs finished")
        self.assertEqual(done, ["a", "b", "c"])           # 严格 FIFO
        for jid in (ja, jb, jc):
            # 终态事件在任务体返回之后才发：先等到事件到齐再断言（原写法靠
            # 时序运气，加锁/暂停钩子后会偶发只看到 queued+started）。
            wait_until(lambda j=jid: len(self._events_for(j)) >= 3,
                       msg=f"events incomplete for {jid}")
            self.assertEqual(self._events_for(jid),
                             ["queued", "started", "finished"])

    def test_failed_job_records_error_and_queue_continues(self):
        done, lk = [], threading.Lock()

        def boom(ce):
            raise ValueError("引擎炸了")

        def ok(ce):
            with_lock(lk, done.append, "ok")
            return 42

        ja = self.q.submit(boom, label="bad")
        jb = self.q.submit(ok, label="good")
        wait_until(lambda: len(done) == 1, msg="second job never ran")
        st = {j["id"]: j for j in self.q.status()}
        self.assertEqual(st[ja]["state"], "failed")
        self.assertIn("ValueError", st[ja]["error"])
        self.assertEqual(st[jb]["state"], "finished")
        self.assertEqual(self._events_for(ja), ["queued", "started", "failed"])

    def test_cancel_queued_job_skips_execution(self):
        gate = threading.Event()
        ran, lk = [], threading.Lock()

        def blocker(ce):
            gate.wait(timeout=5)
            return "first"

        def never(ce):
            with_lock(lk, ran.append, "never")
            return "second"

        self.q.submit(blocker, label="first")     # 占住 worker
        jb = self.q.submit(never, label="second")
        wait_until(lambda: self.q.current_id() is not None, msg="worker idle")
        self.assertTrue(self.q.cancel(jb))
        gate.set()
        wait_until(lambda: self.q.current_id() is None, msg="first not done")
        wait_until(lambda: {j["id"]: j["state"] for j in self.q.status()}[jb]
                   == "cancelled", msg="b state")
        self.assertEqual(ran, [])                 # 从未执行
        self.assertEqual(self._events_for(jb), ["queued", "cancelled"])

    def test_cancel_running_job_signals_cancel_event(self):
        seen = []

        def slow(ce):
            ok = ce.wait(timeout=5)
            seen.append(ok)
            return "interrupted" if ok else "done"

        ja = self.q.submit(slow, label="slow")
        wait_until(lambda: self.q.current_id() == ja, msg="job not started")
        self.assertTrue(self.q.cancel(ja))        # 运行中 → 置位 cancel_event
        wait_until(lambda: bool(seen), msg="job not finished")
        self.assertEqual(seen, [True])            # 协作式取消信号送达

    def test_cancel_running_marks_cancelling_immediately(self):
        """取消要立刻可见：先出 cancelling 事件 + 快照置位，终态再收尾。"""
        hold = threading.Event()

        def stubborn(ce):
            hold.wait(timeout=5)      # 故意不理会 cancel_event，保持 running
            return "done"

        jid = self.q.submit(stubborn, label="stubborn")
        wait_until(lambda: self.q.current_id() == jid, msg="not running")
        self.assertTrue(self.q.cancel(jid))
        wait_until(lambda: "cancelling" in self._events_for(jid),
                   msg="no cancelling event")
        snap = {j["id"]: j for j in self.q.status()}[jid]
        self.assertTrue(snap["cancelling"])
        self.assertEqual(snap["status"], "正在取消…")

        hold.set()
        wait_until(lambda: {j["id"]: j for j in self.q.status()}[jid]["state"] == "finished")
        snap = {j["id"]: j for j in self.q.status()}[jid]
        self.assertFalse(snap["cancelling"])       # 终态清掉标记

    def test_queue_full_rejects(self):
        gate = threading.Event()
        q2 = TaskQueue(maxsize=1)
        self.addCleanup(q2.close)
        q2.submit(lambda ce: gate.wait(timeout=5), label="running")   # 占住 worker
        wait_until(lambda: q2.current_id() is not None)
        q2.submit(lambda ce: "queued", label="fill")                  # 队列 1/1
        with self.assertRaisesRegex(RuntimeError, "已满"):
            q2.submit(lambda ce: "over", label="over")
        gate.set()

    def test_status_snapshot_is_json_serializable(self):
        self.q.submit(lambda ce: "x", label="one")
        wait_until(lambda: not self.q.current_id(), msg="not finished")
        snap = self.q.status()
        json.dumps(snap, ensure_ascii=False)      # 不抛 = 可序列化
        for j in snap:
            self.assertNotIn("fn", j)
            self.assertNotIn("cancel_event", j)

    def test_close_stops_worker_thread(self):
        self.q.submit(lambda ce: "x", label="only")
        wait_until(lambda: not self.q.current_id())
        self.q.close(wait=True)
        wait_until(lambda: self.q._thread is None or not self.q._thread.is_alive(),
                   msg="worker thread did not exit")
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            self.q.submit(lambda ce: "x")          # 关闭后拒绝新任务

    def test_state_of_tracks_lifecycle(self):
        """同步等待方靠它判定「排队中被取消、执行体不会跑」，None = 任务已不存在。"""
        gate = threading.Event()
        jid = self.q.submit(lambda ce: (gate.wait(timeout=5), "x")[1], label="s")
        wait_until(lambda: self.q.state_of(jid) == "running", msg="not running")
        gate.set()
        wait_until(lambda: self.q.state_of(jid) == "finished", msg="not finished")
        self.assertIsNone(self.q.state_of("nope"))

    def test_base_exception_in_job_is_recorded_and_queue_continues(self):
        """执行体抛 SystemExit：任务落 failed、worker 不死、后续任务照跑。"""
        ran = []

        def quit_(ce):
            raise SystemExit(3)

        def ok(ce):
            ran.append("ok")
            return "ok"

        ja = self.q.submit(quit_, label="bad")
        jb = self.q.submit(ok, label="good")
        wait_until(lambda: ran, msg="worker died after BaseException")
        st = {j["id"]: j for j in self.q.status()}
        self.assertEqual(st[ja]["state"], "failed")            # 不再是幽灵 running
        self.assertIn("SystemExit", st[ja]["error"])
        self.assertEqual(st[jb]["state"], "finished")
        self.assertEqual(self._events_for(ja), ["queued", "started", "failed"])


class TestTaskQueuePause(_QCase):
    """暂停/恢复语义：刷新/断连=暂停运行中、保留排队（issue 反馈拍板）。"""

    def _states(self):
        return {j["id"]: j["state"] for j in self.q.status()}

    def test_pause_marks_running_paused_and_blocks_dispatch(self):
        gate = threading.Event()
        ran, lk = [], threading.Lock()

        def blocker(ce):
            gate.wait(timeout=5)
            return "first"

        def second(ce):
            with_lock(lk, ran.append, "second")
            return "second"

        ja = self.q.submit(blocker, label="first")
        self.q.submit(second, label="second")
        wait_until(lambda: self.q.current_id() == ja, msg="first not started")

        self.assertEqual(self.q.pause(), ja)      # 返回被暂停的运行中任务
        self.assertTrue(self.q.is_paused())
        gate.set()                                # 让运行中的任务收尾
        wait_until(lambda: self._states()[ja] == "paused", msg="not paused")
        self.assertEqual(self._events_for(ja)[-1], "paused")

        time.sleep(0.3)                           # 暂停期间不能再启动下一个
        self.assertEqual(ran, [])
        self.assertEqual(self._states()[ja], "paused")

    def test_resume_runs_paused_job_before_queued_ones(self):
        gate = threading.Event()
        order, lk = [], threading.Lock()
        attempts = {"n": 0}

        def first(ce):
            attempts["n"] += 1
            gate.wait(timeout=5)          # 第一次被 pause 打断，第二次才是正跑
            if attempts["n"] > 1:
                with_lock(lk, order.append, "first")
            return "first"

        def second(ce):
            with_lock(lk, order.append, "second")
            return "second"

        ja = self.q.submit(first, label="first")
        jb = self.q.submit(second, label="second")
        wait_until(lambda: self.q.current_id() == ja)
        self.q.pause()
        gate.set()
        wait_until(lambda: self._states()[ja] == "paused")

        self.assertEqual(self.q.resume(), 1)      # 只有一个被暂停的任务
        wait_until(lambda: self._states()[jb] == "finished", msg="queue did not resume")
        self.assertEqual(self._states()[ja], "finished")
        self.assertEqual(order, ["first", "second"])   # 恢复的排在原队列之前
        self.assertFalse(self.q.is_paused())

    def test_cancel_paused_job_drops_it(self):
        gate = threading.Event()
        ja = self.q.submit(lambda ce: (gate.wait(timeout=5), "a")[1], label="a")
        self.q.submit(lambda ce: "b", label="b")
        wait_until(lambda: self.q.current_id() == ja)
        self.q.pause()
        gate.set()
        wait_until(lambda: self._states()[ja] == "paused")
        self.assertTrue(self.q.cancel(ja))
        self.assertEqual(self._states()[ja], "cancelled")
        self.assertEqual(self.q.resume(), 0)      # 被取消的不会回到队列

    def test_meta_and_progress_snapshot(self):
        gate = threading.Event()

        def hold(ce):
            gate.wait(timeout=5)
            return "x"

        jid = self.q.submit(hold, label="job",
                            meta={"name": "clip.mp4", "size": 123})
        # 等任务真正开跑再写进度：submit 的瞬时任务可能瞬间跑完，
        # worker 在 started 时会把 pct/status 重置为 0（快照竞态，Linux 实录）
        wait_until(lambda: self._states().get(jid) == "running")
        self.q.update_progress(jid, 42, "识别中")
        snap = {j["id"]: j for j in self.q.status()}[jid]
        self.assertEqual(snap["meta"]["name"], "clip.mp4")
        self.assertEqual(snap["meta"]["size"], 123)
        self.assertEqual(snap["pct"], 42)
        self.assertEqual(snap["status"], "识别中")
        json.dumps([snap], ensure_ascii=False)     # 仍可序列化
        gate.set()
        wait_until(lambda: self._states().get(jid) == "finished")

    def test_job_result_available_after_finish(self):
        jid = self.q.submit(lambda ce: {"segments": [1, 2]}, label="r")
        wait_until(lambda: self._states()[jid] == "finished")
        self.assertEqual(self.q.job_result(jid), {"segments": [1, 2]})
        self.assertIsNone(self.q.job_result("nope"))

    def test_paused_with_pending_jobs_does_not_busy_spin(self):
        """暂停且仍有排队任务时 worker 必须睡眠等待，而不是空转烧 CPU。

        回归：_take 在暂停时直接回 None，_run 又因「还有未终态任务」不能退出
        → 无休眠循环，实测 3s 墙钟烧 3s CPU。重启恢复未完成队列、批量中刷新
        /断连都会进入这个状态。
        """
        self.q.pause()
        self.q.submit(lambda ce: "a", label="a")
        self.q.submit(lambda ce: "b", label="b")
        wait_until(lambda: self.q._thread is not None and self.q._thread.is_alive(),
                   msg="worker not running")
        time.sleep(0.3)                           # 让 worker 进入等待
        t0 = time.process_time()
        time.sleep(1.0)
        cpu = time.process_time() - t0
        self.assertLess(cpu, 0.3, f"worker busy-spinning: {cpu:.2f}s CPU in 1.0s wall")
        self.assertEqual(sorted(self._states().values()), ["queued", "queued"])

        self.q.resume()                           # 恢复后照常执行
        wait_until(lambda: sorted(self._states().values()) == ["finished", "finished"],
                   msg="not finished after resume")


def with_lock(lk, fn, *a):
    with lk:
        return fn(*a)


if __name__ == "__main__":
    unittest.main()
