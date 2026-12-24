/* ============================================================
   bridge.js — 统一前端桥接层 window.QwenAPI
   三版共享同一前端的关键：UI 只调用 QwenAPI.*，由本层检测并路由：
     • web  : 本机/局域网 HTTP（桌面 = 本机 server + Edge；端点 = LAN）
              方法打 /api/*，进度经 SSE /api/events 推回
     • mock : 纯展示（file:// 或无后端，回范例数据供设计预览）
   进度等长时间事件通过内建 event bus；web 模式由服务器以 SSE 推送，
   mock 模式自行模拟 —— UI 两者皆以 QwenAPI.on('progress', …) 接收。
   ============================================================ */
(function () {
  "use strict";

  // ── event bus ───────────────────────────────────────────
  const listeners = {};
  function on(ev, fn) { (listeners[ev] ||= new Set()).add(fn); return () => off(ev, fn); }
  function off(ev, fn) { listeners[ev]?.delete(fn); }
  function emit(ev, payload) { listeners[ev]?.forEach(fn => { try { fn(payload); } catch (e) { console.error(e); } }); }

  // 用户可见文案的 i18n 兜底：本文件先于 i18n.js 载入，但取文案的时机都在
  // load 之后（SSE 事件 / fetch 失败），届时 window.I18N 已就绪；无字典回退简中。
  function tr(key, fallback) { return (window.I18N && I18N.t(key)) || fallback; }

  let MODE = "mock";
  const KEY = new URLSearchParams(location.search).get("k") || "";
  const isHttp = () => location.protocol === "http:" || location.protocol === "https:";

  // HTTP 时探测 /health：有后端 → web；纯静态/无 API → 降级 mock。
  async function probeHttp() {
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 1500);
      const r = await fetch("/health", { signal: ctrl.signal, headers: authHeaders() });
      clearTimeout(t);
      return r.ok;
    } catch { return false; }
  }

  const ready = new Promise(resolve => {
    async function settle() {
      MODE = (isHttp() && await probeHttp()) ? "web" : "mock";
      console.info("[QwenAPI] transport =", MODE);
      if (MODE === "web") connectSSE();
      resolve(MODE);
    }
    if (document.readyState === "complete") setTimeout(settle, 0);
    else window.addEventListener("load", () => setTimeout(settle, 0), { once: true });
  });

  // ── web：SSE 进度/状态流式 ──────────────────────────────
  function connectSSE() {
    try {
      const es = new EventSource("/api/events" + (KEY ? "?k=" + encodeURIComponent(KEY) : ""));
      es.onmessage = e => {
        try { const m = JSON.parse(e.data); if (m && m.event) emit(m.event, m.payload); }
        catch { /* 心跳/注释行，略过 */ }
      };
      // 断线提示：EventSource 自带自动重连（此处不自写重连逻辑）。pct<0 表示
      // 非常规进度 → UI 只显示 status 文案；恢复（onopen）发空 status 撤掉提示。
      es.onerror = () => emit("progress", { pct: -1, status: tr("sse.reconnecting", "连接断开，正在重连…") });
      es.onopen = () => emit("progress", { pct: -1, status: "" });
    } catch (e) { console.warn("[QwenAPI] SSE 无法建立", e); }
  }

  // ── web：fetch 辅助 ─────────────────────────────────────
  function authHeaders(extra) {
    const h = Object.assign({}, extra || {});
    if (KEY) h["Authorization"] = "Bearer " + KEY;
    return h;
  }
  function withKey(path) { return KEY ? path + (path.includes("?") ? "&" : "?") + "k=" + encodeURIComponent(KEY) : path; }

  // ── 请求超时：挂起的请求不再让 UI 永远等待 ───────────────
  //   默认 30s；apiGet/apiPost 可传 opts.timeoutMs 覆盖，0 = 不设超时。
  //   放行长等待：/api/transcribe（上传+转录，分钟级）、/api/browse-folder、
  //   /api/browse-file（阻塞在原生对话框，直到用户关闭）。
  //   计时只罩到响应头：本地 server 响应体小、紧跟头到达；请求结束后才
  //   触发的 abort 是无害 no-op。SSE（EventSource）不走此路径。
  const DEFAULT_TIMEOUT_MS = 30000;
  // 转录（上传 + 推理）不设「固定分钟数」上限：耗时只取决于音频长度与机器速度。
  // 反馈 #4：53 分钟片子单跑约 25 分钟，同时开两个实例时被 GPU 争用拖过原先
  // 写死的 30 分钟线 → 前端 abort、后端仍在跑，界面报「请求超时」且拿不到产物。
  // 真正的控制面是 SSE 进度 + 「取消转换」按钮（服务端另有断连即取消）；
  // 这里的 6 小时只是「服务端静默死掉时 UI 别永远转圈」的兜底，正常撞不到。
  const TRANSCRIBE_TIMEOUT_MS = 6 * 60 * 60 * 1000;

  async function apiFetch(path, init, timeoutMs) {
    const ms = timeoutMs == null ? DEFAULT_TIMEOUT_MS : timeoutMs;
    if (!(ms > 0)) return fetch(withKey(path), init);   // 0 → 不设超时
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), ms);
    try {
      return await fetch(withKey(path), Object.assign({}, init, { signal: ctrl.signal }));
    } catch (e) {
      if (e && (e.name === "AbortError" || e.name === "TimeoutError"))
        throw new Error(tr("net.timeout", "请求超时"));   // 由调用方现有 catch 路径显示
      throw e;
    } finally {
      clearTimeout(t);
    }
  }

  async function apiGet(path, opts) {
    const r = await apiFetch(path, { headers: authHeaders() }, opts && opts.timeoutMs);
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }
  async function apiPost(path, body, opts) {
    const r = await apiFetch(path, {
      method: "POST", headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(body || {}),
    }, opts && opts.timeoutMs);
    if (!r.ok) {
      let msg = "HTTP " + r.status;
      try { msg = (await r.json()).error?.message || msg; } catch {}
      throw new Error(msg);
    }
    return r.json();
  }

  // ════════════════════════════════════════════════════════
  // 公开 API（web 打 /api/*；mock 回范例数据）
  // 桌面独有能力（pickFile）在 web/mock 回 null → UI 改用 <input> fallback
  // ════════════════════════════════════════════════════════
  const api = {
    on, off, _emit: emit,
    get mode() { return MODE; },
    ready,

    async getStatus() {
      if (MODE === "web") return apiGet("/api/status");
      return MOCK.status;
    },

    async pickFile() { return null; },            // 浏览器环境一律用 <input type=file>
    async loadHintTxt() { return null; },

    // 原生「选择文件夹」对话框（后端 tkinter）；取消/不支持 → {ok:false}
    // 对话框阻塞后端直到用户关闭 → 不设超时（用户在环）
    async browseFolder(start) {
      if (MODE === "web") { try { return await apiPost("/api/browse-folder", { start }, { timeoutMs: 0 }); } catch {} }
      return { ok: false, path: "" };
    },
    // 原生「选择文件」对话框（FFmpeg 可执行文件等；自选外部 GGUF 传 kind="gguf"）；同上不设超时
    async browseFile(start, kind) {
      if (MODE === "web") { try { return await apiPost("/api/browse-file", { start, kind: kind || "exe" }, { timeoutMs: 0 }); } catch {} }
      return { ok: false, path: "" };
    },
    // 自选外部 GGUF（issue #12）：{model, backend, aligner} → 写设置并选定该目录项
    // 校验不过时后端回 {ok:false, error}（HTTP 200），调用端据 ok 分支显示
    async setCustomModel(cfg) {
      if (MODE === "web") return apiPost("/api/custom-model", cfg || {});
      MOCK.modelOptions.current = { core: "CrispASR", model: "自定义外部 GGUF (CRISPASR)" };
      return { ok: true, core: "CrispASR", model: "自定义外部 GGUF (CRISPASR)",
               canLoadNow: true, identityChanged: true,
               message: "（展示模式）已记住自选模型，点「下载并加载模型」开始" };
    },

    // opts: {file, language, diarize, nSpeakers, align, hint}
    async transcribe(opts) {
      if (MODE === "web") return webTranscribe(opts);
      return mockTranscribe(opts);
    },
    async cancel() {
      if (MODE === "web") { try { await apiPost("/api/cancel", {}); } catch {} return true; }
      MOCK.cancelled = true; return true;
    },

    // ── 批量队列：上传即入队（后端串行执行，空闲自动开跑）──────────────
    //   {ok, jobId, queue}；进度与终态经 SSE event=queue 推送，不在这里等。
    async enqueue(opts) {
      if (MODE === "web") return webEnqueue(opts);
      return mockEnqueue(opts);
    },
    async queueStatus() {
      if (MODE === "web") { try { return await apiGet("/api/queue"); } catch {} }
      return mockQueueStatus();
    },
    async queueResult(id) {
      if (MODE === "web")
        return apiGet("/api/queue-result?id=" + encodeURIComponent(id));
      const r = _mockResults[id];
      if (!r) throw new Error(tr("queue.resultGone", "结果已过期"));
      return r;
    },
    // 任务输入音轨（后端归档保留）→ Blob；用于刷新/重启后仍能回放
    async queueAudio(id) {
      if (MODE !== "web") throw new Error(tr("queue.audioMissing", "音轨不可用"));
      const r = await apiFetch("/api/queue-audio?id=" + encodeURIComponent(id),
                               { headers: authHeaders() }, 0);   // 大文件不设超时
      if (!r.ok) throw new Error("HTTP " + r.status);
      return await r.blob();
    },
    async queueRetry(id) {
      if (MODE === "web") {
        try { return await apiPost("/api/queue-retry", { id }); }
        catch (e) { return { ok: false, error: (e && e.message) || String(e) }; }
      }
      return { ok: false, error: "mock 模式下不支持重试" };
    },
    async queueReorder(id, before) {
      if (MODE === "web") {
        try { return await apiPost("/api/queue-reorder", { id, before: before || "" }); }
        catch (e) { return { ok: false, error: (e && e.message) || String(e) }; }
      }
      const i = _mockJobs.findIndex(j => j.id === id);
      const k = before ? _mockJobs.findIndex(j => j.id === before) : -1;
      if (i >= 0) {
        const [job] = _mockJobs.splice(i, 1);
        k >= 0 ? _mockJobs.splice(k, 0, job) : _mockJobs.push(job);
      }
      return { ok: true, queue: mockQueueStatus() };
    },
    async queueCancel(id) {
      if (MODE === "web") {
        try { return await apiPost("/api/queue-cancel", { id }); }
        catch (e) { return { ok: false, error: (e && e.message) || String(e) }; }
      }
      const j = _mockJobs.find(x => x.id === id);
      if (j && j.state !== "finished") { j.state = "cancelled"; emit("queue", Object.assign({ kind: "cancelled" }, j)); }
      return { ok: !!j };
    },
    async queuePause() {
      if (MODE === "web") { try { return await apiPost("/api/queue-pause", {}); } catch {} }
      return { ok: true, queue: mockQueueStatus() };
    },
    async queueResume() {
      if (MODE === "web") { try { return await apiPost("/api/queue-resume", {}); } catch {} }
      return { ok: true, resumed: 0, queue: mockQueueStatus() };
    },
    async queueClearFinished() {
      if (MODE === "web") { try { return await apiPost("/api/queue-clear", {}); } catch {} }
      for (let i = _mockJobs.length - 1; i >= 0; i--) {
        if (!["queued", "running", "paused"].includes(_mockJobs[i].state)) _mockJobs.splice(i, 1);
      }
      return { ok: true, queue: mockQueueStatus() };
    },
    // 录音开始/结束 → 同步给后端（关窗确认依据之一）；失败不影响录音
    async recordState(on) {
      if (MODE === "web") { try { await apiPost("/api/record-state", { on: !!on }); } catch {} }
      return true;
    },
    // 用户已确认关闭 → 请求后端结束进程（浏览器/Edge 模式下关窗不经过 pywebview）
    async shutdown() {
      if (MODE === "web") { try { await apiPost("/api/shutdown", {}); } catch {} }
      return true;
    },

    async openOutputDir() {
      if (MODE === "web") { try { await apiPost("/api/open-output", {}); } catch {} return true; }
      return false;
    },
    async checkUpdate() {
      // 后端真实比对 GitHub 最新 release；ok=false 含网络失败原因
      if (MODE === "web") { try { return await apiPost("/api/check-update", {}); } catch {} }
      return { ok: false, url: "", error: "未配置更新来源" };
    },
    // 转录历史：subtitles/ 目录最近产出（新→旧）；load 按文件名回填 segments
    async listHistory() {
      if (MODE === "web") { try { return await apiGet("/api/history"); } catch {} }
      return { items: [] };
    },
    async loadHistory(name) {
      if (MODE === "web") {
        try { return await apiPost("/api/history-load", { name }); }
        catch (e) { return { ok: false, error: (e && e.message) || String(e) }; }
      }
      return { ok: false, error: "history unavailable in mock mode" };
    },
    // 删除一个历史字幕文件（Windows 到回收站）；返回 {ok, recycled}
    async deleteHistory(name) {
      if (MODE === "web") {
        try { return await apiPost("/api/history-delete", { name }); }
        catch (e) { return { ok: false, error: (e && e.message) || String(e) }; }
      }
      return { ok: false, error: "history unavailable in mock mode" };
    },

    async listDevices() {
      if (MODE === "web") return apiGet("/api/devices");
      return MOCK.devices;
    },
    // CrispASR 推理加速版本（Vulkan / CUDA / CPU）：检测硬件 → 给推荐 + 菜单
    async getAccel() {
      if (MODE === "web") return apiGet("/api/accel");
      // mock：加速版本只对 CrispASR 引擎有意义——依当前模型所属 backend 返回
      const cur = MOCK.modelOptions.current;
      const coreObj = MOCK.modelOptions.cores.find(c => c.label === cur.core);
      const be = coreObj && coreObj.models[0] && coreObj.models[0].backend;
      if (be !== "crispasr") {
        return { ok: true, applicable: false, engine: be || "openvino", options: [],
                 selected: null, recommended: null, reason: "", hardware: null,
                 installed: null, latest: "0.8.32", needsDownload: false };
      }
      return MOCK.accel;
    },
    async setAccel(variant) {
      if (MODE === "web") return apiPost("/api/accel", { variant });
      MOCK.accel.selected = variant;
      return { ok: true, variant, restartRequired: false,
               message: "（展示模式）已记住加速版本，点「下载并加载模型」时会一并取得" };
    },
    async setBackend(id) {
      if (MODE === "web") return apiPost("/api/backend", { index: id });
      return true;
    },
    async getModelOptions() {
      if (MODE === "web") return apiGet("/api/model-options");
      return MOCK.modelOptions;
    },
    async setModel(core, model) {
      if (MODE === "web") return apiPost("/api/model", { core, model });
      MOCK.modelOptions.current = { core, model };   // mock：让 getAccel 依最新引擎联动
      return { ok: true, core, model, arch: "（mock）", restartRequired: false, canLoadNow: true,
               message: `（展示模式）已选「${core} · ${model}」，点「下载并加载模型」开始` };
    },
    // 首次选定模型 → 就地下载并加载（进度走 SSE "progress"，完成走 "status"）
    // opts.allowUnverifiedOnce：上一次加载因「证书不受信任」失败，使用者在横幅上
    // 选了「仅此一次」——这一次加载不验证证书（后端线程局部、不写设置）。
    async startLoad(opts) {
      if (MODE === "web") return apiPost("/api/load", { allowUnverifiedOnce: !!(opts && opts.allowUnverifiedOnce) });
      // mock：模拟加载完成（loadDone 与真实后端的终局事件同形）
      setTimeout(() => { MOCK.status.modelReady = true; emit("status", { modelReady: true, loadDone: true }); }, 1200);
      return { ok: true, loading: true };
    },
    async getLanguages() {
      if (MODE === "web") return apiGet("/api/languages");
      return MOCK.languages;
    },
    async getHealthCheck() {
      if (MODE === "web") return apiGet("/api/health-check");
      return MOCK.health;
    },

    // 自绘标题栏（原生 WebView 窗口）：顶栏的最小化 / 最大化 / 关闭 / 拖动。
    // 浏览器与 mock 没有原生窗口 → native=false，调用一律回 ok=false（页面不显示按钮）。
    async getWindowInfo() {
      if (MODE === "web") { try { return await apiGet("/api/window", { timeoutMs: 4000 }); } catch (e) {} }
      return { native: false, maximized: false };
    },
    async windowAction(action, extra) {
      if (MODE !== "web") return { ok: false, native: false };
      return apiPost("/api/window", Object.assign({ action }, extra || {}), { timeoutMs: 4000 });
    },

    async getSettings() {
      if (MODE === "web") return apiGet("/api/settings");
      return MOCK.settings;
    },
    async setSettings(patch) {
      if (MODE === "web") return apiPost("/api/settings", patch);
      Object.assign(MOCK.settings, patch); return MOCK.settings;
    },
  };

  // ── web 入队：POST /api/enqueue（multipart 上传 → job spool）──────
  //   与 webTranscribe 的区别：请求只等「上传 + 入队」，不等转录完成，
  //   因此不再有「长请求被前端超时/断连打断」的问题；结果经 SSE 回推。
  async function webEnqueue(opts) {
    if (!opts.file) throw new Error(tr("file.pickFirst", "请先选择文件"));
    const fd = new FormData();
    fd.append("file", opts.file, opts.file.name);
    if (opts.language) fd.append("language", opts.language);
    fd.append("align", opts.align ? "1" : "0");
    fd.append("diarize", opts.diarize ? "1" : "0");
    if (opts.nSpeakers && opts.nSpeakers !== "auto") fd.append("n_speakers", String(opts.nSpeakers));
    if (opts.hint) fd.append("hint", opts.hint);
    emit("progress", { pct: 2, status: tr("file.uploading", "上传中…") });
    // 大文件上传本身可能几分钟（几百 MB ~ 数 GB），沿用长超时；入队即返回。
    const r = await apiFetch("/api/enqueue",
      { method: "POST", body: fd, headers: authHeaders() }, TRANSCRIBE_TIMEOUT_MS);
    if (!r.ok) {
      let msg = "HTTP " + r.status;
      try { msg = (await r.json()).error?.message || msg; } catch {}
      throw new Error(msg);
    }
    return r.json();   // {ok, jobId, queue}
  }

  // ── web 转录：POST /api/transcribe（进度走 SSE）──────────
  async function webTranscribe(opts) {
    if (!opts.file) throw new Error(tr("file.pickFirst", "请先选择文件"));
    const fd = new FormData();
    fd.append("file", opts.file, opts.file.name);
    if (opts.language) fd.append("language", opts.language);
    fd.append("align", opts.align ? "1" : "0");
    fd.append("diarize", opts.diarize ? "1" : "0");
    if (opts.nSpeakers && opts.nSpeakers !== "auto") fd.append("n_speakers", String(opts.nSpeakers));
    if (opts.hint) fd.append("hint", opts.hint);
    // 录音页逐段上传：后端据此走常驻识别服务（模型只加载一次），
    // 并跳过「每段落一个字幕文件」的产物路径
    if (opts.realtime) fd.append("realtime", "1");
    emit("progress", { pct: 3, status: tr("file.uploading", "上传中…") });
    // 上传 + 转录是分钟级长任务（进度经 SSE 推送）；不发固定分钟数上限，
    // 见 TRANSCRIBE_TIMEOUT_MS 处的说明。
    //
    // 传输层失败（连接被重置 / 超时 abort）时这里不再补发全局 /api/cancel。
    // 那是「界面已报错、后端还在烧 GPU」（反馈 #4/#5）的旧补救，但现在会误伤：
    // /api/cancel 取消的是「当前正在跑的任务」，不是「这次请求的任务」——录音
    // 分段上传一失败，后台队列里正在跑的那个半小时的长片就被一并取消了。
    // 服务端已有断连看门狗（webview_server._transcribe 每秒探测连接，断了即按
    // jobId 取消该请求自己的任务），请求没送到的情况则本来就没有任务可取消。
    const r = await apiFetch("/api/transcribe",
      { method: "POST", body: fd, headers: authHeaders() }, TRANSCRIBE_TIMEOUT_MS);
    if (!r.ok) {
      let msg = "HTTP " + r.status;
      try { msg = (await r.json()).error?.message || msg; } catch {}
      throw new Error(msg);
    }
    return r.json();   // {segments, srtPath}
  }

  // ════════════════════════════════════════════════════════
  // mock：纯展示数据（让设计稿在浏览器中完全可互动）
  // ════════════════════════════════════════════════════════
  const MOCK = {
    cancelled: false,
    status: { modelReady: true, backend: "GPU · CRISPASR（Vulkan）", device: "NVIDIA GeForce RTX", version: "webview 0.1", appName: "语音识别小工具", hasAnyModel: false, selectedReady: false },
    settings: { scale: 100, format: "srt", vocab: "off", mirror: "", ffmpeg: "", theme: "dark", uiLang: "简体中文", faQuant: "q5", tlsInsecure: false },
    accel: {
      ok: true, applicable: true, engine: "crispasr",
      selected: "vulkan", recommended: "vulkan",
      reason: "（展示模式）检测到 NVIDIA 显卡。默认仍用 Vulkan（仅 34 MB、实测速度接近）。",
      latest: "0.8.32", installed: { version: "0.8.32", variant: "vulkan" }, needsDownload: false,
      hardware: { gpus: [{ vendor: "nvidia", name: "NVIDIA GeForce RTX 4070", vram_mb: 8192 }] },
      options: [
        { key: "vulkan", label: "Vulkan（通用 GPU）", size_mb: 34, recommended: true, suitable: true, note: "",
          desc: "NVIDIA / AMD / Intel 通吃，体积最小。" },
        { key: "cuda13", label: "CUDA 13（NVIDIA 新驱动）", size_mb: 484, recommended: false, suitable: true, note: "",
          desc: "NVIDIA 专用，自带 CUDA 13 runtime。" },
        { key: "cuda12", label: "CUDA 12（NVIDIA 专用）", size_mb: 690, recommended: false, suitable: true,
          note: "驱动版本建议改用另一个 CUDA 版本", desc: "NVIDIA 专用，自带 CUDA 12 runtime。" },
        { key: "cpu", label: "CPU（纯处理器）", size_mb: 8, recommended: false, suitable: true, note: "",
          desc: "完全不碰显卡。" },
        { key: "cpu-legacy", label: "CPU 兼容版（无 AVX2 的老 CPU）", size_mb: 8, recommended: false,
          suitable: true, note: "只有在一般 CPU 版闪退时才需要", desc: "给不支持 AVX2 的老处理器。" },
      ],
    },
    devices: {
      devices: [
        { kind: "cpu", name: "AMD Ryzen 5 9600X 6-Core", note: "使用中" },
        { kind: "gpu", name: "NVIDIA GeForce RTX 4070", note: "8.0 GB 可用" },
      ],
      diag: { level: "info", text: "（展示数据）GPU 由 CrispASR 检测；实机会列出可用的独立显卡与可用内存。" },
    },
    modelOptions: {
      cores: [
        { label: "OpenVINO", models: [
          { label: "Qwen3-ASR-0.6B", backend: "openvino", arch: "CPU · OpenVINO INT8", note: "" },
          { label: "Qwen3-ASR-1.7B INT8", backend: "openvino", arch: "CPU · OpenVINO INT8", note: "" },
        ]},
        { label: "CrispASR", models: [
          { label: "Qwen3-ASR-1.7B Q4 (CRISPASR/Vulkan)", backend: "crispasr", arch: "GPU · CRISPASR（Vulkan）", note: "" },
          { label: "Qwen3-ASR-1.7B Q8 (CRISPASR/Vulkan)", backend: "crispasr", arch: "GPU · CRISPASR（Vulkan）", note: "" },
          { label: "Qwen3-ASR-1.7B 日语动漫 Q4 (CRISPASR)", backend: "crispasr", arch: "GPU · CRISPASR（Vulkan）", note: "" },
          { label: "Qwen3-ASR-1.7B 日语动漫 Q8 (CRISPASR)", backend: "crispasr", arch: "GPU · CRISPASR（Vulkan）", note: "" },
          { label: "FireRedASR2-AED Q4 (CRISPASR)", backend: "crispasr", arch: "GPU · CRISPASR（Vulkan）", note: "" },
          { label: "FireRedASR2-AED Q8 (CRISPASR)", backend: "crispasr", arch: "GPU · CRISPASR（Vulkan）", note: "" },
        ]},
      ],
      current: { core: "OpenVINO", model: "Qwen3-ASR-0.6B" },
      activeArch: "CPU · OpenVINO INT8",
    },
    languages: {
      languages: [
        { label: "自动检测", value: "" }, { label: "Chinese", value: "Chinese" },
        { label: "English", value: "English" }, { label: "Japanese", value: "Japanese" },
        { label: "Korean", value: "Korean" }, { label: "Cantonese", value: "Cantonese" },
      ],
    },
    health: {
      summary: { red: 0, yellow: 3, ok: true }, activeBackend: "openvino",
      cores: [
        { label: "OpenVINO（CPU：Qwen）", backend: "openvino", items: [
          { key: "model", label: "ASR 模型（0.6B）", status: "green", detail: "已下载" },
          { key: "vad", label: "语音分段 VAD（silero）", status: "green", detail: "已内建" },
          { key: "fa", label: "时间轴对齐 FA", status: "yellow", detail: "未下载（约 939MB，启用对齐时下载）" },
        ]},
        { label: "CRISPASR（Vulkan：Qwen + Cohere + FireRedASR2）", backend: "crispasr", items: [
          { key: "core", label: "CrispASR 核心（crispasr.exe）", status: "green", detail: "已下载" },
          { key: "qwen", label: "Qwen3-ASR-1.7B 模型（Q8）", status: "yellow", detail: "未下载（启用时下载）" },
          { key: "firered2", label: "FireRedASR2-AED 模型（Q4）", status: "yellow", detail: "未下载（启用时下载）" },
          { key: "fa", label: "时间轴对齐 FA（aligner gguf Q5）", status: "green", detail: "已下载" },
        ]},
      ],
      shared: [
        { key: "ffmpeg", label: "FFmpeg（视频抽音轨用）", status: "green", detail: "已检测：C:/ffmpeg/ffmpeg.exe" },
        { key: "diar_shared", label: "说话者分离模型（共享）", status: "yellow", detail: "未下载（启用分离时自动下载）" },
      ],
    },
    segments: [
      { start: 3.0, end: 7.2, speaker: 1, text: "大家好，今天我们来聊聊本地语音识别这个主题。" },
      { start: 7.4, end: 11.8, speaker: 2, text: "对啊，最吸引我的是数据完全不用上传云端，隐私有保障。" },
      { start: 12.0, end: 16.5, speaker: 1, text: "没错，而且这套支持说话者分离，会议记录整理起来特别方便。" },
      { start: 16.8, end: 21.0, speaker: 2, text: "时间轴对齐也很实用，字幕可以直接导出成 SRT 或纯文本。" },
      { start: 21.3, end: 26.0, speaker: 1, text: "如果显卡兼容，用 GPU 核心速度会再快上好几倍。" },
      { start: 26.2, end: 31.0, speaker: 2, text: "那我们下半段就来实际示范一次完整的转录流程吧。" },
    ],
  };

  // mock 字级：把每行文字（去标点）平均洒进该行时间，近似 FA 字级时间轴，
  // 让卡拉OK模式在纯展示（file:// / 无后端）下也能完整预览。真实后端回的
  // words 为 FA 不等距时间，但前端渲染只读 words → mock 与实机同一条路径。
  MOCK.segments.forEach(s => {
    const chars = [...s.text].filter(c => !"，。？！；：、…—·".includes(c));
    const dur = chars.length ? (s.end - s.start) / chars.length : 0;
    s.words = chars.map((ch, i) => ({
      start: s.start + i * dur, end: s.start + (i + 1) * dur, text: ch,
    }));
  });

  async function mockTranscribe() {
    MOCK.cancelled = false;
    const steps = [
      [12, "加载音讯…"], [25, "语音分段（VAD）…"], [44, "识别中 · 第 3/8 段"],
      [68, "识别中 · 第 5/8 段"], [86, "时间轴对齐…"], [100, "完成"],
    ];
    for (const [pct, status] of steps) {
      if (MOCK.cancelled) throw new Error("已取消");
      await sleep(420);
      emit("progress", { pct, status });
    }
    return { segments: MOCK.segments, srtPath: "subtitles/B.srt" };
  }
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  // ── mock 队列：让「展示模式」也能看到排队→运行→完成的全流程 ──────────
  const _mockJobs = [];
  const _mockResults = {};
  let _mockSeq = 0;
  const _MOCK_ACTIVE = new Set(["queued", "running", "paused"]);

  function mockQueueStatus() {
    const cur = _mockJobs.find(j => j.state === "running");
    return { jobs: _mockJobs.map(j => Object.assign({}, j)),
             current: cur ? cur.id : null, paused: false };
  }

  async function mockEnqueue(opts) {
    const id = "mock" + (++_mockSeq);
    const name = (opts.file && opts.file.name) || ("样本" + _mockSeq + ".wav");
    const job = { id, label: name, state: "queued", error: null, pct: 0, status: "",
                  meta: { name, size: (opts.file && opts.file.size) || 0 }, hasResult: false };
    _mockJobs.push(job);
    emit("queue", Object.assign({ kind: "queued" }, job));
    (async () => {
      await sleep(500);
      job.state = "running";
      emit("queue", Object.assign({ kind: "started" }, job));
      try {
        const res = await mockTranscribe(opts);
        _mockResults[id] = res;
        Object.assign(job, { state: "finished", pct: 100, hasResult: true });
        emit("queue", Object.assign({ kind: "finished" }, job));
      } catch (e) {
        Object.assign(job, { state: "failed", error: String(e && e.message || e) });
        emit("queue", Object.assign({ kind: "failed" }, job));
      }
    })();
    return { ok: true, jobId: id, queue: mockQueueStatus() };
  }

  window.QwenAPI = api;
})();
