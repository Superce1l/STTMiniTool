/* ============================================================
   windowControls.js — 自绘标题栏（仅原生 WebView 窗口）
   ------------------------------------------------------------
   原生窗口去掉了系统标题栏（Win10 上它的颜色改不了，深色界面顶上横一条白），
   顶栏（#rail）兼任标题栏：
     • 顶栏空白处按下拖动 → POST /api/window {action:"drag-start"} 再逐段
       {action:"move", dx, dy}；最大化状态下开始拖 → 先还原并挪到指针下
       （与拖系统标题栏的手感一致），下一个 mousemove 重新取基准点
     • 空白处双击 → 最大化 / 还原
     • 右侧三个按钮 → 最小化 / 最大化 / 关闭（关闭走 WM_CLOSE，关窗拦截照常生效）
   非原生窗口（浏览器标签页、Edge fallback、mock）GET /api/window 回 native=false，
   这里直接返回，不挂 html.native，按钮不显示。四边缩放、阴影、Win + 方向键贴边、
   Alt+Space、Alt+F4 都是原生行为，不经本文件。
   ============================================================ */
const API = window.QwenAPI;

// 顶栏里这些元素自己要吃鼠标事件（标签 / 状态 / 窗口按钮），不算拖动区
const INTERACTIVE = "button, a, input, select, textarea, label, [role='button'], .status-dot";

export async function initWindowControls() {
  const rail = document.getElementById("rail");
  const box = document.getElementById("win-controls");
  if (!rail || !box) return false;

  let info;
  try { info = await API.getWindowInfo(); } catch (e) { info = null; }
  if (!info || !info.native) return false;

  document.documentElement.classList.add("native");
  box.hidden = false;
  const min = document.getElementById("win-min");
  const max = document.getElementById("win-max");
  const close = document.getElementById("win-close");

  // ── 最大化 / 还原图标与提示 ─────────────────────────────
  function setMax(on) {
    box.classList.toggle("maximized", !!on);
    if (!max) return;
    const t = window.I18N ? I18N.t(on ? "win.restore" : "win.max") : null;
    if (t) { max.title = t; max.setAttribute("aria-label", t); }
  }
  // 切语言时 i18n.apply 按 data-i18n-title 把提示写回「最大化」→ 最大化态下改回「还原」
  if (max) {
    new MutationObserver(() => {
      if (!box.classList.contains("maximized") || !window.I18N) return;
      const t = I18N.t("win.restore");
      if (t && max.title !== t) setMax(true);
    }).observe(max, { attributes: true, attributeFilter: ["title"] });
  }
  async function toggleMax() {
    try { const r = await API.windowAction("toggle-max"); if (r && r.ok) setMax(!!r.maximized); } catch (e) {}
  }
  min?.addEventListener("click", () => { API.windowAction("minimize").catch(() => {}); });
  max?.addEventListener("click", toggleMax);
  close?.addEventListener("click", () => { API.windowAction("close").catch(() => {}); });

  // 窗口状态也可能从别处改（Win + ↑/↓、任务栏预览）→ 尺寸一变就重新问一次
  let syncTimer = 0;
  async function syncMax() {
    try { const r = await API.getWindowInfo(); if (r && r.native) setMax(!!r.maximized); } catch (e) {}
  }
  window.addEventListener("resize", () => { clearTimeout(syncTimer); syncTimer = setTimeout(syncMax, 150); });
  setMax(!!info.maximized);

  // ── 拖动 ───────────────────────────────────────────────
  //  moved 之前不发任何请求：最大化窗口上点一下空白处不该把窗口还原，
  // 真的拖动起来（第一个非零 mousemove）才开始。
  let dragging = false, started = false, awaiting = false, rebase = false;
  let lastX = 0, lastY = 0, accX = 0, accY = 0, inFlight = false;

  function flush() {
    if (inFlight || (!accX && !accY)) return;
    const dx = accX, dy = accY;
    accX = 0; accY = 0; inFlight = true;
    API.windowAction("move", { dx, dy })
      .catch(() => {})
      .then(() => { inFlight = false; flush(); });       // 在途请求期间攒下的增量接着发
  }
  rail.addEventListener("mousedown", (e) => {
    if (e.button !== 0 || e.target.closest(INTERACTIVE)) return;
    e.preventDefault();                                   // 不选字、不把焦点挪到顶栏
    dragging = true; started = false; awaiting = false; rebase = false;
    lastX = e.screenX; lastY = e.screenY; accX = 0; accY = 0;
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const dx = e.screenX - lastX, dy = e.screenY - lastY;
    if (!dx && !dy) return;
    lastX = e.screenX; lastY = e.screenY;
    if (rebase) { rebase = false; return; }               // 窗口已挪到指针下：这一下只重设基准
    accX += dx; accY += dy;                               // 等窗口回应期间先攒着，第一下也不丢
    if (!started) {                                       // 第一下真的动了 → 先问窗口状态
      started = true; awaiting = true;
      API.windowAction("drag-start", { x: e.screenX, y: e.screenY })
        .then((r) => {
          awaiting = false;
          if (r && r.restored) { rebase = true; accX = 0; accY = 0; setMax(false); }
          else flush();
        })
        .catch(() => { awaiting = false; flush(); });
      return;
    }
    if (!awaiting) flush();
  });
  const end = () => { dragging = false; started = false; };
  window.addEventListener("mouseup", end);
  window.addEventListener("blur", end);
  rail.addEventListener("dblclick", (e) => {
    if (e.target.closest(INTERACTIVE)) return;
    toggleMax();
  });
  return true;
}
