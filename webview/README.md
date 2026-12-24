# webview/ — 共用前端（语音识别）

WebView 版（本分支唯一主线）与纯设计预览共用**同一份**前端界面。
设计方向：「仪器台」——冷灰石墨的仪器面板，结构＝墨色、活动＝冷光（signal，
唯一彩色出口）、状态＝语义色；没有阴影/渐变/彩色光晕，层级靠发丝线、五级底色
台阶与留白。**深色为默认主题**，浅色「冷白」由设置切换。完整规范（token、原则、
逐视图改动、组件对照、落地步骤）见 [`docs/design/DESIGN.md`](../docs/design/DESIGN.md)，
可点击原型见 `docs/design/prototype.html`。

## 结构

```
webview/
├── index.html        壳 + 视图（音频 / 录制 / 模型 / 设置）；顶栏导航 rail（兼自绘标题栏 + 窗口按钮）
├── css/
│   ├── app.css       设计系统「仪器台」：:root 深色 token、[data-theme="light"] 浅色覆盖、组件、容器查询
│   └── fonts.css     @font-face（生成物，勿手改；见下「字体」）
├── fonts/            字体文件 woff2 ×110（约 4.4 MB）+ OFL 许可文本（生成物）
├── favicon.ico/.png  标签页图标（由 assets/make_icon.py 生成，与程序图标同一几何）
└── js/
    ├── bridge.js     window.QwenAPI 统一桥接层（传输抽象 + event bus + 请求超时）
    ├── i18n.js       界面语言（简体中文 / English）
    ├── main.js       ESM 入口：import 编排 + boot()
    ├── state.js      跨视图共享状态容器（curSegs / speakerNames / REC / 搜索 …）
    ├── util.js       纯工具（DOM 简写 / 字幕时间格式 / 撤销栈 / 虚拟窗口 / 卡拉OK游标）
    ├── appCore.js    应用核心（音频页 / 字幕编辑与渲染 / 波形 / 录制 / 设置 / 历史）
    ├── windowControls.js  自绘标题栏：顶栏拖动 / 双击最大化 / 最小化·最大化·关闭按钮（仅原生窗口）
    └── views/
        └── modelView.js   模型页视图（自检 / 引擎模型选择 / 加速版本 / 加载协调）
```

> `bridge.js` / `i18n.js` 保持经典脚本（挂全局 `window.QwenAPI` / `window.I18N`），
> 其余为 **ES modules**（`<script type="module" src="js/main.js">`）。
> import 图无环单向：`main → state → util → views/modelView → appCore → windowControls`，
> 视图模块对 appCore 的反向导航经 `state.gotoView` 回调（零反向 import）。

## 自绘标题栏（原生窗口）

原生 WebView 窗口不带系统标题栏——Win10 上那条系统标题栏的颜色改不了，深色界面顶上
永远横一条白。`app_webview.py` 在窗口放出来之前把 `WS_CAPTION` 去掉（四边缩放、阴影、
贴边分屏、Alt+Space、Alt+F4 仍是原生行为），页面顶栏兼任标题栏：

| 页面行为 | 请求 | 窗口动作 |
|---|---|---|
| 顶栏空白处拖动 | `POST /api/window` `drag-start` → 逐段 `move {dx, dy}` | 平移；最大化态下先还原并挪到指针下 |
| 空白处双击 / 最大化按钮 | `toggle-max` | 最大化 / 还原（最大化矩形钳到任务栏以外） |
| 最小化 / 关闭按钮 | `minimize` / `close` | 系统消息；关闭照常经过「有任务在跑」拦截 |

`GET /api/window` 回 `native:false`（浏览器标签页、Edge fallback、局域网端点）时不挂
`html.native`，窗口按钮不显示。

## 架构：本机服务器 + 浏览器渲染（同 Eel / flaskwebgui，但纯标准库）

不直接依赖 pywebview 的 js_api（其 Windows pythonnet 后端有序列化递归 bug，
且 EXE 内要打包 .NET）。前端完全通过 HTTP/SSE 与 server 沟通。

| 后端文件 | 角色 |
|---|---|
| `webview_backend.py` | 与窗口/传输无关的业务逻辑（status/settings/devices/accel/transcribe），重用 app.py 的 OpenVINO ASREngine；自绘标题栏的窗口操作经它转给 app_webview |
| `webview_server.py`  | stdlib HTTP：serve 本文件夹 + `/api/*` + SSE `/api/events`；只绑 127.0.0.1 |
| `app_webview.py`     | 起 server → 后台加载模型 → 原生 WebView2 窗口（pywebview 只加载网址；去掉系统标题栏、挂程序图标；WebView2 不可用时回退 Edge `--app` → 默认浏览器）→ 等关闭收 server |

## 主要视图

| 视图 | 说明 |
|---|---|
| 音频转字幕 | 取景框式拖放区 → 规格行参数 → 转录 → 吸顶波形台 + 字幕账本（账本行：时间码 / 说话者 / 正文，悬停出编辑·拆分；卡拉OK逐字模式）|
| 录制转换 | 录制台（44px 等宽计时 + 电平 + 描边录音钮），浏览器 MediaRecorder + 停顿检测，分段实时识别 |
| 模型与设备 | 两栏检查单：侧栏设备 + 系统自检，主栏引擎双选卡 / 模型 / 加速版本行 / 加载 |
| 设置 | 纯行列表：界面缩放、输出格式、外观主题（深色默认）、界面语言、模型下载位置、对齐精度、HF 镜像、FFmpeg 路径 |

> 2.1.0 起：批次识别与端点服务（LAN API / QR / Cloudflare）已移除；
> 简繁词汇转换设置已移除（引擎固定输出简体）。

## bridge.js 传输检测

| 条件 | 模式 | 传输 |
|---|---|---|
| HTTP 且 `/health` 回 200 | `web` | `/api/*`（本机 server）；进度经 SSE `/api/events` |
| 其余（含纯静态服务器 / file://）| `mock` | 内置范例数据（设计预览） |

UI 只调用 `QwenAPI.transcribe()` 等抽象方法。文件选择走浏览器原生
`<input type=file>` → 以 multipart 上传到本机 server。

## 字体：随程序内置

Space Grotesk（标题）、Noto Sans SC（正文）、Space Mono（等宽）三套字体都在 `fonts/` 里，
不再从 fonts.googleapis.com 现取——离线可用，首屏也不受外网影响。三套均为
SIL OFL 1.1，许可文本在 `fonts/OFL-*.txt`。

`css/fonts.css` 与 `fonts/` 都是生成物，不要手改。更新字体（需联网）：

```bash
python scripts/fetch_fonts.py     # 向 Google Fonts CSS API 取当前版本，重写这两处
```

CJK 按 Google 的切片原样保留（Noto Sans SC 101 片）：浏览器只加载页面上实际出现的
字符所在的切片。`tests/test_local_fonts.py` 守住「样式表引用的文件都在、页面不再
引用外网字体」。

## 本地预览（纯设计，无后端）

```bash
python -m http.server 8777 --bind 127.0.0.1   # 于 webview/ 下执行
# 开 http://127.0.0.1:8777/index.html → /health 探测失败 → 自动 mock 模式
```

## 实机运行

```bash
python app_webview.py          # 起本机 server + 加载模型 + WebView2 窗口
# 调试：python webview_server.py 固定起在 :8765，再用浏览器开
```
