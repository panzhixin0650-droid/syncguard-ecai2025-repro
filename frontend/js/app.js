/* SyncGuard · Claude Studio — mode router, global export & keyboard shortcuts */
window.SG = window.SG || {};

(function (SG) {
  const MODES = {
    editor: () => SG.renderEditorView,
    batch: () => SG.renderBatchView,
    benchmarks: () => SG.renderBenchmarksView,
    localize: () => SG.renderLocalizeView,
    improve: () => SG.renderImproveView,
    arch: () => SG.renderArchView,
    about: () => SG.renderAboutView,
  };
  const TITLES = {
    editor: "现场演示 · SyncGuard 音频隐形水印工作台",
    batch: "方法对比 · SyncGuard 音频隐形水印工作台",
    benchmarks: "论文完整数据 · SyncGuard 音频隐形水印工作台",
    localize: "滑窗定位 · SyncGuard 音频隐形水印工作台",
    improve: "方法改进 · SyncGuard 音频隐形水印工作台",
    arch: "原理解析 · SyncGuard 音频隐形水印工作台",
    about: "关于我们 · SyncGuard 音频隐形水印工作台",
  };
  let activeMode = "editor";
  SG.viewGen = 0;

  function navigate(key) {
    const mapped = key === "lab" ? "improve" : key;
    const mode = MODES[mapped] ? mapped : "editor";
    ++SG.viewGen;
    if (SG.cleanupEditor) SG.cleanupEditor();
    if (SG.cleanupLocalize) SG.cleanupLocalize();
    activeMode = mode;
    if (mode !== "editor") SG.audio.pause();
    document.querySelectorAll("#mode-tabs .mode-tab").forEach(btn => {
      const isActive = btn.dataset.view === mode;
      btn.classList.toggle("active", isActive);
      if (isActive) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });
    document.title = TITLES[mode];
    const root = document.getElementById("workspace-root");
    root.innerHTML = "";
    MODES[mode]()(root);
    root.scrollTop = 0;
    const scroller = root.querySelector(".os-page, .nle-editor, .page");
    if (scroller) scroller.scrollTop = 0;
    if (window.location.hash !== "#" + mode) {
      try { history.replaceState(null, "", "#" + mode); }
      catch (_) { window.location.hash = "#" + mode; }
    }
  }

  async function boot() {
    document.querySelectorAll("#mode-tabs .mode-tab").forEach(btn => {
      btn.addEventListener("click", () => navigate(btn.dataset.view));
    });
    document.getElementById("global-export").addEventListener("click", () => {
      if (SG.state.activeSession) {
        SG.downloadDataUrl(SG.state.activeSession.marked_wav, `syncguard_${SG.state.activeSession.source}.wav`);
      }
    });
    const dlg = document.getElementById("lightbox");
    document.getElementById("lb-close").addEventListener("click", () => dlg.close());
    dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });
    window.addEventListener("hashchange", () => navigate(window.location.hash.slice(1)));
    window.addEventListener("keydown", e => {
      if (e.code === "Space" && activeMode === "editor" && !/INPUT|SELECT|TEXTAREA|BUTTON/.test(document.activeElement.tagName)) {
        e.preventDefault();
        SG.audio.toggle();
      }
    });

    const root = document.getElementById("workspace-root");
    root.innerHTML = `<div class="boot-state">
      <div class="boot-card">
        <div class="boot-spinner" aria-hidden="true"></div>
        <h2>正在连接 SyncGuard 推理引擎</h2>
        <p>加载冻结模型权重与 2,620 句全量评测指标…</p>
      </div>
    </div>`;
    try {
      await SG.loadInitial();
      navigate(window.location.hash.slice(1) || "editor");
    } catch (err) {
      root.innerHTML = `<div class="boot-state">
        <div class="boot-card boot-error">
          <div class="boot-icon" aria-hidden="true">!</div>
          <h2>后端连接失败</h2>
          <p>${SG.escHtml(err.message)}</p>
          <p>请先启动本地推理服务：<br /><code>../.venv/bin/python frontend/server.py --ui-dir frontend_claude</code></p>
        </div>
      </div>`;
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})(window.SG);
