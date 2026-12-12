/* SyncGuard · Claude Studio — API client, live status bar, escaping & bit helpers */
window.SG = window.SG || {};

(function (SG) {
  SG.state = {
    health: null,
    metrics: null,
    samples: [],
    activeSession: null,
    lastAttack: null,
    lastSweep: null,
    lastLocalize: null,
  };

  SG.escHtml = function (str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  };

  SG.textToBits32 = function (str) {
    const clean = (str || "SG25").slice(0, 4).padEnd(4, " ");
    const bits = [];
    for (let i = 0; i < 4; i++) {
      const code = clean.charCodeAt(i) & 0xff;
      for (let b = 7; b >= 0; b--) bits.push((code >> b) & 1);
    }
    return bits;
  };

  SG.bits32ToChars = function (bits) {
    const chars = [];
    for (let i = 0; i < 4; i++) {
      let val = 0;
      for (let b = 0; b < 8; b++) val = (val << 1) | (bits && bits[i * 8 + b] ? 1 : 0);
      chars.push(val >= 32 && val <= 126 ? String.fromCharCode(val) : "·");
    }
    return chars;
  };

  SG.bits32ToText = function (bits) { return SG.bits32ToChars(bits).join(""); };

  SG.bits32ToHex = function (bits) {
    if (!bits || bits.length !== 32) return "0x00000000";
    let hex = "0x";
    for (let i = 0; i < 32; i += 4) {
      const nib = (bits[i] << 3) | (bits[i + 1] << 2) | (bits[i + 2] << 1) | bits[i + 3];
      hex += nib.toString(16).toUpperCase();
    }
    return hex;
  };

  SG.randomBits32 = function () {
    return Array.from({ length: 32 }, () => (Math.random() < 0.5 ? 0 : 1));
  };

  SG.fmtTime = function (sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
  };

  SG.mean = function (values) {
    const list = (values || []).filter(v => Number.isFinite(v));
    return list.length ? list.reduce((a, b) => a + b, 0) / list.length : 0;
  };

  SG.toast = function (msg) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(SG._toastTimer);
    SG._toastTimer = setTimeout(() => { el.hidden = true; }, 3200);
  };

  SG.assetUrl = function (path) {
    return (window.SG_STATIC_ASSETS && window.SG_STATIC_ASSETS[path]) || path;
  };

  SG.openLightbox = function (src, title, caption) {
    const dlg = document.getElementById("lightbox");
    if (!dlg) return;
    document.getElementById("lb-title").textContent = title || "实验图表";
    document.getElementById("lb-img").src = SG.assetUrl(src);
    document.getElementById("lb-img").alt = title || "";
    document.getElementById("lb-caption").textContent = caption || "";
    if (!dlg.open) dlg.showModal();
  };

  function resolveStaticAttackSpec(attackType, param) {
    if (attackType === "clean") return "clean";
    if (attackType === "noise") return `noise_${Number(param != null ? param : 20).toFixed(2)}`;
    if (attackType === "mp3" || attackType === "lowpass" || attackType === "requant" || attackType === "jitter") {
      return `${attackType}_${parseInt(param, 10)}`;
    }
    if (attackType === "tsm" || attackType === "ps" || attackType === "amplitude") {
      return `${attackType}_${Number(param).toFixed(3)}`;
    }
    if (attackType === "crop") {
      const ratio = typeof param === "object" && param ? Number(param.ratio ?? 0.3) : Number(param ?? 0.3);
      const pos = typeof param === "object" && param && param.position ? param.position : "middle";
      return `crop_${ratio.toFixed(3)}_${pos}`;
    }
    if (attackType === "resample") return `resample_${Number(param)}`;
    return String(attackType || "clean");
  }

  SG.apiGet = async function (path) {
    const res = await fetch(path, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  };

  SG.apiPost = async function (path, body) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  };

  SG.downloadDataUrl = function (dataUrl, filename) {
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    if (typeof dataUrl === "string" && dataUrl.startsWith("blob:")) {
      setTimeout(() => URL.revokeObjectURL(dataUrl), 1500);
    }
  };

  function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  }

  /** Bottom status bar + top-right status pill, entirely derived from /api/health and /api/metrics. */
  SG.applyStatusBar = function () {
    const { health, metrics } = SG.state;
    const pill = document.getElementById("health-indicator");
    const label = document.getElementById("health-label");
    const dot = document.getElementById("status-dot");
    const live = !!(health && health.status === "live");

    if (pill) pill.classList.toggle("live", live);
    if (label) label.textContent = live ? "模型实时就绪" : "模型未连接";
    if (dot) dot.classList.toggle("live", live);

    if (live) {
      setText("status-conn", "后端在线 · 模型实时就绪");
      const sha = String(health.checkpoint_sha256 || "");
      const stepK = health.training_step ? `${Math.round(health.training_step / 1000)}k` : "—";
      setText("status-checkpoint", `v4 EMA-${stepK} · ${sha ? sha.slice(0, 8) : "—"}`);
      const sr = health.sample_rate ? `${(health.sample_rate / 1000).toFixed(2)} kHz` : "22.05 kHz";
      setText("status-device", `${health.device || "CPU"} · ${sr} · ${health.bits || 32}-bit 载荷`);
    } else {
      setText("status-conn", "后端未连接");
      setText("status-checkpoint", "—");
      setText("status-device", "请启动本地推理服务后刷新");
    }

    if (metrics && metrics.master && metrics.master.primary) {
      const pr = metrics.master.primary;
      const vals = Object.values(pr.attacks || {}).map(a => a.acc_percent);
      const avg = SG.mean(vals);
      setText("status-dataset", `LibriSpeech ${Number(pr.utterances || 0).toLocaleString()} 句全量评测`);
      setText("status-snr", `${Number(pr.snr_db_mean).toFixed(2)} dB`);
      setText("status-pesq", Number(pr.pesq_wb16k_mean).toFixed(3));
      setText("status-attacks", `${avg.toFixed(2)}%`);
    }
  };

  SG.loadInitial = async function () {
    const [health, metrics, samples] = await Promise.all([
      SG.apiGet("/api/health").catch(() => null),
      SG.apiGet("/api/metrics"),
      SG.apiGet("/api/samples").catch(() => ({ samples: [] })),
    ]);
    SG.state.health = health;
    SG.state.metrics = metrics;
    SG.state.samples = samples.samples || [];
    SG.applyStatusBar();
  };
})(window.SG);
