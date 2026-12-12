/* Mode 01 · 现场演示 — Obsidian Mastering Studio
   Live embed → attack → extract, Web Audio multi-bus playback, 32-bit visualisation,
   waveform / spectrogram canvases, 3-track timeline and WAV download. */
window.SG = window.SG || {};

(function (SG) {
  const FX_LIST = [
    { key: "crop", grp: "desync", name: "剪掉一段", sub: "砍掉部分音频", glyph: "M4 2v10h10M2 4h10v10", unseen: true, slider: { min: 0.10, max: 0.90, step: 0.05, def: 0.30, fmt: v => `剪掉 ${Math.round(v * 100)}%` }, hasPos: true },
    { key: "tsm", grp: "desync", name: "快放 / 慢放", sub: "拉长或压短语音", glyph: "M2 8h12M10 4l4 4-4 4", slider: { min: 0.80, max: 1.20, step: 0.02, def: 0.80, fmt: v => `${Number(v).toFixed(2)} 倍速` } },
    { key: "ps", grp: "desync", name: "声音变调", sub: "变尖或变粗", glyph: "M2 11c3 0 3-6 6-6s3 6 6 6", slider: { min: 0.90, max: 1.10, step: 0.01, def: 1.05, fmt: v => `${Number(v).toFixed(2)} 倍音高` } },
    { key: "jitter", grp: "desync", name: "随机删点", sub: "每百点丢一点", glyph: "M2 8h2l1.5-4 2 8 1.5-4h5", unseen: true, options: [[100, "每 100 点删 1 点"], [200, "每 200 点删 1 点"]], def: 100 },
    { key: "noise", grp: "signal", name: "加背景噪音", sub: "掺入沙沙白噪", glyph: "M2 10l1.5-5 1.5 7 2-9 2 8 1.5-5 1.5 4 2-3", slider: { min: 10, max: 35, step: 1, def: 20, fmt: v => `${v} dB 噪声` } },
    { key: "mp3", grp: "signal", name: "压成 MP3", sub: "网传有损压缩", glyph: "M3 4h10v8H3zM6 7v2M10 6v4", options: [[64, "64 kbps 低码率"], [128, "128 kbps 标准"]], def: 64 },
    { key: "lowpass", grp: "signal", name: "砍掉高频", sub: "电话闷音滤波", glyph: "M2 5h6l4 6h2", unseen: true, slider: { min: 3000, max: 8000, step: 500, def: 6000, fmt: v => `仅留 ${v} Hz 以下` } },
    { key: "resample", grp: "signal", name: "换采样率", sub: "降低再恢复", glyph: "M3 11V7M6 11V4M9 11V8M12 11V5", unseen: true, options: [[0.8, "降到 0.8 倍"], [0.9, "降到 0.9 倍"], [0.5, "降到 0.5 倍"]], def: 0.8 },
    { key: "requant", grp: "signal", name: "降低位深", sub: "8-bit 粗糙量化", glyph: "M2 11h3V8h3V5h3V3h3", options: [[8, "8-bit 量化"], [10, "10-bit 量化"]], def: 8 },
    { key: "amplitude", grp: "signal", name: "调小音量", sub: "改变响度", glyph: "M2 11L14 4M2 11h12", unseen: true, slider: { min: 0.40, max: 1.20, step: 0.05, def: 0.85, fmt: v => `音量 ${Math.round(v * 100)}%` } },
    { key: "clean", grp: "signal", name: "不做破坏", sub: "原样直接提取", glyph: "M2 8h12" },
  ];
  const FX_MAP = Object.fromEntries(FX_LIST.map(f => [f.key, f]));

  let monitorTab = "wave";
  let selectedSample = null;
  let uploadedFile = null;
  let durationSec = 2.0;
  let currentBits = SG.textToBits32("SG25");
  let activeFx = "crop";
  let fxParam = 0.30;
  let fxCropPos = "middle";
  let isRecording = false;
  let unsubAudio = null;
  let onWinResize = null;
  let editorRO = null;
  let embedSeq = 0, fxSeq = 0;

  SG.cleanupEditor = function () {
    if (unsubAudio) { unsubAudio(); unsubAudio = null; }
    if (onWinResize) { window.removeEventListener("resize", onWinResize); onWinResize = null; }
    if (editorRO) { editorRO.disconnect(); editorRO = null; }
  };

  function fxGlyph(d) {
    return `<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${d}"/></svg>`;
  }

  function expectedAttackSpec() {
    if (activeFx === "clean") return "clean";
    if (activeFx === "noise") return `noise_${Number(fxParam).toFixed(2)}`;
    if (activeFx === "mp3" || activeFx === "lowpass" || activeFx === "requant" || activeFx === "jitter") return `${activeFx}_${parseInt(fxParam, 10)}`;
    if (activeFx === "tsm" || activeFx === "ps" || activeFx === "amplitude") return `${activeFx}_${Number(fxParam).toFixed(3)}`;
    if (activeFx === "crop") return `crop_${Number(fxParam).toFixed(3)}_${fxCropPos}`;
    if (activeFx === "resample") return `resample_${Number(fxParam)}`;
    return activeFx;
  }

  function activeFxPhrase() {
    const def = FX_MAP[activeFx];
    if (!def) return activeFx;
    if (def.slider) return `${def.name}（${def.slider.fmt(fxParam)}）`;
    if (def.options) {
      const hit = def.options.find(([v]) => String(v) === String(fxParam));
      return `${def.name}（${hit ? hit[1] : fxParam}）`;
    }
    return def.name;
  }

  function isCurrentAttackResult(atk) {
    const sess = SG.state.activeSession;
    return !!(atk && sess && atk._session_id === sess.session_id && atk.attack_spec === expectedAttackSpec());
  }

  function previewFxDuration() {
    const sess = SG.state.activeSession;
    const baseDur = sess ? sess.duration_sec : durationSec;
    const atk = SG.state.lastAttack;
    if (isCurrentAttackResult(atk)) return { baseDur, fxDur: atk.attacked_duration_sec, provisional: false };
    if (activeFx === "tsm") return { baseDur, fxDur: baseDur / Math.max(0.5, Number(fxParam) || 1), provisional: true };
    if (activeFx === "crop") return { baseDur, fxDur: baseDur * (1 - Math.max(0, Math.min(0.95, Number(fxParam) || 0))), provisional: true };
    return { baseDur, fxDur: baseDur, provisional: false };
  }

  function currentSourceLabel() {
    if (uploadedFile) return uploadedFile.name;
    const samples = SG.state.samples || [];
    const idx = samples.findIndex(s => s.id === selectedSample);
    if (idx >= 0) return `测试人声 #${idx + 1}（说话人 ${samples[idx].speaker}）`;
    return "示例语音";
  }

  /* -------------------------------------------------------- story + verdict */
  function updateStoryAndVerdict() {
    const sess = SG.state.activeSession;
    const atk = isCurrentAttackResult(SG.state.lastAttack) ? SG.state.lastAttack : null;
    const sentChars = SG.bits32ToChars(atk ? atk.sent_bits : currentBits);
    const sentStr = sentChars.join("").trim() || "SG25";
    const fxTxt = activeFxPhrase();
    const baseDur = sess ? sess.duration_sec : durationSec;

    const s1 = document.getElementById("st-step1");
    const s2 = document.getElementById("st-step2");
    const s3 = document.getElementById("st-step3");
    const sSum = document.getElementById("st-summary");
    const c1 = document.getElementById("step-card-1");
    const c2 = document.getElementById("step-card-2");
    const c3 = document.getElementById("step-card-3");

    if (s1) s1.textContent = `${currentSourceLabel()} · 暗号 "${sentStr}" · ${baseDur.toFixed(1)} 秒`;
    if (s2) s2.textContent = `当前：${fxTxt}`;
    if (s3) {
      if (atk) {
        const recStr = SG.bits32ToText(atk.decoded_bits);
        s3.textContent = atk.exact_match ? `完整还原 "${recStr}" · 32/32 位` : `还原 "${recStr}" · ${atk.correct}/32 位`;
      } else {
        s3.textContent = "点击「施加破坏并提取」查看结果";
      }
    }
    if (c1) c1.classList.toggle("is-done", !!sess);
    if (c2) c2.classList.toggle("is-done", !!atk);
    if (c3) c3.classList.toggle("is-done", !!(atk && atk.exact_match));

    if (sSum) {
      sSum.textContent = atk
        ? (atk.exact_match ? "32/32 · 完整还原" : `${atk.correct}/32 · ${atk.bit_acc_percent.toFixed(1)}%`)
        : "待验证";
      sSum.className = "badge step-badge " + (!atk
        ? "badge-mute"
        : atk.exact_match ? "badge-ok" : atk.correct >= 24 ? "badge-warn" : "badge-err");
    }

    const vStrip = document.getElementById("verdict-strip");
    if (!vStrip) return;
    const sentTiles = sentChars.map(c => `<span class="code-tile sent">${SG.escHtml(c)}</span>`).join("");
    let recvTiles;
    let scoreHtml;
    if (atk) {
      const rChars = SG.bits32ToChars(atk.decoded_bits);
      recvTiles = rChars.map((c, i) => {
        const byteOk = atk.matches.slice(i * 8, i * 8 + 8).every(Boolean);
        return `<span class="code-tile ${byteOk ? "ok" : "bad"}">${SG.escHtml(c)}</span>`;
      }).join("");
      const scCls = atk.correct >= 30 ? "" : atk.correct >= 24 ? "warn" : "err";
      scoreHtml = `<span class="verdict-score ${scCls}">${atk.correct} / 32 位正确 · ${atk.bit_acc_percent.toFixed(1)}%</span>`;
    } else {
      recvTiles = [0, 1, 2, 3].map(() => `<span class="code-tile">?</span>`).join("");
      scoreHtml = `<span class="verdict-score warn">参数已改 · 待重新提取</span>`;
    }
    vStrip.innerHTML = `
      <div class="verdict-pair"><span class="verdict-lbl">藏入暗号</span><div class="code-tiles">${sentTiles}</div></div>
      <div class="verdict-mid"><span class="verdict-fx">${SG.escHtml(fxTxt)}</span><span class="verdict-arrow">⟶</span></div>
      <div class="verdict-pair"><span class="verdict-lbl">提取暗号</span><div class="code-tiles">${recvTiles}</div></div>
      ${scoreHtml}`;
  }

  /* ------------------------------------------------------------ 32-bit grid */
  function renderInspectorBits() {
    const host = document.getElementById("insp-bits");
    if (!host) return;
    const atk = isCurrentAttackResult(SG.state.lastAttack) ? SG.state.lastAttack : null;
    const sentChars = SG.bits32ToChars(currentBits);
    const dispBits = atk ? atk.sent_bits : currentBits;
    const recvChars = atk ? SG.bits32ToChars(atk.decoded_bits) : null;

    document.querySelectorAll("#byte-chars input.byte-char").forEach((inp, i) => {
      if (document.activeElement !== inp) inp.value = sentChars[i] === " " ? "" : sentChars[i];
    });

    const payloadText = document.getElementById("payload-text");
    const payloadHex = document.getElementById("payload-hex");
    if (payloadText) payloadText.textContent = `"${(SG.bits32ToText(dispBits).trim() || "SG25")}"`;
    if (payloadHex) payloadHex.textContent = SG.bits32ToHex(dispBits);

    host.innerHTML = [0, 1, 2, 3].map(row => {
      const cells = Array.from({ length: 8 }, (_, col) => {
        const idx = row * 8 + col;
        const val = atk ? atk.decoded_bits[idx] : dispBits[idx];
        let cls = "bit-sq";
        if (atk) cls += atk.matches[idx] ? " ok" : " bad";
        else if (dispBits[idx]) cls += " on";
        return `<button type="button" class="${cls}" data-bidx="${idx}" title="第 ${idx + 1} 位">${atk && !atk.matches[idx] ? "×" : val}</button>`;
      }).join("");
      const lbl = recvChars ? recvChars[row] : sentChars[row];
      return `<div class="bit-row"><span class="bit-row-lbl">${SG.escHtml(lbl)}</span>${cells}</div>`;
    }).join("");

    host.querySelectorAll(".bit-sq").forEach(btn => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.bidx);
        currentBits[idx] = currentBits[idx] ? 0 : 1;
        ++fxSeq;
        SG.state.lastAttack = null;
        renderInspectorBits();
        updateStoryAndVerdict();
        if (monitorTab === "bits") paintMonitor(SG.audio.getState());
      });
    });
  }

  /* ------------------------------------------------------------- timeline */
  function updateTimelineGeometry() {
    const lanes = document.getElementById("tl-tracks");
    if (!lanes) return;
    const innerW = Math.max(120, lanes.clientWidth - 24);
    const { baseDur, fxDur, provisional } = previewFxDuration();
    const scaleDur = Math.max(baseDur, fxDur, 0.5) * 1.06;
    const pxPerSec = innerW / scaleDur;
    const basePx = Math.max(24, Math.round(baseDur * pxPerSec));
    const fxPx = Math.max(18, Math.round(fxDur * pxPerSec));

    const cA1 = document.getElementById("clip-a1"), cW1 = document.getElementById("clip-w1");
    const cFX = document.getElementById("clip-fx"), ghost = document.getElementById("clip-fx-ghost"), delta = document.getElementById("clip-fx-delta");
    if (cA1) cA1.style.width = basePx + "px";
    if (cW1) cW1.style.width = basePx + "px";
    if (cFX) cFX.style.width = fxPx + "px";
    if (ghost) { ghost.style.width = basePx + "px"; ghost.hidden = !(fxPx < basePx - 2); }
    if (delta) { delta.style.width = Math.max(0, fxPx - basePx) + "px"; delta.hidden = !(fxPx > basePx + 2); }

    const durInfo = document.getElementById("tl-dur-info");
    if (durInfo) {
      const pct = Math.round(((fxDur - baseDur) / Math.max(baseDur, 1e-4)) * 100);
      const tag = pct === 0 ? "时长不变" : pct < 0 ? `变短 ${Math.abs(pct)}%（虚线为被砍掉部分）` : `拉长 +${pct}%（斜线为拉长部分）`;
      durInfo.textContent = `原声 ${baseDur.toFixed(2)} 秒  →  破坏后 ${fxDur.toFixed(2)} 秒 · ${tag}${provisional ? " · 预览" : ""}`;
    }
    SG.drawTimeRuler(document.getElementById("cv-ruler"), scaleDur, 12);

    const sess = SG.state.activeSession;
    const atk = isCurrentAttackResult(SG.state.lastAttack) ? SG.state.lastAttack : null;
    if (sess) {
      SG.drawClipWave(document.getElementById("cv-clip-a1"), sess.orig_wave, "#9FD0EC");
      SG.drawClipWave(document.getElementById("cv-clip-w1"), sess.residual10x_wave, "#6EE7C8");
    }
    if (atk) SG.drawClipWave(document.getElementById("cv-clip-fx"), atk.attacked_wave, "#F8C26B");
    else if (sess) SG.drawClipWave(document.getElementById("cv-clip-fx"), sess.marked_wave, "#F8C26B");
  }

  /* ------------------------------------------------------------- monitor */
  function paintMonitor(audioSnap) {
    const cv = document.getElementById("cv-monitor");
    const bm = document.getElementById("monitor-bits-view");
    if (!cv || !bm) return;
    const sess = SG.state.activeSession;
    const atk = isCurrentAttackResult(SG.state.lastAttack) ? SG.state.lastAttack : null;
    const bus = audioSnap ? audioSnap.bus : "wm";
    const frac = audioSnap && audioSnap.dur > 0 ? audioSnap.pos / audioSnap.dur : 0;

    if (monitorTab === "bits") {
      cv.hidden = true;
      bm.hidden = false;
      if (!atk) {
        bm.innerHTML = `<div class="bits-board">
          <div class="bits-board-head">
            <span class="bits-board-title">32 位二进制水印预览 · 尚未施加当前破坏</span>
            <span class="bits-board-score mono" style="color:var(--accent-hi)">待嵌入/提取 · "${SG.escHtml(SG.bits32ToText(currentBits))}"</span>
          </div>
          <div class="bits-grid">
            ${currentBits.map((b, i) => `<div class="bit-chip ${b ? "on" : ""}"><b>${b}</b><span>第 ${i + 1} 位</span></div>`).join("")}
          </div>
        </div>`;
        return;
      }
      const sent = atk.sent_bits, recv = atk.decoded_bits, matches = atk.matches;
      const okCnt = atk.correct;
      const tone = okCnt >= 30 ? "var(--ok)" : okCnt >= 24 ? "var(--warn)" : "var(--err)";
      bm.innerHTML = `<div class="bits-board">
        <div class="bits-board-head">
          <span class="bits-board-title">32 位逐位核对 · ${SG.escHtml(activeFxPhrase())}</span>
          <span class="bits-board-score mono" style="color:${tone}">匹配 ${okCnt}/32 位 · ${atk.bit_acc_percent.toFixed(1)}% · 还原 "${SG.escHtml(SG.bits32ToText(recv))}"</span>
        </div>
        <div class="bits-grid">
          ${sent.map((b, i) => `<div class="bit-chip ${matches[i] ? "ok" : "bad"}">
            <b>${recv[i]}</b><span>#${i + 1} ${matches[i] ? "正确" : `应为 ${b}`}</span>
          </div>`).join("")}
        </div>
      </div>`;
      return;
    }

    bm.hidden = true;
    if (!sess) return;
    cv.hidden = false;
    if (monitorTab === "spec") {
      const spec = bus === "orig" ? sess.orig_spec : (bus === "fx" && atk ? atk.attacked_spec : sess.marked_spec);
      SG.drawSpectrogram(cv, spec, frac);
    } else {
      const mainWave = bus === "orig" ? sess.orig_wave : bus === "res" ? sess.residual10x_wave : (bus === "fx" && atk ? atk.attacked_wave : sess.marked_wave);
      const col = bus === "orig" ? "#9FD0EC" : bus === "res" ? "#6EE7C8" : bus === "fx" ? "#F8C26B" : "#8BBAFF";
      SG.drawMonitorWaveforms(cv, mainWave, sess.residual10x_wave, col, "#6EE7C8", frac);
    }
  }

  /* --------------------------------------------------------- transport sync */
  function syncAudioUi(snap) {
    const cur = document.getElementById("tc-cur"), tot = document.getElementById("tc-tot");
    const playBtn = document.getElementById("btn-play"), loopBtn = document.getElementById("btn-loop");
    if (cur) cur.textContent = SG.fmtTime(snap.pos);
    if (tot) tot.textContent = SG.fmtTime(snap.dur);
    if (playBtn) {
      playBtn.classList.toggle("playing", snap.playing);
      playBtn.innerHTML = snap.playing
        ? `<svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true"><rect x="3.5" y="3" width="3" height="10" rx="0.6"/><rect x="9.5" y="3" width="3" height="10" rx="0.6"/></svg>`
        : `<svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true"><path d="M4.5 3l9 5-9 5z"/></svg>`;
    }
    if (loopBtn) loopBtn.classList.toggle("active", snap.loop);
    document.querySelectorAll("#bus-switch .bus-btn").forEach(b => b.classList.toggle("active", b.dataset.bus === snap.bus));
    document.querySelectorAll(".tl-solo").forEach(b => b.classList.toggle("active", b.dataset.bus === snap.bus));

    const vu = document.getElementById("vu-meter");
    if (vu) {
      const segs = vu.children;
      const lit = Math.round(((Math.max(-54, Math.min(0, snap.db)) + 54) / 54) * segs.length);
      for (let i = 0; i < segs.length; i++) {
        segs[i].className = "vu-seg" + (i < lit ? (i >= 10 ? " on-err" : i >= 7 ? " on-warn" : " on-ok") : "");
      }
    }
    const lanes = document.getElementById("tl-tracks");
    const needle = document.getElementById("playhead-needle"), flag = document.getElementById("playhead-flag");
    if (lanes && needle && flag) {
      const innerW = Math.max(120, lanes.clientWidth - 24);
      const { baseDur, fxDur } = previewFxDuration();
      const scaleDur = Math.max(baseDur, fxDur, 0.5) * 1.06;
      const x = 12 + Math.max(0, Math.min(1, snap.pos / scaleDur)) * innerW;
      needle.style.left = x.toFixed(1) + "px";
      flag.style.left = x.toFixed(1) + "px";
    }
    paintMonitor(snap);
  }

  /* ----------------------------------------------------------- media bin */
  function renderMediaList() {
    const host = document.getElementById("media-list");
    if (!host) return;
    const samples = SG.state.samples || [];
    host.innerHTML = `
      ${uploadedFile ? `<button type="button" class="media-row active" data-sid="__upload__">
        <span class="media-bar" style="background:var(--accent)"></span>
        <div><div class="media-name">${SG.escHtml(uploadedFile.name)}</div><div class="media-sub">本地导入语音 · 自定义时长</div></div>
      </button>` : ""}
      ${samples.map((s, idx) => `<button type="button" class="media-row ${!uploadedFile && selectedSample === s.id ? "active" : ""}" data-sid="${SG.escHtml(s.id)}">
        <span class="media-bar"></span>
        <div>
          <div class="media-name">测试人声 #${idx + 1}</div>
          <div class="media-sub">说话人 ${SG.escHtml(s.speaker)} · ${s.duration_sec}s</div>
        </div>
      </button>`).join("")}
    `;
    host.querySelectorAll(".media-row").forEach(row => row.addEventListener("click", () => {
      if (row.dataset.sid !== "__upload__") { uploadedFile = null; selectedSample = row.dataset.sid; }
      renderMediaList();
      triggerEmbed();
    }));
  }

  /* --------------------------------------------------------- attack tiles */
  function renderFxTiles() {
    const host = document.getElementById("fx-grid-area");
    if (!host) return;
    const mkTiles = grp => FX_LIST.filter(f => f.grp === grp).map(f => `
      <button type="button" class="fx-tile ${activeFx === f.key ? "active" : ""}" data-fx="${f.key}" aria-pressed="${activeFx === f.key}">
        <div class="fx-tile-top">${fxGlyph(f.glyph)}${f.unseen ? `<span class="fx-tag" title="训练外分布（OOD）：模型训练时从未出现">训练外</span>` : ""}</div>
        <div>
          <div class="fx-name">${f.name}</div>
          <div class="fx-sub">${f.sub}</div>
        </div>
      </button>`).join("");
    host.innerHTML = `<div class="fx-group-label">去同步破坏 · 剪辑 / 变速 / 变调</div><div class="fx-grid">${mkTiles("desync")}</div>
      <div class="fx-group-label">常见信号干扰 · 噪声 / 压缩 / 滤波</div><div class="fx-grid">${mkTiles("signal")}</div>
      <p class="footnote" style="margin-top:10px">「训练外」表示训练阶段从未出现过的破坏类型。</p>`;
    host.querySelectorAll(".fx-tile").forEach(tile => tile.addEventListener("click", () => {
      activeFx = tile.dataset.fx;
      const def = FX_MAP[activeFx];
      fxParam = def.slider ? def.slider.def : (def.def != null ? def.def : null);
      ++fxSeq;
      SG.state.lastAttack = null;
      renderFxTiles();
      renderFxInspector();
      updateStoryAndVerdict();
      updateTimelineGeometry();
      if (SG.state.activeSession) triggerAttack();
    }));
  }

  function renderFxInspector() {
    const box = document.getElementById("fx-ctrl-box"), lbl = document.getElementById("fx-active-name");
    if (!box) return;
    const def = FX_MAP[activeFx];
    if (lbl) lbl.textContent = def ? `破坏设置 · ${def.name}` : "破坏设置";
    if (!def || (!def.slider && !def.options)) {
      box.innerHTML = `<div class="ctrl-row"><span class="ctrl-label">模式</span><span class="ctrl-val">无破坏，直接验证无损提取</span></div>`;
      renderBenchCompare();
      return;
    }
    if (def.options) {
      box.innerHTML = `<div class="ctrl-row"><span class="ctrl-label">破坏档位</span>
        <select class="nle-select" id="insp-fx-param">${def.options.map(([v, t]) =>
          `<option value="${v}" ${String(v) === String(fxParam) ? "selected" : ""}>${t}</option>`).join("")}</select></div>`;
      document.getElementById("insp-fx-param").addEventListener("change", e => {
        fxParam = Number(e.target.value); ++fxSeq; SG.state.lastAttack = null;
        updateStoryAndVerdict(); updateTimelineGeometry(); renderBenchCompare();
      });
      renderBenchCompare();
      return;
    }
    const posHtml = def.hasPos ? `<div class="ctrl-row"><span class="ctrl-label">剪掉位置</span>
      <select class="nle-select" id="insp-crop-pos">
        <option value="middle" ${fxCropPos === "middle" ? "selected" : ""}>从中间剪掉</option>
        <option value="start" ${fxCropPos === "start" ? "selected" : ""}>从开头剪掉</option>
        <option value="end" ${fxCropPos === "end" ? "selected" : ""}>从结尾剪掉</option>
        <option value="random" ${fxCropPos === "random" ? "selected" : ""}>随机位置剪掉</option>
      </select></div>` : "";
    box.innerHTML = `<div class="ctrl-row"><span class="ctrl-label">破坏力度</span><span class="ctrl-val" id="insp-fx-val">${def.slider.fmt(fxParam)}</span></div>
      <div class="ctrl-row"><input class="nle-range" type="range" id="insp-fx-param" min="${def.slider.min}" max="${def.slider.max}" step="${def.slider.step}" value="${fxParam}" /></div>${posHtml}`;
    document.getElementById("insp-fx-param").addEventListener("input", e => {
      fxParam = Number(e.target.value);
      document.getElementById("insp-fx-val").textContent = def.slider.fmt(fxParam);
      ++fxSeq; SG.state.lastAttack = null;
      updateStoryAndVerdict(); updateTimelineGeometry(); renderBenchCompare();
    });
    if (def.hasPos) {
      document.getElementById("insp-crop-pos").addEventListener("change", e => {
        fxCropPos = e.target.value; ++fxSeq; SG.state.lastAttack = null;
        updateStoryAndVerdict(); updateTimelineGeometry();
      });
    }
    renderBenchCompare();
  }

  /* ------------------------------------------------------------- readouts */
  function renderBenchCompare() {
    const box = document.getElementById("ed-bench-box"), tag = document.getElementById("ed-bench-tag");
    const m = SG.state.metrics && SG.state.metrics.master;
    if (!box || !m) return;
    const p = m.primary.attacks, f = m.baselines.fsvc.attacks, d = m.baselines.dear.attacks;
    const v = Number(fxParam);
    let key = "clean", lbl = "clean";
    if (activeFx === "crop") { key = "crop_0.2"; lbl = "crop_0.2 参考"; }
    else if (activeFx === "tsm") { key = v < 0.85 ? "tsm_0.8" : v < 1.0 ? "tsm_0.9" : v > 1.15 ? "tsm_1.2" : "tsm_1.1"; lbl = key; }
    else if (activeFx === "ps") {
      if (Math.abs(v - 0.9) < 0.005) { key = "ps_0.9"; lbl = "ps_0.9"; }
      else if (Math.abs(v - 1.1) < 0.005) { key = "ps_1.1"; lbl = "ps_1.1"; }
      else {
        const exactKey = `ps_${v.toFixed(2)}`;
        if (m.ps_grid?.attacks?.[exactKey]) { key = exactKey; lbl = exactKey; }
        else {
          const grid = Object.keys(m.ps_grid?.attacks || {});
          const near = grid.sort((a, b) => Math.abs(parseFloat(a.split("_")[1]) - v) - Math.abs(parseFloat(b.split("_")[1]) - v))[0];
          key = near || exactKey;
          lbl = near ? `${near} 近邻参考` : exactKey;
        }
      }
    }
    else if (activeFx === "jitter") { key = "jitter_100"; lbl = "jitter_100"; }
    else if (activeFx === "noise") { key = v <= 25 ? "noise_20" : "noise_30"; lbl = key; }
    else if (activeFx === "mp3") { key = "mp3_64"; lbl = "mp3_64"; }
    else if (activeFx === "lowpass") { key = "lowpass_6000"; lbl = "lowpass_6000"; }
    else if (activeFx === "resample") { key = String(fxParam) === "0.9" ? "resample_0.9" : "resample_0.8"; lbl = key; }
    else if (activeFx === "requant") { key = "requant_8"; lbl = "requant_8"; }
    else if (activeFx === "amplitude") { key = "amplitude_0.85"; lbl = "amplitude_0.85"; }
    const sgVal = p[key]?.acc_percent ?? m.ps_grid?.attacks?.[key]?.acc_percent ?? null;
    const fv = f[key]?.acc_percent ?? null, dv = d[key]?.acc_percent ?? null;
    if (tag) tag.textContent = lbl;
    const mkRow = (name, val, cls) => `<div class="ed-bench-row">
      <div class="ed-bench-top"><span>${name}</span><b style="${val != null && val < 75 ? "color:var(--err-hi)" : cls === "ok" ? "color:var(--ok-hi)" : ""}">${val != null ? val.toFixed(2) + "%" : "未测同倍率"}</b></div>
      <div class="bar"><i class="${cls}" style="width:${val != null ? val : 0}%"></i></div>
    </div>`;
    box.innerHTML = `<div class="ed-bench-bars">
      ${mkRow("SyncGuard v4", sgVal, "ok")}
      ${mkRow("FSVC 基线", fv, fv != null && fv < 75 ? "err" : "dim")}
      ${mkRow("DeAR 基线", dv, dv != null && dv < 75 ? "err" : "dim")}
    </div>`;
  }

  function updateReadouts() {
    const sess = SG.state.activeSession;
    const atk = isCurrentAttackResult(SG.state.lastAttack) ? SG.state.lastAttack : null;
    const set = (id, txt, cls) => { const el = document.getElementById(id); if (el) { el.textContent = txt; if (cls !== undefined) el.className = "v " + cls; } };
    if (sess) {
      set("rd-snr", `${sess.snr_db.toFixed(2)} dB（几乎听不出）`, "accent");
      set("rd-enc", `${sess.embed_ms.toFixed(0)} ms`, "");
      const a1L = document.getElementById("clip-a1-lbl"), w1L = document.getElementById("clip-w1-lbl");
      if (a1L) a1L.textContent = `原声录音 · ${sess.duration_sec.toFixed(2)} 秒`;
      if (w1L) w1L.textContent = `隐形水印（10× 放大 · SNR ${sess.snr_db.toFixed(1)} dB）`;
      const exp = document.getElementById("global-export");
      if (exp) exp.disabled = false;
    }
    if (atk) {
      set("rd-acc", `${atk.correct}/32 位（${atk.bit_acc_percent.toFixed(1)}%）`, atk.correct >= 30 ? "ok" : atk.correct >= 24 ? "warn" : "err");
      set("rd-dec", `${atk.decode_ms.toFixed(0)} ms`, "");
      const fxL = document.getElementById("clip-fx-lbl");
      if (fxL) fxL.textContent = `${activeFxPhrase()} · 剩 ${atk.attacked_duration_sec.toFixed(2)} 秒 · 抠出 ${atk.correct}/32 位`;
    } else {
      set("rd-acc", "待重新提取", "");
      set("rd-dec", "—", "");
    }
    updateStoryAndVerdict();
  }

  /* ----------------------------------------------------------- live calls */
  async function triggerEmbed() {
    const mySeq = ++embedSeq, myGen = SG.viewGen;
    const btn = document.getElementById("btn-embed");
    if (btn) { btn.disabled = true; btn.textContent = "藏入中…"; }
    try {
      const payload = { duration_sec: durationSec, bits: currentBits, sample_id: selectedSample || "1089-134686-0000" };
      if (uploadedFile) { payload.audio_b64 = uploadedFile.b64; payload.filename = uploadedFile.name; }
      const data = await SG.apiPost("/api/embed", payload);
      if (mySeq !== embedSeq || myGen !== SG.viewGen) return;
      SG.state.activeSession = data;
      SG.state.lastAttack = null;
      SG.state.lastSweep = null;
      await SG.audio.loadEmbedStems(data);
      if (mySeq !== embedSeq || myGen !== SG.viewGen) return;
      updateReadouts(); renderInspectorBits(); updateTimelineGeometry(); paintMonitor(SG.audio.getState());
      await triggerAttack();
    } catch (err) { if (myGen === SG.viewGen) SG.toast("嵌入失败：" + err.message); }
    finally { if (myGen === SG.viewGen && btn) { btn.disabled = false; btn.textContent = "重新藏入水印"; } }
  }

  async function triggerAttack() {
    const sess = SG.state.activeSession;
    if (!sess) return;
    const mySeq = ++fxSeq, myGen = SG.viewGen, wantSpec = expectedAttackSpec();
    const btn = document.getElementById("btn-apply-fx");
    if (btn) { btn.disabled = true; btn.textContent = "破坏提取中…"; }
    try {
      const def = FX_MAP[activeFx];
      const param = def && def.hasPos ? { ratio: Number(fxParam), position: fxCropPos } : fxParam;
      const res = await SG.apiPost("/api/attack-extract", { session_id: sess.session_id, attack_type: activeFx, param });
      if (mySeq !== fxSeq || myGen !== SG.viewGen || !SG.state.activeSession || SG.state.activeSession.session_id !== sess.session_id || res.attack_spec !== wantSpec) return;
      res._session_id = sess.session_id;
      SG.state.lastAttack = res;
      await SG.audio.loadStem("fx", res.attacked_wav);
      if (mySeq !== fxSeq || myGen !== SG.viewGen) return;
      updateReadouts(); renderInspectorBits(); updateTimelineGeometry(); paintMonitor(SG.audio.getState());
    } catch (err) { if (myGen === SG.viewGen) SG.toast("提取失败：" + err.message); }
    finally { if (myGen === SG.viewGen && btn) { btn.disabled = false; btn.textContent = "施加破坏并提取"; } }
  }

  /* ----------------------------------------------------------------- view */
  SG.renderEditorView = function (root) {
    if (!selectedSample && SG.state.samples.length) selectedSample = SG.state.samples[0].id;
    SG.cleanupEditor();
    SG.audio.ensureEditorBus();

    root.innerHTML = `<div class="nle-editor">
      <header class="workflow-rail" aria-label="三步工作流程">
        <div class="step-card is-link" id="step-card-1" role="button" tabindex="0" aria-label="跳到步骤一：选择音频与 32-bit 水印">
          <span class="step-idx" aria-hidden="true">①</span>
          <div class="step-body">
            <span class="step-name">选择音频与 32-bit 水印</span>
            <span class="step-detail" id="st-step1">正在载入测试语音…</span>
          </div>
        </div>
        <span class="step-arrow" aria-hidden="true">→</span>
        <div class="step-card is-link" id="step-card-2" role="button" tabindex="0" aria-label="跳到步骤二：选择攻击破坏类型">
          <span class="step-idx" aria-hidden="true">②</span>
          <div class="step-body">
            <span class="step-name">选择攻击破坏类型</span>
            <span class="step-detail" id="st-step2">当前：剪掉一段（剪掉 30%）</span>
          </div>
        </div>
        <span class="step-arrow" aria-hidden="true">→</span>
        <div class="step-card" id="step-card-3">
          <span class="step-idx" aria-hidden="true">③</span>
          <div class="step-body">
            <span class="step-name">实时提取与对比</span>
            <span class="step-detail" id="st-step3">点击「施加破坏并提取」查看结果</span>
            <span class="badge badge-mute step-badge" id="st-summary">待验证</span>
          </div>
        </div>
      </header>

      <section class="editor-left" aria-label="步骤一与步骤二">
        <div class="editor-left-scroll pane-scroll">
          <section class="panel-block" id="block-step1">
            <div class="block-head"><span class="block-step">步骤 ①</span><h2>选择音频与 32-bit 水印</h2></div>
            <div class="block-actions">
              <input type="file" id="nle-file" accept="audio/*" hidden />
              <button class="btn-tool" id="btn-import" type="button">上传本地音频</button>
              <button class="btn-tool" id="btn-rec" type="button">现录 3 秒人声</button>
            </div>
            <div class="media-list" id="media-list"></div>

            <div class="payload-card">
              <div class="payload-head">
                <span class="payload-title">自定义 4 字符暗号 · 32 位二进制</span>
                <button class="btn-tool" id="btn-rand" type="button">随机暗号</button>
              </div>
              <div class="byte-boxes" id="byte-chars">
                <input class="byte-char" maxlength="1" aria-label="暗号第 1 个字符" />
                <input class="byte-char" maxlength="1" aria-label="暗号第 2 个字符" />
                <input class="byte-char" maxlength="1" aria-label="暗号第 3 个字符" />
                <input class="byte-char" maxlength="1" aria-label="暗号第 4 个字符" />
              </div>
              <div class="bit-rows" id="insp-bits"></div>
              <div class="payload-meta">
                <span>当前暗号 <b class="val" id="payload-text">"SG25"</b></span>
                <span class="mono" id="payload-hex">0x00000000</span>
              </div>
              <div class="ctrl-row" style="margin-top:12px">
                <span class="ctrl-label">语音截取时长</span>
                <span class="ctrl-val" id="dur-read">${durationSec.toFixed(1)} 秒</span>
              </div>
              <input class="nle-range" type="range" id="insp-dur" min="0.5" max="10" step="0.5" value="${durationSec}" aria-label="语音截取时长" />
              <button class="btn btn-primary" id="btn-embed" type="button" style="width:100%;margin-top:12px">重新藏入水印</button>
            </div>
          </section>

          <section class="panel-block" id="block-step2">
            <div class="block-head"><span class="block-step">步骤 ②</span><h2>选择攻击破坏类型</h2></div>
            <div id="fx-grid-area"></div>
          </section>
        </div>
      </section>

      <section class="monitor-pane" aria-label="步骤三 实时提取与对比">
        <div class="pane-head">
          <div class="pane-tabs" id="mon-tabs">
            <button class="pane-tab ${monitorTab === "wave" ? "active" : ""}" data-mtab="wave" type="button">声音波形对照</button>
            <button class="pane-tab ${monitorTab === "spec" ? "active" : ""}" data-mtab="spec" type="button">高清频谱图</button>
            <button class="pane-tab ${monitorTab === "bits" ? "active" : ""}" data-mtab="bits" type="button">32 位密码明细</button>
          </div>
        </div>
        <div class="monitor-well">
          <div class="verdict-strip" id="verdict-strip"></div>
          <div class="monitor-frame" id="monitor-frame">
            <canvas id="cv-monitor"></canvas>
            <div id="monitor-bits-view" style="height:100%" hidden></div>
          </div>
        </div>
        <div class="transport-bar">
          <div class="transport-left">
            <button class="t-btn" id="btn-rew" type="button" title="回到开头" aria-label="回到开头"><svg viewBox="0 0 16 16" width="13" height="13" fill="currentColor" aria-hidden="true"><rect x="3" y="3.5" width="1.8" height="9"/><path d="M12.5 3.5L6 8l6.5 4.5z"/></svg></button>
            <button class="t-btn play-btn" id="btn-play" type="button" title="播放 / 暂停（空格）" aria-label="播放或暂停"><svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true"><path d="M4.5 3l9 5-9 5z"/></svg></button>
            <button class="t-btn active" id="btn-loop" type="button" title="循环试听" aria-label="循环试听"><svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M12 5H5.5a2.5 2.5 0 0 0 0 5H7M4 11h6.5a2.5 2.5 0 0 0 0-5H9" stroke-linecap="round"/><path d="M10.5 3.2L12.5 5l-2 1.8M5.5 12.8L3.5 11l2-1.8" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
            <div class="timecode-well"><span class="tc-cur" id="tc-cur">00:00.00</span><span class="tc-sep">/</span><span class="tc-tot" id="tc-tot">00:02.00</span></div>
          </div>
          <div class="bus-switch" id="bus-switch" title="播放中可随时切换对比听感">
            <button class="bus-btn" data-bus="orig" type="button">听原声</button>
            <button class="bus-btn active" data-bus="wm" type="button">听水印</button>
            <button class="bus-btn" data-bus="fx" type="button">听破坏</button>
            <button class="bus-btn" data-bus="res" type="button">只听水印</button>
          </div>
          <div class="transport-right">
            <div class="vu-meter" id="vu-meter" title="实时播放音量电平">${Array(12).fill('<span class="vu-seg"></span>').join("")}</div>
          </div>
        </div>
      </section>

      <section class="editor-right" aria-label="破坏参数与实时报告">
        <div class="editor-right-scroll pane-scroll">
          <div class="insp-section">
            <div class="insp-title"><span id="fx-active-name">破坏设置</span><span class="badge badge-warn">步骤 ② 参数</span></div>
            <div id="fx-ctrl-box"></div>
            <button class="btn btn-primary" id="btn-apply-fx" type="button" style="width:100%;margin-top:12px">施加破坏并提取</button>
          </div>
          <div class="insp-section">
            <div class="insp-title"><span>实时检测报告</span><button class="btn-tool" id="btn-dl-json" type="button">导出报告</button></div>
            <div class="kv-list">
              <div class="kv-row"><span class="k">隐蔽度 SNR</span><span class="v accent" id="rd-snr">—</span></div>
              <div class="kv-row"><span class="k">提取准确率</span><span class="v ok" id="rd-acc">—</span></div>
              <div class="kv-row"><span class="k">编码 / 解码耗时</span><span class="v"><span id="rd-enc">—</span> / <span id="rd-dec">—</span></span></div>
            </div>
          </div>
          <div class="insp-section">
            <div class="insp-title"><span>全量 2,620 句基准对照</span><span class="mono" id="ed-bench-tag" style="color:var(--accent-hi)">crop_0.2</span></div>
            <div id="ed-bench-box"></div>
          </div>
          <div class="insp-section">
            <div class="insp-title"><span>冻结主模型规格</span><span class="badge badge-ok">v4 EMA-196k</span></div>
            <div class="kv-list">
              <div class="kv-row"><span class="k">编码 / 解码参数</span><span class="v">0.70M / 0.42M</span></div>
              <div class="kv-row"><span class="k">GPU 延迟 (L20Z)</span><span class="v">3.61 ms / 2.31 ms</span></div>
              <div class="kv-row"><span class="k">判定标准</span><span class="v ok">32/32 还原 · ≥24 可读</span></div>
            </div>
          </div>
        </div>
      </section>

      <section class="timeline-dock" aria-label="三轨对照时间轴">
        <div class="tl-toolbar">
          <span id="tl-dur-info">原声 2.00 秒 → 破坏后 1.40 秒</span>
          <span>点击时间尺跳转试听</span>
        </div>
        <div class="tl-ruler-row">
          <div class="tl-corner">三轨对照时间轴</div>
          <div class="tl-ruler-wrap" id="tl-ruler-wrap"><canvas id="cv-ruler"></canvas><div class="playhead-flag" id="playhead-flag"></div></div>
        </div>
        <div class="tl-lanes-wrap">
          <div class="tl-headers">
            <div class="tl-head"><div><span class="tl-tag a1">原声</span><span class="tl-head-name">原始语音</span></div><button class="tl-solo" data-bus="orig" type="button" title="只听原声">听</button></div>
            <div class="tl-head"><div><span class="tl-tag w1">水印</span><span class="tl-head-name">隐形残差</span></div><button class="tl-solo" data-bus="res" type="button" title="只听放大 10 倍的水印">听</button></div>
            <div class="tl-head"><div><span class="tl-tag fx">破坏</span><span class="tl-head-name">受攻击音频</span></div><button class="tl-solo" data-bus="fx" type="button" title="只听被破坏后的音频">听</button></div>
          </div>
          <div class="tl-tracks" id="tl-tracks">
            <div class="playhead-needle" id="playhead-needle"></div>
            <div class="tl-lane"><div class="tl-clip a1" id="clip-a1"><div class="tl-clip-head"><span id="clip-a1-lbl">原声录音</span></div><canvas id="cv-clip-a1"></canvas></div></div>
            <div class="tl-lane"><div class="tl-clip w1" id="clip-w1"><div class="tl-clip-head"><span id="clip-w1-lbl">隐形水印</span></div><canvas id="cv-clip-w1"></canvas></div></div>
            <div class="tl-lane"><div class="tl-ghost" id="clip-fx-ghost" hidden></div><div class="tl-clip fx" id="clip-fx"><div class="tl-clip-head"><span id="clip-fx-lbl">破坏后录音</span></div><canvas id="cv-clip-fx"></canvas><div class="tl-stretch-delta" id="clip-fx-delta" hidden></div></div></div>
          </div>
        </div>
      </section>
    </div>`;

    document.querySelectorAll("#mon-tabs .pane-tab").forEach(t => t.addEventListener("click", () => {
      monitorTab = t.dataset.mtab;
      document.querySelectorAll("#mon-tabs .pane-tab").forEach(x => x.classList.toggle("active", x.dataset.mtab === monitorTab));
      paintMonitor(SG.audio.getState());
    }));

    // The workflow rail doubles as a jump control for the two setup steps.
    const jumpTo = id => {
      const el = document.getElementById(id);
      if (el) el.scrollIntoView({ block: "start", behavior: "smooth" });
    };
    [["step-card-1", "block-step1"], ["step-card-2", "block-step2"]].forEach(([cardId, blockId]) => {
      const card = document.getElementById(cardId);
      if (!card) return;
      const go = () => jumpTo(blockId);
      card.addEventListener("click", go);
      card.addEventListener("keydown", e => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); }
      });
    });
    document.getElementById("btn-play").addEventListener("click", () => SG.audio.toggle());
    document.getElementById("btn-rew").addEventListener("click", () => SG.audio.rewind());
    document.getElementById("btn-loop").addEventListener("click", () => SG.audio.setLoop(!SG.audio.getState().loop));
    document.querySelectorAll("#bus-switch .bus-btn, .tl-solo").forEach(b => b.addEventListener("click", () => SG.audio.setBus(b.dataset.bus)));
    document.getElementById("btn-embed").addEventListener("click", triggerEmbed);
    document.getElementById("btn-apply-fx").addEventListener("click", triggerAttack);
    document.getElementById("btn-rand").addEventListener("click", () => {
      currentBits = SG.randomBits32(); ++fxSeq; SG.state.lastAttack = null;
      renderInspectorBits(); updateStoryAndVerdict();
    });
    document.getElementById("insp-dur").addEventListener("input", e => {
      durationSec = Number(e.target.value);
      document.getElementById("dur-read").textContent = `${durationSec.toFixed(1)} 秒`;
    });
    document.querySelectorAll("#byte-chars .byte-char").forEach(inp => inp.addEventListener("input", () => {
      const str = Array.from(document.querySelectorAll("#byte-chars .byte-char")).map(el => el.value || " ").join("");
      currentBits = SG.textToBits32(str); ++fxSeq; SG.state.lastAttack = null;
      renderInspectorBits(); updateStoryAndVerdict();
    }));

    const fileIn = document.getElementById("nle-file");
    document.getElementById("btn-import").addEventListener("click", () => fileIn.click());
    fileIn.addEventListener("change", () => {
      const f = fileIn.files[0]; if (!f) return;
      const rd = new FileReader();
      rd.onload = () => { uploadedFile = { name: f.name, b64: rd.result }; renderMediaList(); triggerEmbed(); };
      rd.readAsDataURL(f);
    });
    document.getElementById("btn-rec").addEventListener("click", async () => {
      if (isRecording || !navigator.mediaDevices) return;
      const btn = document.getElementById("btn-rec");
      isRecording = true; btn.classList.add("rec-armed"); btn.textContent = "录音中 3s…";
      let stream = null;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const chunks = [], rec = new MediaRecorder(stream);
        const done = () => { if (stream) stream.getTracks().forEach(t => t.stop()); isRecording = false; btn.classList.remove("rec-armed"); btn.textContent = "现录 3 秒人声"; };
        rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
        rec.onerror = done;
        rec.onstop = () => {
          done();
          const rd = new FileReader();
          rd.onload = () => { uploadedFile = { name: "麦克风录音.webm", b64: rd.result }; renderMediaList(); triggerEmbed(); };
          rd.readAsDataURL(new Blob(chunks, { type: "audio/webm" }));
        };
        rec.start();
        setTimeout(() => { if (rec.state === "recording") rec.stop(); }, 3000);
      } catch (err) { if (stream) stream.getTracks().forEach(t => t.stop()); isRecording = false; btn.classList.remove("rec-armed"); btn.textContent = "现录 3 秒人声"; SG.toast("麦克风权限未开启：" + err.message); }
    });

    const scrub = (el, e) => {
      const rect = el.getBoundingClientRect();
      const { baseDur, fxDur } = previewFxDuration();
      const scaleDur = Math.max(baseDur, fxDur, 0.5) * 1.06;
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - 12) / Math.max(10, rect.width - 24)));
      SG.audio.seek(frac * scaleDur);
    };
    [document.getElementById("tl-ruler-wrap"), document.getElementById("tl-tracks")].forEach(el => {
      el.addEventListener("pointerdown", e => {
        if (e.target.closest("button")) return;
        el.setPointerCapture(e.pointerId); scrub(el, e);
        const mv = ev => scrub(el, ev);
        const up = () => { el.removeEventListener("pointermove", mv); el.removeEventListener("pointerup", up); };
        el.addEventListener("pointermove", mv); el.addEventListener("pointerup", up);
      });
    });
    document.getElementById("btn-dl-json").addEventListener("click", () => {
      if (!SG.state.activeSession) return;
      const atk = isCurrentAttackResult(SG.state.lastAttack) ? SG.state.lastAttack : null;
      const blob = new Blob([JSON.stringify({ session: { source: SG.state.activeSession.source, snr_db: SG.state.activeSession.snr_db, bits: SG.state.activeSession.bits }, attack: atk ? { spec: atk.attack_spec, correct: atk.correct, acc: atk.bit_acc_percent } : null }, null, 2)], { type: "application/json" });
      SG.downloadDataUrl(URL.createObjectURL(blob), "syncguard_report.json");
    });

    renderMediaList(); renderFxTiles(); renderFxInspector(); renderInspectorBits(); updateStoryAndVerdict();

    unsubAudio = SG.audio.subscribe(syncAudioUi);
    let resizeRaf = 0;
    const scheduleRedraw = () => {
      if (resizeRaf) return;
      resizeRaf = requestAnimationFrame(() => {
        resizeRaf = 0;
        updateTimelineGeometry();
        paintMonitor(SG.audio.getState());
      });
    };
    onWinResize = scheduleRedraw;
    window.addEventListener("resize", onWinResize);
    if (typeof ResizeObserver !== "undefined") {
      editorRO = new ResizeObserver(scheduleRedraw);
      const mf = document.getElementById("monitor-frame");
      const tl = document.getElementById("tl-tracks");
      if (mf) editorRO.observe(mf);
      if (tl) editorRO.observe(tl);
    }
    if (SG.state.activeSession) {
      updateReadouts(); updateTimelineGeometry(); syncAudioUi(SG.audio.getState());
      if (!isCurrentAttackResult(SG.state.lastAttack)) triggerAttack();
    } else if (SG.state.health && SG.state.health.status === "live") {
      triggerEmbed();
    }
  };
})(window.SG);
