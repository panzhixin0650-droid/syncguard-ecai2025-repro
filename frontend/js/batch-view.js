/* Mode 02 · 方法对比 — 1-screen 12-attack live sweep & side-by-side 18-attack table */
window.SG = window.SG || {};

(function (SG) {
  const SUITE = [
    { spec: "clean", name: "无攻击 Clean", unseen: false },
    { spec: "noise_20", name: "白噪声 20 dB", unseen: false },
    { spec: "mp3_64", name: "MP3 64 kbps", unseen: false },
    { spec: "lowpass_6000", name: "低通 6 kHz", unseen: true },
    { spec: "resample_0.8", name: "重采样 0.8×", unseen: true },
    { spec: "tsm_0.8", name: "慢放 TSM 0.8×", unseen: false },
    { spec: "tsm_1.2", name: "快放 TSM 1.2×", unseen: false },
    { spec: "crop_0.2_middle", name: "中间裁剪 20%", unseen: true },
    { spec: "ps_0.9", name: "降调 PS 0.9×", unseen: false },
    { spec: "ps_1.05", name: "中间变调 1.05×", unseen: false },
    { spec: "ps_1.1", name: "升调 PS 1.1×", unseen: false },
    { spec: "jitter_100", name: "随机抖动 1/100", unseen: true },
  ];
  const BASE_KEY = {
    clean: "clean", noise_20: "noise_20", mp3_64: "mp3_64", lowpass_6000: "lowpass_6000",
    "resample_0.8": "resample_0.8", "tsm_0.8": "tsm_0.8", "tsm_1.2": "tsm_1.2",
    "crop_0.2_middle": "crop_0.2", "ps_0.9": "ps_0.9", "ps_1.05": null, "ps_1.1": "ps_1.1", jitter_100: "jitter_100",
  };
  const DESYNC = ["jitter_100", "tsm_0.8", "tsm_0.9", "tsm_1.1", "tsm_1.2", "crop_0.1", "crop_0.2", "ps_0.9", "ps_1.1"];
  const COMMON_ROWS = [
    ["clean", "无攻击 Clean", false], ["resample_0.8", "重采样 0.8×", true], ["resample_0.9", "重采样 0.9×", true],
    ["noise_20", "高斯白噪 20 dB", false], ["noise_30", "高斯白噪 30 dB", false], ["mp3_64", "MP3 64 kbps", false],
    ["amplitude_0.85", "音量 0.85×", true], ["requant_8", "8-bit 量化", false], ["lowpass_6000", "低通 6 kHz", true],
  ];
  const DESYNC_ROWS = [
    ["jitter_100", "随机抖动 1/100", true], ["tsm_0.8", "慢放 TSM 0.8×", false], ["tsm_0.9", "慢放 TSM 0.9×", false],
    ["tsm_1.1", "快放 TSM 1.1×", false], ["tsm_1.2", "快放 TSM 1.2×", false], ["crop_0.1", "随机裁剪 10%", true],
    ["crop_0.2", "随机裁剪 20%", true], ["ps_0.9", "降调 PS 0.9×", false], ["ps_1.1", "升调 PS 1.1×", false],
  ];

  let subMode = "live";
  let sweepRunning = false;
  let activeSweepSeq = 0;
  let selectedSid = null;

  SG.renderBatchView = function (root) {
    const { master } = SG.state.metrics;
    const p = master.primary, f = master.baselines.fsvc, d = master.baselines.dear;
    const samples = SG.state.samples || [];
    const avg = (obj, keys) => SG.mean(keys.map(k => obj.attacks[k].acc_percent));
    const dSg = avg(p, DESYNC), dF = avg(f, DESYNC), dD = avg(d, DESYNC);
    const allAvg = obj => SG.mean(Object.values(obj.attacks).map(v => v.acc_percent));
    const myGen = SG.viewGen;

    function draw() {
      root.innerHTML = `<div class="os-page">
        <header class="os-head">
          <div class="os-head-main">
            <h1>方法对比</h1>
            <p>同一套常见与去同步攻击，对比 SyncGuard v4 与 FSVC / DeAR</p>
          </div>
          <div class="os-head-tools">
            <div class="seg" id="batch-sub">
              <button class="seg-btn ${subMode === "live" ? "active" : ""}" data-m="live" type="button">现场 12 项实测</button>
              <button class="seg-btn ${subMode === "table" ? "active" : ""}" data-m="table" type="button">全量 18 项对照表</button>
            </div>
          </div>
        </header>

        <section class="os-kpi-3">
          <div class="os-kpi hero">
            <div><div style="font-size:13px;font-weight:600;color:var(--ok-hi)">SyncGuard v4 · 本方案</div><div class="os-kpi-meta">18 项均值 ${allAvg(p).toFixed(2)}% · SNR ${p.snr_db_mean.toFixed(2)} dB · PESQ ${p.pesq_wb16k_mean.toFixed(3)}</div></div>
            <div style="text-align:right"><div class="os-kpi-val">${dSg.toFixed(2)}%</div><div class="os-kpi-meta">去同步 9 项均分</div></div>
          </div>
          <div class="os-kpi">
            <div><div style="font-size:13px;font-weight:600">FSVC · MIT 固定版本</div><div class="os-kpi-meta">18 项均值 ${allAvg(f).toFixed(2)}% · 较本方案低 ${(dSg - dF).toFixed(1)}%</div></div>
            <div style="text-align:right"><div class="os-kpi-val" style="color:var(--text-dim)">${dF.toFixed(2)}%</div><div class="os-kpi-meta">去同步 9 项均分</div></div>
          </div>
          <div class="os-kpi">
            <div><div style="font-size:13px;font-weight:600">DeAR · 独立卷积复现</div><div class="os-kpi-meta">18 项均值 ${allAvg(d).toFixed(2)}% · 较本方案低 ${(dSg - dD).toFixed(1)}%</div></div>
            <div style="text-align:right"><div class="os-kpi-val" style="color:var(--text-dim)">${dD.toFixed(2)}%</div><div class="os-kpi-meta">去同步 9 项均分</div></div>
          </div>
        </section>

        <div class="os-body" id="batch-body"></div>
      </div>`;

      root.querySelectorAll("#batch-sub .seg-btn").forEach(b => b.addEventListener("click", () => {
        subMode = b.dataset.m;
        draw();
      }));

      const host = document.getElementById("batch-body");
      if (subMode === "table") {
        const mkTbl = (title, rows) => {
          const mS = SG.mean(rows.map(([k]) => p.attacks[k].acc_percent));
          const mF = SG.mean(rows.map(([k]) => f.attacks[k].acc_percent));
          const mD = SG.mean(rows.map(([k]) => d.attacks[k].acc_percent));
          return `<div class="os-card">
          <div class="os-card-head"><h2>${title}</h2><span class="hint">2,620 句 test-clean 全量</span></div>
          <div class="os-card-body" style="padding:4px 12px"><table class="os-table stretch-rows">
            <thead><tr><th>攻击项目</th><th>分布</th><th class="num">SyncGuard</th><th class="num">FSVC</th><th class="num">DeAR</th></tr></thead>
            <tbody>${rows.map(([k, lbl, ood]) => {
              const s = p.attacks[k].acc_percent, fv = f.attacks[k].acc_percent, dv = d.attacks[k].acc_percent;
              return `<tr>
                <td>${lbl}</td>
                <td>${ood ? `<span class="badge badge-warn">训练外 *</span>` : `<span class="dim">—</span>`}</td>
                <td class="num" style="color:var(--ok-hi);font-weight:600">${s.toFixed(2)}%</td>
                <td class="num" style="color:${fv < 75 ? "var(--err-hi)" : "var(--text-dim)"}">${fv.toFixed(2)}%</td>
                <td class="num" style="color:${dv < 75 ? "var(--err-hi)" : "var(--text-dim)"}">${dv.toFixed(2)}%</td>
              </tr>`;
            }).join("")}</tbody>
            <tfoot><tr><td>分组均值（${rows.length} 项）</td><td class="dim">汇总</td><td class="num" style="color:var(--ok-hi)">${mS.toFixed(2)}%</td><td class="num" style="color:${mF < 75 ? "var(--err-hi)" : "var(--text)"}">${mF.toFixed(2)}%</td><td class="num" style="color:${mD < 75 ? "var(--err-hi)" : "var(--text)"}">${mD.toFixed(2)}%</td></tr></tfoot>
          </table></div>
        </div>`;
        };
        host.innerHTML = `<div class="os-row-2">${mkTbl("表 2 · 常见信号处理（9 项）", COMMON_ROWS)}${mkTbl("表 3 · 去同步破坏（9 项）", DESYNC_ROWS)}</div>`;
        return;
      }

      const cached = SG.state.lastSweep;
      const curSid = selectedSid || (cached ? cached.sid : (samples[0] ? samples[0].id : "1089-134686-0000"));
      selectedSid = curSid;
      host.innerHTML = `<div class="os-card" style="flex:1">
        <div class="os-card-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <h2>12 项现场攻防实测（暗号 ECAI · 32-bit）</h2>
            <select class="nle-select" id="batch-sample" style="height:30px;padding:0 10px;font-size:12.5px">
              ${samples.map((s, i) => `<option value="${SG.escHtml(s.id)}" ${s.id === curSid ? "selected" : ""}>测试人声 #${i + 1} · 说话人 ${SG.escHtml(s.speaker)}</option>`).join("")}
            </select>
            <button class="btn btn-primary btn-sm" id="btn-run-sweep" type="button">一键跑完 12 项实测</button>
            <button class="btn btn-sm" id="b-play-wm" type="button" ${cached && cached.marked_wav ? "" : "disabled"}>试听水印音频</button>
          </div>
          <div class="status-chips os-chip-gap" style="gap:6px">
            <span class="chip"><span>SNR</span><b id="b-snr">${cached ? cached.snr_db.toFixed(2) + " dB" : "—"}</b></span>
            <span class="chip"><span>12 项均分</span><b id="b-avg" style="color:var(--ok-hi)">${cached ? cached.avg.toFixed(2) + "%" : "—"}</b></span>
            <span class="chip"><span>耗时</span><b id="b-ms">${cached ? cached.embed_ms.toFixed(0) + " ms" : "—"}</b></span>
          </div>
        </div>
        <div class="os-sweep-grid" id="batch-sweep-rows"></div>
        <div style="flex:none;padding:6px 14px;border-top:1px solid var(--line-soft);font-size:var(--fs-micro);color:var(--text-dim)">
          右侧 FSVC / DeAR 为 2,620 句全量参考 · 1.05× 基线未测同倍率记为 —
        </div>
      </div>`;

      const sampleSel = document.getElementById("batch-sample");
      const runBtn = document.getElementById("btn-run-sweep");
      const playBtn = document.getElementById("b-play-wm");

      function renderGrid(results) {
        const gridEl = document.getElementById("batch-sweep-rows");
        if (!gridEl) return;
        const bySpec = Object.fromEntries((results || []).map(r => [r.attack || r.spec, r]));
        gridEl.innerHTML = SUITE.map((item, i) => {
          const r = bySpec[item.spec], bk = BASE_KEY[item.spec];
          const fv = bk && f.attacks[bk] ? f.attacks[bk].acc_percent : null;
          const dv = bk && d.attacks[bk] ? d.attacks[bk].acc_percent : null;
          const okBits = r ? (r.correct != null ? r.correct : r.correct_bits) : null;
          const liveTxt = r ? `<b style="color:${r.acc_percent >= 97 ? "var(--ok-hi)" : "var(--warn-hi)"};font-family:var(--font-mono);font-size:var(--fs-small);white-space:nowrap">${okBits}/32</b>` : `<span style="color:var(--text-mute);font-size:var(--fs-micro);white-space:nowrap">待实测</span>`;
          const pctW = r ? r.acc_percent : 0;
          return `<div class="os-sweep-item ${item.unseen ? "is-ood" : ""}">
            <div style="min-width:0;display:flex;align-items:center;gap:6px">
              <span style="font-size:var(--fs-small);font-weight:600;color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${item.name}</span>
              ${item.unseen ? `<span class="badge badge-warn" style="height:20px;padding:0 6px;flex:none">训练外</span>` : ""}
            </div>
            <div style="display:flex;align-items:center;gap:10px;min-width:0">
              <div class="bar" style="flex:1"><i class="${pctW >= 97 ? "ok" : "warn"}" style="width:${pctW}%"></i></div>
              ${liveTxt}
            </div>
            <div style="font-size:var(--fs-micro);font-family:var(--font-mono);color:var(--text-dim);display:flex;flex-direction:column;gap:2px;text-align:right">
              <span>FSVC <b style="color:${fv != null && fv < 75 ? "var(--err-hi)" : "var(--text)"}">${fv == null ? "—" : fv.toFixed(1) + "%"}</b></span>
              <span>DeAR <b style="color:${dv != null && dv < 75 ? "var(--err-hi)" : "var(--text)"}">${dv == null ? "—" : dv.toFixed(1) + "%"}</b></span>
            </div>
          </div>`;
        }).join("");
      }

      function syncLiveUi() {
        const gridEl = document.getElementById("batch-sweep-rows");
        if (!gridEl) return;
        const c = SG.state.lastSweep;
        const snrEl = document.getElementById("b-snr");
        const avgEl = document.getElementById("b-avg");
        const msEl = document.getElementById("b-ms");
        const selEl = document.getElementById("batch-sample");
        const rBtn = document.getElementById("btn-run-sweep");
        const pBtn = document.getElementById("b-play-wm");
        if (selEl) {
          const wantSid = selectedSid || (c ? c.sid : null);
          if (wantSid && selEl.value !== wantSid) selEl.value = wantSid;
          selEl.disabled = sweepRunning;
        }
        if (snrEl) snrEl.textContent = c ? `${c.snr_db.toFixed(2)} dB` : "—";
        if (avgEl) avgEl.textContent = c ? `${c.avg.toFixed(2)}%` : "—";
        if (msEl) msEl.textContent = c ? `${c.embed_ms.toFixed(0)} ms` : "—";
        if (rBtn) {
          rBtn.disabled = sweepRunning;
          rBtn.textContent = sweepRunning ? "实测运行中…" : "一键跑完 12 项实测";
        }
        if (pBtn) pBtn.disabled = !(c && c.marked_wav);
        renderGrid(c ? c.results : null);
      }

      sampleSel.addEventListener("change", () => { selectedSid = sampleSel.value; });
      syncLiveUi();
      runBtn.addEventListener("click", async () => {
        const mySeq = ++activeSweepSeq, sid = sampleSel.value;
        selectedSid = sid;
        sweepRunning = true;
        syncLiveUi();
        try {
          const emb = await SG.apiPost("/api/embed", { sample_id: sid, duration_sec: 2.0, bits: SG.textToBits32("ECAI"), _for_sweep: true });
          if (mySeq !== activeSweepSeq) return;
          const sw = await SG.apiPost("/api/attack-sweep", { session_id: emb.session_id });
          if (mySeq !== activeSweepSeq) return;
          const meanAcc = SG.mean(sw.results.map(r => r.acc_percent));
          selectedSid = sid;
          SG.state.lastSweep = { sid, snr_db: emb.snr_db, avg: meanAcc, embed_ms: emb.embed_ms, marked_wav: emb.marked_wav, results: sw.results };
        } catch (err) {
          if (mySeq === activeSweepSeq && myGen === SG.viewGen) SG.toast("现场攻防实测失败：" + err.message);
        } finally {
          if (mySeq === activeSweepSeq) sweepRunning = false;
          syncLiveUi();
        }
      });
      playBtn.addEventListener("click", async () => {
        const c = SG.state.lastSweep;
        if (c && c.marked_wav) await SG.audio.playPreview(c.marked_wav);
      });
    }

    draw();
  };
})(window.SG);
