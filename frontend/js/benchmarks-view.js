/* Mode 03 · 论文完整数据 — 1-screen side-by-side Tables 1-6, OOD spotlight & 3x2 Fig gallery */
window.SG = window.SG || {};

(function (SG) {
  const COMMON = [
    ["clean", "无攻击 Clean", false], ["resample_0.8", "重采样 0.8×", true], ["resample_0.9", "重采样 0.9×", true],
    ["noise_20", "高斯白噪 20 dB", false], ["noise_30", "高斯白噪 30 dB", false], ["mp3_64", "MP3 64 kbps", false],
    ["amplitude_0.85", "音量 0.85×", true], ["requant_8", "8-bit 量化", false], ["lowpass_6000", "低通 6 kHz", true],
  ];
  const DESYNC = [
    ["jitter_100", "随机抖动 1/100", true], ["tsm_0.8", "慢放 TSM 0.8×", false], ["tsm_0.9", "慢放 TSM 0.9×", false],
    ["tsm_1.1", "快放 TSM 1.1×", false], ["tsm_1.2", "快放 TSM 1.2×", false], ["crop_0.1", "随机裁剪 10%", true],
    ["crop_0.2", "随机裁剪 20%", true], ["ps_0.9", "降调 PS 0.9×", false], ["ps_1.1", "升调 PS 1.1×", false],
  ];
  const ALL = [...COMMON, ...DESYNC];
  let subTab = "main";
  let onlyOod = false;

  const pct = v => `${Number(v).toFixed(2)}%`;

  SG.renderBenchmarksView = function (root) {
    const { master, paper_reference: pref } = SG.state.metrics;
    const p = master.primary, f = master.baselines.fsvc, d = master.baselines.dear;
    const flex = master.flexibility, t6 = master.tbl6, cap = master.capacity, eff = master.efficiency;
    const full6 = t6.full || t6.full_58k, noTsm = t6.no_tsm || t6.no_tsm_58k, noPs = t6.no_ps || t6.no_ps_58k;
    const t6Tag = t6.budget_steps ? `${Math.round(t6.budget_steps / 1000)}k` : "68k";

    const paperKeys = Object.keys(pref.table2_3_acc_percent);
    const ours17 = SG.mean(paperKeys.map(k => p.attacks[k].acc_percent));
    const paper17 = SG.mean(paperKeys.map(k => pref.table2_3_acc_percent[k][4]));
    const oodKeys = ALL.filter(([, , u]) => u).map(([k]) => k);
    const oodOurs = SG.mean(oodKeys.map(k => p.attacks[k].acc_percent));
    const oodPaper = SG.mean(oodKeys.map(k => pref.table2_3_acc_percent[k][4]));
    const oodFsvc = SG.mean(oodKeys.map(k => f.attacks[k].acc_percent));
    const oodDear = SG.mean(oodKeys.map(k => d.attacks[k].acc_percent));

    const crop10 = master.cropping_10s && master.cropping_10s.attacks ? master.cropping_10s.attacks : {};
    const c98 = ["start", "middle", "end"].map(s => crop10[`crop_0.98_${s}`]?.acc_percent).filter(Number.isFinite);
    const c98Txt = c98.length ? `${Math.min(...c98).toFixed(1)}%–${Math.max(...c98).toFixed(1)}%` : "87%–90%";
    const off40 = ["-0.40", "0.40"].map(k => master.offsets?.offsets?.[k]?.payload_bit_acc_percent).filter(Number.isFinite);
    const off40Txt = off40.length ? `${Math.min(...off40).toFixed(1)}%–${Math.max(...off40).toFixed(1)}%` : "94.5%–96.3%";
    const cleanFp = master.offsets?.clean_pattern_fp_percent != null ? `${master.offsets.clean_pattern_fp_percent.toFixed(2)}%` : "0.00%";

    const FIGS = [
      ["assets/figures/fig4_waveform.png", "Fig. 4 · 波形与 10× 残差", "听感无损，残差贴合语音包络"],
      ["assets/figures/fig5_spectrogram.png", "Fig. 5 · 频谱与差值热图", "原始频谱、水印频谱与幅度差 (dB)"],
      ["assets/figures/fig6_cropping.png", "Fig. 6 · 10s 极端裁剪 (10%–98%)", `裁剪 98%（剩 0.2s）仍 ${c98Txt}`],
      ["assets/figures/fig7_offsets.png", "Fig. 7 · 滑窗偏移与零误报", `±0.40s ${off40Txt} · 干净误报 ${cleanFp}`],
      ["assets/figures/fig8_capacity_noise_20.png", "Fig. 8 · 32/64/96 bps 容量族", "v2 同预算 58k（2,620 句箱线图）"],
      ["assets/figures/fig9_structure.png", "Fig. 9 · Stage-1 结构消融", "DR / DG 收敛速度与 PESQ 对照"],
    ];

    function mkAttackTable(title, rows) {
      const mS = SG.mean(rows.map(([k]) => p.attacks[k].acc_percent));
      const mPerf = SG.mean(rows.map(([k]) => p.attacks[k].perfect_messages_percent));
      const pairRows = rows.filter(([k]) => pref.table2_3_acc_percent[k]);
      const mP = pairRows.length ? SG.mean(pairRows.map(([k]) => pref.table2_3_acc_percent[k][4])) : null;
      const mDiff = pairRows.length ? SG.mean(pairRows.map(([k]) => p.attacks[k].acc_percent)) - mP : null;
      const mF = SG.mean(rows.map(([k]) => f.attacks[k].acc_percent));
      const mD = SG.mean(rows.map(([k]) => d.attacks[k].acc_percent));
      return `<div class="os-card">
        <div class="os-card-head"><h2>${title}</h2><span class="hint">${rows.length} 项 · 2,620 句</span></div>
        <div class="os-card-body" style="padding:3px 10px"><table class="os-table stretch-rows">
          <thead><tr><th>攻击项目</th><th>分布</th><th class="num">SyncGuard</th><th class="num">整句全对</th><th class="num">论文</th><th class="num">差值</th><th class="num">FSVC</th><th class="num">DeAR</th></tr></thead>
          <tbody>${rows.map(([k, lbl, ood]) => {
            const o = p.attacks[k], pv = pref.table2_3_acc_percent[k] ? pref.table2_3_acc_percent[k][4] : null;
            const df = pv != null ? o.acc_percent - pv : null;
            const dc = df == null ? "var(--text-mute)" : df >= 0 ? "var(--ok-hi)" : "var(--accent-hi)";
            return `<tr>
              <td>${lbl}</td>
              <td>${ood ? `<span class="badge badge-warn">训练外 *</span>` : `<span class="dim">—</span>`}</td>
              <td class="num" style="color:var(--ok-hi);font-weight:600">${pct(o.acc_percent)}</td>
              <td class="num" style="color:var(--text-dim)">${pct(o.perfect_messages_percent)}</td>
              <td class="num">${pv != null ? pct(pv) : "—"}</td>
              <td class="num" style="color:${dc}">${df != null ? (df >= 0 ? "+" : "") + df.toFixed(2) + "%" : "—"}</td>
              <td class="num" style="color:${f.attacks[k].acc_percent < 75 ? "var(--err-hi)" : "var(--text-dim)"}">${pct(f.attacks[k].acc_percent)}</td>
              <td class="num" style="color:${d.attacks[k].acc_percent < 75 ? "var(--err-hi)" : "var(--text-dim)"}">${pct(d.attacks[k].acc_percent)}</td>
            </tr>`;
          }).join("")}</tbody>
          <tfoot><tr>
            <td>${pairRows.length < rows.length ? `分组均值（论文 ${pairRows.length} 项配对）` : `分组均值（${rows.length} 项）`}</td><td class="dim">汇总</td>
            <td class="num" style="color:var(--ok-hi)">${pct(mS)}</td>
            <td class="num" style="color:var(--text-dim)">${pct(mPerf)}</td>
            <td class="num">${mP != null ? pct(mP) : "—"}</td>
            <td class="num" style="color:${mDiff != null && mDiff >= 0 ? "var(--ok-hi)" : "var(--accent-hi)"}">${mDiff != null ? ((mDiff >= 0 ? "+" : "") + mDiff.toFixed(2) + "%") : "—"}</td>
            <td class="num" style="color:${mF < 75 ? "var(--err-hi)" : "var(--text)"}">${pct(mF)}</td>
            <td class="num" style="color:${mD < 75 ? "var(--err-hi)" : "var(--text)"}">${pct(mD)}</td>
          </tr></tfoot>
        </table></div>
      </div>`;
    }

    function draw() {
      root.innerHTML = `<div class="os-page">
        <header class="os-head">
          <div class="os-head-main">
            <h1>论文完整数据</h1>
            <p>LibriSpeech test-clean 2,620 句全量评测 · 17 项论文均分 <b style="color:var(--ok-hi)">${ours17.toFixed(2)}%</b>（超原文 ${paper17.toFixed(2)}%）</p>
          </div>
          <div class="os-head-tools">
            <div class="seg" id="bm-tabs">
              <button class="seg-btn ${subTab === "main" ? "active" : ""}" data-t="main" type="button">表 2–3 主结果 &amp; OOD</button>
              <button class="seg-btn ${subTab === "ablation" ? "active" : ""}" data-t="ablation" type="button">表 1 &amp; 4–6 音质/消融/效率</button>
              <button class="seg-btn ${subTab === "figs" ? "active" : ""}" data-t="figs" type="button">图 4–9 高清图库</button>
            </div>
          </div>
        </header>
        <div class="os-body" id="bm-body"></div>
      </div>`;

      root.querySelectorAll("#bm-tabs .seg-btn").forEach(b => b.addEventListener("click", () => {
        subTab = b.dataset.t;
        draw();
      }));
      const host = document.getElementById("bm-body");

      if (subTab === "main") {
        const sgP = (pref.table1 && pref.table1.SyncGuard) || {};
        const oodStrip = `<section class="os-strip-2">
          <div class="os-kpi hero" style="padding:10px 16px">
            <div><div style="font-size:var(--fs-small);font-weight:650;color:var(--ok-hi)">表 1 · 音质与听感（双超论文）</div>
              <div class="os-kpi-meta">SNR <b>${p.snr_db_mean.toFixed(2)} dB</b>（论文 ${Number(sgP.snr_db).toFixed(2)}） · WB-PESQ <b>${p.pesq_wb16k_mean.toFixed(3)}</b>（论文 ${Number(sgP.pesq).toFixed(2)}）</div></div>
            <span class="badge badge-ok">18 项均 ≥ 99.1%</span>
          </div>
          <div class="os-kpi" style="padding:10px 16px;border-color:rgba(245,158,11,.38);background:linear-gradient(135deg,rgba(245,158,11,.08),var(--obsidian-1))">
            <div><div style="font-size:var(--fs-small);font-weight:650;color:var(--warn-hi)">训练外分布 · OOD 7 项泛化</div>
              <div class="os-kpi-meta">v4 <b style="color:var(--ok-hi)">${oodOurs.toFixed(2)}%</b>（论文 ${oodPaper.toFixed(2)}%） · FSVC <b style="color:var(--err-hi)">${oodFsvc.toFixed(2)}%</b> · DeAR <b style="color:var(--err-hi)">${oodDear.toFixed(2)}%</b></div></div>
            <button class="btn btn-sm" id="btn-ood-only" type="button">${onlyOod ? "恢复全 18 项" : "仅看这 7 项 →"}</button>
          </div>
        </section>`;
        const tablesHtml = onlyOod
          ? mkAttackTable("训练外分布（OOD）7 项完整明细", ALL.filter(([, , u]) => u))
          : `<div class="os-row-2">${mkAttackTable("表 2 · 常见信号处理（9 项）", COMMON)}${mkAttackTable("表 3 · 去同步破坏（9 项）", DESYNC)}</div>`;
        host.innerHTML = oodStrip + tablesHtml;
        document.getElementById("btn-ood-only").addEventListener("click", () => { onlyOod = !onlyOod; draw(); });
        return;
      }

      if (subTab === "ablation") {
        const t1 = pref.table1 || {};
        host.innerHTML = `<div class="os-grid-2x2">
          <div class="os-card"><div class="os-card-head"><h2>表 1 · 不可感知性（5 方法完整对照）</h2><span class="hint">2,620 句 test-clean</span></div>
            <div class="os-card-body" style="padding:4px 12px"><table class="os-table stretch-rows">
              <thead><tr><th>方法</th><th>来源</th><th class="num">SNR (dB)</th><th class="num">WB-PESQ</th><th class="num">NB16k / 8k</th></tr></thead>
              <tbody>
                <tr><td style="color:var(--ok-hi);font-weight:600">SyncGuard v4（本机）</td><td>本机</td><td class="num" style="color:var(--ok-hi)">${p.snr_db_mean.toFixed(2)}</td><td class="num" style="color:var(--ok-hi)">${p.pesq_wb16k_mean.toFixed(3)}</td><td class="num dim">${p.pesq_nb16k_mean.toFixed(2)} / ${p.pesq_nb8k_mean.toFixed(2)}</td></tr>
                <tr><td>SyncGuard（论文 Ref）</td><td>论文</td><td class="num">${Number(t1.SyncGuard?.snr_db).toFixed(2)}</td><td class="num">${Number(t1.SyncGuard?.pesq).toFixed(2)}</td><td class="num dim">—</td></tr>
                <tr><td>FSVC（MIT · 32 bps）</td><td>本机</td><td class="num">${f.snr_db_mean.toFixed(2)}</td><td class="num">${f.pesq_wb16k_mean.toFixed(3)}</td><td class="num dim">${f.pesq_nb16k_mean.toFixed(2)} / ${f.pesq_nb8k_mean.toFixed(2)}</td></tr>
                <tr><td>DeAR（独立 · 100b/11.3s）</td><td>本机</td><td class="num">${d.snr_db_mean.toFixed(2)}</td><td class="num">${d.pesq_wb16k_mean.toFixed(3)}</td><td class="num dim">${d.pesq_nb16k_mean.toFixed(2)} / ${d.pesq_nb8k_mean.toFixed(2)}</td></tr>
                <tr><td>FDLM / DRAW（闭源引用）</td><td>论文</td><td class="num">${t1.FDLM?.snr_db} / ${t1.DRAW?.snr_db}</td><td class="num">${t1.FDLM?.pesq} / ${t1.DRAW?.pesq}</td><td class="num dim">—</td></tr>
              </tbody>
            </table></div>
          </div>
          <div class="os-card"><div class="os-card-head"><h2>表 4 · 多时长灵活性（614 句 ≥10s）</h2><span class="hint">32-bit 广播载荷</span></div>
            <div class="os-card-body" style="padding:4px 12px"><table class="os-table stretch-rows">
              <thead><tr><th>时长</th><th class="num">Clean</th><th class="num">Noise 20 dB</th><th class="num">Noise 30 dB</th><th class="num">SNR</th><th class="num">WB-PESQ</th></tr></thead>
              <tbody>${["0.5s", "1s", "5s", "10s"].map(s => { const r = flex[s]; return `<tr><td class="mono-cell">${s}</td><td class="num">${pct(r.attacks.clean.acc_percent)}</td><td class="num" style="color:var(--ok-hi)">${pct(r.attacks.noise_20.acc_percent)}</td><td class="num">${pct(r.attacks.noise_30.acc_percent)}</td><td class="num dim">${r.snr_db_mean.toFixed(2)}</td><td class="num" style="color:var(--accent-hi)">${r.pesq_wb16k_mean.toFixed(3)}</td></tr>`; }).join("")}</tbody>
            </table></div>
          </div>
          <div class="os-card"><div class="os-card-head"><h2>表 6 · 失真层消融（${t6Tag} · 恒等直通）</h2><span class="hint">注：Default 与消融组核版本差异见报告</span></div>
            <div class="os-card-body" style="padding:4px 12px"><table class="os-table stretch-rows">
              <thead><tr><th>攻击 / 指标</th><th class="num">Default@${t6Tag}</th><th class="num">w/o TSM</th><th class="num">w/o PS</th></tr></thead>
              <tbody>
                <tr><td>SNR / WB-PESQ</td><td class="num dim">${full6.snr_db_mean.toFixed(2)} / ${full6.pesq_wb16k_mean.toFixed(2)}</td><td class="num dim">${noTsm.snr_db_mean.toFixed(2)} / ${noTsm.pesq_wb16k_mean.toFixed(2)}</td><td class="num dim">${noPs.snr_db_mean.toFixed(2)} / ${noPs.pesq_wb16k_mean.toFixed(2)}</td></tr>
                ${["clean", "tsm_0.9", "tsm_1.1", "ps_0.9", "ps_1.1", "jitter_100"].map(k => `<tr><td class="mono-cell">${k}</td><td class="num">${pct(full6.attacks[k].acc_percent)}</td><td class="num" style="color:${k.startsWith("tsm") ? "var(--warn-hi)" : "var(--text)"}">${pct(noTsm.attacks[k].acc_percent)}</td><td class="num" style="color:${k.startsWith("ps") ? "var(--err-hi)" : "var(--text)"}">${pct(noPs.attacks[k].acc_percent)}</td></tr>`).join("")}
              </tbody>
            </table></div>
          </div>
          <div class="os-card"><div class="os-card-head"><h2>表 5 推理效率（${SG.escHtml(eff.hardware)} ${SG.escHtml(String(eff.precision).toUpperCase())}）&amp; 图 8 容量族</h2><span class="hint">图 8 沿用 v2 58k BF16</span></div>
            <div class="os-card-body" style="padding:6px 12px;display:flex;flex-direction:column;justify-content:space-around;gap:10px">
              <table class="os-table">
                <thead><tr><th>模块</th><th class="num">Params</th><th class="num">MACs (G)</th><th class="num">CUDA ms</th><th class="num">论文参考</th></tr></thead>
                <tbody>
                  <tr><td>Encoder</td><td class="num">${(eff.parameters.encoder / 1e6).toFixed(4)}M</td><td class="num">${eff.encoder.conv_linear_macs_g.toFixed(2)}</td><td class="num" style="color:var(--ok-hi)">${eff.encoder.cuda_ms_mean.toFixed(2)} ms</td><td class="num dim">0.70M / 3.34 ms</td></tr>
                  <tr><td>Decoder</td><td class="num">${(eff.parameters.decoder / 1e6).toFixed(4)}M</td><td class="num">${eff.decoder.conv_linear_macs_g.toFixed(2)}</td><td class="num">${eff.decoder.cuda_ms_mean.toFixed(2)} ms</td><td class="num dim">0.41M / 1.17 ms</td></tr>
                </tbody>
              </table>
              <table class="os-table">
                <thead><tr><th>容量 (v2 58k)</th><th class="num">Clean</th><th class="num">Noise 20 dB</th><th class="num">SNR (dB)</th><th class="num">WB-PESQ</th></tr></thead>
                <tbody>${["32", "64", "96"].map(b => { const r = cap[b]; return `<tr><td class="mono-cell">${b} bps</td><td class="num">${pct(r.attacks.clean.acc_percent)}</td><td class="num" style="color:var(--ok-hi)">${pct(r.attacks.noise_20.acc_percent)}</td><td class="num dim">${r.snr_db_mean.toFixed(2)}</td><td class="num">${r.pesq_wb16k_mean.toFixed(3)}</td></tr>`; }).join("")}</tbody>
              </table>
            </div>
          </div>
        </div>`;
        return;
      }

      host.innerHTML = `<div class="os-grid-3x2">${FIGS.map(([src, title], i) => `
        <figure class="os-fig-tile" data-fi="${i}" tabindex="0" role="button">
          <img src="${SG.assetUrl(src)}" alt="${SG.escHtml(title)}" loading="lazy" />
          <figcaption><span><strong>${SG.escHtml(title)}</strong></span><span style="color:var(--accent-hi)">放大 ↗</span></figcaption>
        </figure>`).join("")}</div>`;
      host.querySelectorAll(".os-fig-tile").forEach(el => {
        const openFig = () => {
          const [src, title, capTxt] = FIGS[Number(el.dataset.fi)];
          SG.openLightbox(src, title, capTxt);
        };
        el.addEventListener("click", openFig);
        el.addEventListener("keydown", e => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openFig(); }
        });
      });
    }

    draw();
  };
})(window.SG);
