/* Mode 05 · 方法改进 — pure +15 bonus rubric tab (2 standalone 1-screen method improvements) */
window.SG = window.SG || {};

(function (SG) {
  let activeImp = "imp1";

  function psChartSvg(oldPts, newPts, worstPt) {
    const W = 720, H = 430, P = { l: 58, r: 26, t: 26, b: 44 };
    const iw = W - P.l - P.r, ih = H - P.t - P.b;
    const xM = x => P.l + ((x - 0.895) / 0.21) * iw;
    const yM = y => P.t + (1 - (y - 48) / 54) * ih;
    const yGrid = [50, 65, 80, 95, 100].map(v =>
      `<line x1="${P.l}" y1="${yM(v).toFixed(1)}" x2="${W - P.r}" y2="${yM(v).toFixed(1)}" stroke="var(--grid-line)"/>` +
      `<text x="${P.l - 8}" y="${(yM(v) + 5).toFixed(1)}" text-anchor="end" fill="#c5d0e4" font-size="14" font-family="SF Mono,monospace">${v}%</text>`
    ).join("");
    const xGrid = [0.90, 0.92, 0.95, 0.98, 1.00, 1.02, 1.05, 1.08, 1.10].map(v =>
      `<line x1="${xM(v).toFixed(1)}" y1="${P.t}" x2="${xM(v).toFixed(1)}" y2="${H - P.b}" stroke="var(--grid-line)" stroke-dasharray="2 5" opacity=".7"/>` +
      `<text x="${xM(v).toFixed(1)}" y="${H - P.b + 22}" text-anchor="middle" fill="#c5d0e4" font-size="13.5" font-family="SF Mono,monospace">${v.toFixed(2)}×</text>`
    ).join("");
    const mk = (pts, color, dash, hero) => {
      const d = pts.map((pt, i) => `${i === 0 ? "M" : "L"}${xM(pt.x).toFixed(1)},${yM(pt.y).toFixed(1)}`).join(" ");
      const area = hero ? `<path d="${d} L${xM(pts[pts.length - 1].x).toFixed(1)},${H - P.b} L${xM(pts[0].x).toFixed(1)},${H - P.b} Z" fill="url(#impArea)"/>` : "";
      const dots = pts.map(pt => `<circle cx="${xM(pt.x).toFixed(1)}" cy="${yM(pt.y).toFixed(1)}" r="${hero ? 4 : 3.2}" fill="${hero ? "#0c1017" : "var(--warn)"}" stroke="${color}" stroke-width="${hero ? 2.4 : 1.8}"><title>${pt.x.toFixed(2)}× · ${pt.y.toFixed(2)}%</title></circle>`).join("");
      return `${area}<path d="${d}" fill="none" stroke="${color}" stroke-width="${hero ? 2.4 : 1.8}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>${dots}`;
    };
    const ann = worstPt ? `<text x="${xM(worstPt.x).toFixed(1)}" y="${(yM(worstPt.y) + 20).toFixed(1)}" text-anchor="middle" fill="var(--warn-hi)" font-size="13.5" font-weight="600" font-family="SF Mono,monospace">原离散 ${worstPt.y.toFixed(1)}%</text>` : "";
    return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%;display:block" preserveAspectRatio="xMidYMid meet">
      <defs><linearGradient id="impArea" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#4e9cff" stop-opacity=".32"/><stop offset="100%" stop-color="#4e9cff" stop-opacity="0"/></linearGradient></defs>
      ${yGrid}${xGrid}${mk(oldPts, "var(--warn)", "6 4", false)}${mk(newPts, "var(--accent)", "", true)}${ann}
    </svg>`;
  }

  SG.renderImproveView = function (root) {
    const { master, prior_discrete_ps_dev: prior, paper_reference: pref } = SG.state.metrics;
    const psPts = Object.entries(master.ps_grid.attacks).map(([k, v]) => ({ x: parseFloat(k.split("_")[1]), y: v.acc_percent })).sort((a, b) => a.x - b.x);
    const oldPts = prior.points.map(pt => ({ x: pt.ratio, y: pt.acc }));
    const worstPts = oldPts.filter(p => ![0.9, 0.99, 1.01, 1.1].some(r => Math.abs(r - p.x) < 1e-6)).sort((a, b) => a.y - b.y).slice(0, 2).sort((a, b) => a.x - b.x);
    const worstTxt = worstPts.length === 2 ? `${worstPts[0].y.toFixed(1)}% / ${worstPts[1].y.toFixed(1)}%` : "53.6% / 58.6%";
    const psMin = Math.min(...psPts.map(p => p.y)), psMax = Math.max(...psPts.map(p => p.y));
    const ps95 = master.ps_grid.attacks["ps_0.95"].acc_percent, ps105 = master.ps_grid.attacks["ps_1.05"].acc_percent;
    const jit = master.primary.attacks.jitter_100, res08 = master.primary.attacks["resample_0.8"].acc_percent, lp6k = master.primary.attacks["lowpass_6000"].acc_percent;
    const paperKeys = Object.keys(pref.table2_3_acc_percent);
    const ours17 = SG.mean(paperKeys.map(k => master.primary.attacks[k].acc_percent));

    function draw() {
      root.innerHTML = `<div class="os-page">
        <header class="os-head">
          <div class="os-head-main">
            <h1>方法改进</h1>
            <p>原方法局限复现、机理归因与针对性改进验证</p>
          </div>
          <div class="os-head-tools">
            <div class="seg" id="imp-tabs">
              <button class="seg-btn ${activeImp === "imp1" ? "active" : ""}" data-i="imp1" type="button">改进一 · 连续变调与纯变速泛化</button>
              <button class="seg-btn ${activeImp === "imp2" ? "active" : ""}" data-i="imp2" type="button">改进二 · 7.32 kHz 抗混叠掩码</button>
            </div>
          </div>
        </header>
        <div class="os-body" id="imp-body"></div>
      </div>`;

      root.querySelectorAll("#imp-tabs .seg-btn").forEach(b => b.addEventListener("click", () => {
        activeImp = b.dataset.i;
        draw();
      }));
      const host = document.getElementById("imp-body");

      if (activeImp === "imp1") {
        host.innerHTML = `<div class="imp-split">
          <section class="os-card">
            <div class="os-card-head">
              <h2>从问题定位到方法改进</h2>
              <span class="hint">17 项论文均分 ${ours17.toFixed(2)}%</span>
            </div>
            <div class="imp-flow-wrap pane-scroll">
              <div class="imp-flow">
                <article class="imp-step is-problem">
                  <div class="imp-step-head"><span class="imp-step-title">现象与实测瓶颈</span><span class="imp-step-tag">01</span></div>
                  <p>原论文仅验证离散 0.9× 与 1.1× 声码器变调，但真实剪辑与倍速播放中常见任意中间倍率（0.95× / 1.05×）和无声码器纯变速。复现原方案后实测发现：中间倍率准确率骤降至 <b>${worstTxt}</b>，纯变速 0.95× 仅 <b>71.31%</b>（整句 1.6%），训练外随机抖动也停在 <b>86.47%</b>。</p>
                  <div class="imp-step-chips"><span class="badge badge-warn">中间变调 ${worstTxt}</span><span class="badge badge-warn">纯变速 71.31%</span><span class="badge badge-warn">抖动 86.47%</span></div>
                </article>
                <article class="imp-step">
                  <div class="imp-step-head"><span class="imp-step-title">机理归因</span><span class="imp-step-tag">02</span></div>
                  <p>离散倍率训练使解码器退化为死记固定频移槽位；同时，单一相位声码器变调会让解码器依赖声码器平滑伪影。一旦输入变为无声码器的纯变速，或本质为「<b>1.01× 变速叠加 19.7 dB 删点毛刺</b>」的随机抖动，原有判别特征随之失效。</p>
                  <div class="imp-step-chips"><span class="badge badge-accent">离散槽位过拟合</span><span class="badge badge-accent">声码器伪影依赖</span><span class="badge">1.01× + 19.7 dB 毛刺</span></div>
                </article>
                <article class="imp-step is-solution">
                  <div class="imp-step-head"><span class="imp-step-title">改进方案</span><span class="imp-step-tag">03</span></div>
                  <p>将离散单核变调替换为<b>多核连续 sinc 变调</b>，并在训练失真层引入<b>无声码器纯变速（speed_resample）</b>与<b>中强度复合噪声</b>，全程严格不接触任何训练外攻击。模型学到与声码器伪影解耦的频移不变表示，0.90×–1.10× 全区间抬升至 <b>${psMin.toFixed(2)}%–${psMax.toFixed(2)}%</b>。</p>
                  <div class="imp-step-chips"><span class="badge badge-ok">多核连续 sinc 变调</span><span class="badge badge-ok">speed_resample</span><span class="badge badge-ok">零训练外泄漏</span></div>
                </article>
              </div>
            </div>
          </section>
          <section class="imp-evidence">
            <div class="os-card" style="flex:1">
              <div class="os-card-head">
                <h2>连续变调泛化曲线（0.90× – 1.10×）</h2>
                <div class="chart-legend">
                  <span class="legend-item"><i class="legend-swatch" style="background:var(--accent)"></i>改进后 (${master.ps_grid.utterances} 句 test-clean)</span>
                  <span class="legend-item"><i class="legend-swatch dashed"></i>原离散方案 (dev-clean)</span>
                </div>
              </div>
              <div class="os-card-body" style="padding:8px 12px;overflow:hidden">${psChartSvg(oldPts, psPts, worstPts[0])}</div>
            </div>
            <div class="imp-delta-3">
              <div class="imp-delta-card hero">
                <span class="imp-delta-lbl">中间变调 0.95× / 1.05×</span>
                <div class="imp-delta-val"><span class="imp-old-row">原 <span class="imp-old">${worstTxt}</span> →</span><strong class="imp-new">${ps95.toFixed(2)}% / ${ps105.toFixed(2)}%</strong></div>
                <span class="imp-delta-sub">2,620 句全区间均 ≥ ${psMin.toFixed(2)}%</span>
              </div>
              <div class="imp-delta-card hero">
                <span class="imp-delta-lbl">无声码器纯变速 0.95×</span>
                <div class="imp-delta-val"><span class="imp-old-row">原 <span class="imp-old">71.31%</span> →</span><strong class="imp-new">99.44%</strong></div>
                <span class="imp-delta-sub">dev 诊断 · 整句全对 1.6% → 88.3%</span>
              </div>
              <div class="imp-delta-card hero">
                <span class="imp-delta-lbl">训练外抖动 jitter_100</span>
                <div class="imp-delta-val"><span class="imp-old-row">原 <span class="imp-old">86.47%</span> →</span><strong class="imp-new">${jit.acc_percent.toFixed(2)}%</strong></div>
                <span class="imp-delta-sub">2,620 句 · 整句全对 3.4% → ${jit.perfect_messages_percent.toFixed(1)}%</span>
              </div>
            </div>
          </section>
        </div>`;
      } else {
        host.innerHTML = `<div class="imp-split">
          <section class="os-card">
            <div class="os-card-head">
              <h2>从问题定位到方法改进</h2>
              <span class="hint">零新增参数 · 零额外延迟</span>
            </div>
            <div class="imp-flow-wrap pane-scroll">
              <div class="imp-flow">
                <article class="imp-step is-problem">
                  <div class="imp-step-head"><span class="imp-step-title">现象与实测瓶颈</span><span class="imp-step-tag">01</span></div>
                  <p>16 kHz 语音在 8 kHz 以上本无人声能量（测试集窄带说话人 8463 甚至在 7.4 kHz 存在硬件截断），重采样后会在高频区引入镜像混叠。未加频谱截断时，训练外 <code>resample_0.8</code> 跌至 <b>96.22%</b>；即便粗截到 9.0 kHz，说话人 8463 的 74 句在 <code>ps_1.1</code> 下仍单独跌至 <b>69.55%</b>。</p>
                  <div class="imp-step-chips"><span class="badge badge-warn">说话人 8463: 69.55%</span><span class="badge badge-warn">重采样 0.8×: 96.22%</span></div>
                </article>
                <article class="imp-step">
                  <div class="imp-step-head"><span class="imp-step-title">机理归因</span><span class="imp-step-tag">02</span></div>
                  <p>未约束高频入口的解码器会走捷径——直接利用 <b>&gt; 7.4 kHz 的空带悬崖边缘</b>反推变调倍率。一旦音频经重采样出现 9–11 kHz 混叠镜像，或遇到窄带录设备的硬件滚降，解码器就会误判频移比例并触发错误补偿。</p>
                  <div class="imp-step-chips"><span class="badge badge-accent">空带悬崖捷径</span><span class="badge badge-accent">9–11 kHz 混叠镜像</span></div>
                </article>
                <article class="imp-step is-solution">
                  <div class="imp-step-head"><span class="imp-step-title">改进方案</span><span class="imp-step-tag">03</span></div>
                  <p>在解码器 STFT 输入端加入<b>零参数 7.32 kHz（bin 340）静态抗混叠掩码</b>，恒定屏蔽 bin 340–512 无语音高频带，迫使网络仅在有效人声频带内解码。说话人 8463 跃升至 <b>99.24%</b>，重采样与 6 kHz 低通均达 <b>100.00%</b>。</p>
                  <div class="imp-step-chips"><span class="badge badge-ok">bin 340 静态掩码</span><span class="badge badge-ok">+0 Params</span><span class="badge badge-ok">0 额外延迟</span></div>
                </article>
              </div>
            </div>
          </section>
          <section class="imp-evidence">
            <div class="os-card" style="flex:1">
              <div class="os-card-head">
                <h2>7.32 kHz 抗混叠带限与同说话人修复对比</h2>
                <span class="hint">22.05 kHz 采样 · 513 STFT 频点</span>
              </div>
              <div class="os-card-body" style="display:flex;flex-direction:column;justify-content:space-around;gap:14px">
                <div>
                  <div style="font-size:var(--fs-small);font-weight:600;margin-bottom:8px;color:var(--text)">STFT 输入频谱掩码（bin 0–339 保留，bin 340–512 置零）</div>
                  <div class="spec-bar" style="height:52px">
                    <div class="spec-seg-keep">0 – 7.32 kHz · 有效人声与水印解码区</div>
                    <div class="spec-seg-cut">7.32 – 11.0 kHz · 空带 / 混叠屏蔽</div>
                  </div>
                  <div class="spec-axis"><span>0 kHz</span><span>6.0 kHz 低通</span><span style="color:var(--ok-hi)">7.32 kHz 截断</span><span>8.0 kHz 上限</span><span>11.025 kHz</span></div>
                  <div class="imp-zones">
                    <div class="imp-zone"><b style="color:var(--accent-hi)">0 – 6.0 kHz</b><span>核心语音频带，抗 6 kHz 低通</span></div>
                    <div class="imp-zone"><b style="color:var(--ok-hi)">6.0 – 7.32 kHz</b><span>高频过渡保留，避开 7.4 kHz 悬崖</span></div>
                    <div class="imp-zone"><b style="color:var(--err-hi)">7.32 – 11.0 kHz</b><span>强制置零，消除重采样镜像混叠</span></div>
                  </div>
                </div>
                <div style="display:flex;flex-direction:column;gap:12px;background:var(--inset);padding:14px 16px;border-radius:var(--radius);border:1px solid var(--line-soft)">
                  <div style="font-size:var(--fs-small);font-weight:600;color:var(--text)">窄带说话人 8463 同 74 句对照（ps_1.1 位准确率）</div>
                  <div><div style="display:flex;justify-content:space-between;font-size:var(--fs-micro);margin-bottom:5px"><span class="dim">9.0 kHz 截断（仍受 7.4 kHz 硬件悬崖误导）</span><b style="color:var(--err-hi);font-family:var(--font-mono)">69.55%</b></div><div class="bar"><i class="err" style="width:69.55%"></i></div></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:var(--fs-micro);margin-bottom:5px"><span style="color:var(--ok-hi)">改进后 · 7.32 kHz 抗混叠掩码（v4, 2,350 / 2,368 bit）</span><b style="color:var(--ok-hi);font-family:var(--font-mono)">99.24%</b></div><div class="bar"><i class="ok" style="width:99.24%"></i></div></div>
                </div>
              </div>
            </div>
            <div class="imp-delta-3">
              <div class="imp-delta-card hero">
                <span class="imp-delta-lbl">窄带说话人 8463（74 句）</span>
                <div class="imp-delta-val"><span class="imp-old-row">原 <span class="imp-old">69.55%</span> →</span><strong class="imp-new">99.24%</strong></div>
                <span class="imp-delta-sub">ps_1.1 净提升 +29.69%</span>
              </div>
              <div class="imp-delta-card hero">
                <span class="imp-delta-lbl">重采样 0.8× / 低通 6 kHz</span>
                <div class="imp-delta-val"><span class="imp-old-row">原 <span class="imp-old">96.22%</span> →</span><strong class="imp-new">${res08.toFixed(2)}% / ${lp6k.toFixed(2)}%</strong></div>
                <span class="imp-delta-sub">两项训练外攻击均满分</span>
              </div>
              <div class="imp-delta-card">
                <span class="imp-delta-lbl">模型参数与推理开销</span>
                <div class="imp-delta-val"><span class="imp-old-row">静态 bin 340 掩码</span><strong class="imp-new accent">+0 Params</strong></div>
                <span class="imp-delta-sub">不增加任何可训练参数或延迟</span>
              </div>
            </div>
          </section>
        </div>`;
      }
    }

    draw();
  };
})(window.SG);
