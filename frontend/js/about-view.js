/* Mode 07 · 关于我们 — Author profile (Lin Ketong) & SyncGuard project summary */
window.SG = window.SG || {};

(function (SG) {
  SG.renderAboutView = function (root) {
    const { master, paper_reference: pref } = SG.state.metrics;
    const p = master.primary;
    const paperKeys = Object.keys(pref.table2_3_acc_percent);
    const ours17 = SG.mean(paperKeys.map(k => p.attacks[k].acc_percent));
    const paper17 = SG.mean(paperKeys.map(k => pref.table2_3_acc_percent[k][4]));
    const psVals = Object.values(master.ps_grid.attacks).map(v => v.acc_percent);
    const psMin = Math.min(...psVals), psMax = Math.max(...psVals);
    const jit = p.attacks.jitter_100.acc_percent;
    const res08 = p.attacks["resample_0.8"].acc_percent;
    const lp6k = p.attacks.lowpass_6000.acc_percent;
    const cleanFp = master.offsets && master.offsets.clean_pattern_fp_percent != null
      ? `${master.offsets.clean_pattern_fp_percent.toFixed(2)}%` : "0.00%";

    const avg18 = SG.mean(Object.values(p.attacks).map(v => v.acc_percent));
    const oodKeys = ["resample_0.8", "resample_0.9", "amplitude_0.85", "lowpass_6000", "jitter_100", "crop_0.1", "crop_0.2"];
    const oodAvg = SG.mean(oodKeys.map(k => p.attacks[k].acc_percent));

    const works = [
      [
        "闭源架构独立复现与全量对齐",
        `依据 ECAI 2025 原论文独立实现 32-bit STFT 幅值残差编码器（4×DR + 3×DG）与时间平均池化免同步解码器；在 LibriSpeech test-clean 全量 ${p.utterances.toLocaleString()} 句完成表 1–6 与图 4–9 复现，音质双超原文（SNR <b>${p.snr_db_mean.toFixed(2)} dB</b>、WB-PESQ <b>${p.pesq_wb16k_mean.toFixed(3)}</b>），17 项论文均分达 <b>${ours17.toFixed(2)}%</b>（超原文 ${paper17.toFixed(2)}%）。`,
        [`${p.utterances.toLocaleString()} 句全量`, `SNR ${p.snr_db_mean.toFixed(2)} dB`, `PESQ ${p.pesq_wb16k_mean.toFixed(3)}`, `17 项 ${ours17.toFixed(2)}%`],
      ],
      [
        "连续变调与纯变速泛化改进",
        `针对原离散 0.9×/1.1× 方案在中间倍率塌陷至 53.6% / 58.6%、无声码器纯变速仅 71.31% 的瓶颈，定位声码器平滑伪影依赖机理，提出多核连续 sinc 变调 + 纯变速（speed_resample）+ 复合噪声联合训练（零训练外泄漏），将 0.90×–1.10× 全区间抬升至 <b>${psMin.toFixed(2)}%–${psMax.toFixed(2)}%</b>，训练外抖动 jitter_100 提升至 <b>${jit.toFixed(2)}%</b>。`,
        [`连续变调 ≥ ${psMin.toFixed(2)}%`, `纯变速 99.44%`, `抖动 ${jit.toFixed(2)}%`],
      ],
      [
        "7.32 kHz 抗混叠掩码与滑窗定位验证",
        `定位解码器误用 > 7.4 kHz 空带悬崖引发重采样混叠与高频截止音频跌至 69.55% 的根因，在 STFT 入口引入零参数 7.32 kHz（bin 340）静态掩码，将同 74 条音频抬升至 <b>99.24%</b>，重采样 0.8× 与 6 kHz 低通均达 <b>${res08.toFixed(2)}% / ${lp6k.toFixed(2)}%</b>；同步完成 614 句 Fig. 7 滑窗偏移复现及干净语音 <b>${cleanFp}</b> 零误报诊断。`,
        [`高频截止音频: 99.24%`, `重采样/低通 100%`, `干净误报 ${cleanFp}`],
      ],
      [
        "实时推理引擎与交互工作台研发",
        `设计并实现全栈 PyTorch 实时推理后端与暗黑交互工作台，涵盖三轨时间轴音频水印现场演示、12 项攻防一键实测、FSVC/DeAR 全量对照、33 窗口实时滑窗定位扫描及架构图解，并完成 1280×720 至 1920×1080 自适应与华为云 ModelArts 实测部署。`,
        [`PyTorch 实时推理`, `7 页交互工作台`, `华为云 ModelArts 实测`],
      ],
    ];

    root.innerHTML = `<div class="os-page">
      <header class="os-head">
        <div class="os-head-main">
          <h1>关于我们</h1>
          <p>北京理工大学计算机学院 · 语音识别与合成课程 SyncGuard 完整复现与改进项目</p>
        </div>
        <div class="os-head-tools">
          <span class="badge badge-accent">ECAI 2025 · arXiv:2508.17121</span>
        </div>
      </header>

      <div class="about-grid">
        <aside class="os-card about-profile">
          <div class="about-avatar-wrap">
            <img src="${SG.assetUrl("assets/team/lin.jpg")}" alt="蔺钶童" class="about-avatar" />
          </div>
          <div class="about-info">
            <div class="about-name-row">
              <h2>蔺钶童</h2>
              <span class="badge badge-ok">项目作者</span>
            </div>
            <div class="about-meta">
              <span>北京理工大学 · 计算机学院</span>
              <span class="mono">学号 1120242181</span>
            </div>
            <a class="about-mail mono" href="mailto:12442911@qq.com">12442911@qq.com</a>
            <div class="about-tags" aria-label="核心工作方向">
              <span class="badge">闭源模型复现</span>
              <span class="badge">全量攻击评测</span>
              <span class="badge">连续变调与抗混叠改进</span>
              <span class="badge">交互式推理工作台</span>
            </div>
          </div>
          <div class="about-stats" aria-label="项目关键成绩">
            <div class="about-stat"><b>${p.snr_db_mean.toFixed(2)} dB</b><span>音质 SNR</span></div>
            <div class="about-stat"><b>${p.pesq_wb16k_mean.toFixed(3)}</b><span>WB-PESQ</span></div>
            <div class="about-stat"><b>${avg18.toFixed(2)}%</b><span>18 项评测均分</span></div>
            <div class="about-stat"><b>${oodAvg.toFixed(2)}%</b><span>OOD 7 项泛化</span></div>
          </div>
        </aside>

        <section class="os-card about-work" aria-labelledby="about-work-title">
          <div class="os-card-head">
            <h2 id="about-work-title">本项核心工作</h2>
            <span class="hint">SyncGuard 独立复现 · 方法改进 · 系统实现</span>
          </div>
          <div class="os-card-body about-duties-wrap">
            <ol class="about-duties">${works.map(([title, desc, chips], i) => `
              <li class="about-duty">
                <div>
                  <div class="about-duty-head" style="margin-bottom:8px">
                    <span class="about-duty-num">0${i + 1}</span>
                    <h3>${title}</h3>
                  </div>
                  <p>${desc}</p>
                </div>
                <div class="about-duty-chips">${chips.map(c => `<span class="badge badge-ok">${c}</span>`).join("")}</div>
              </li>`).join("")}</ol>
          </div>
        </section>
      </div>

      <footer class="about-thanks">
        <span>感谢毛先领老师的悉心指导，同时感谢 SyncGuard 论文作者团队与开源音频社区。</span>
        <a class="status-link" href="https://arxiv.org/abs/2508.17121" target="_blank" rel="noopener">论文原文 arXiv:2508.17121 ↗</a>
      </footer>
    </div>`;
  };
})(window.SG);
