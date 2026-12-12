/* Mode 06 · 原理解析 — 1-screen high-res architecture showcase + 4 plain-Chinese step cards + metadata bar */
window.SG = window.SG || {};

(function (SG) {
  SG.renderArchView = function (root) {
    const { master } = SG.state.metrics;
    const h = SG.state.health || {};
    const p = master.primary, eff = master.efficiency;
    const encP = eff.parameters.encoder, decP = eff.parameters.decoder;
    const stepK = h.training_step ? `${Math.round(h.training_step / 1000)}k` : "196k";
    const sha = h.checkpoint_sha256 || (master.primary_protocol && master.primary_protocol.checkpoint_sha256) || "";
    const avg18 = SG.mean(Object.values(p.attacks).map(v => v.acc_percent));

    root.innerHTML = `<div class="os-page">
      <header class="os-head">
        <div class="os-head-main">
          <h1>原理解析</h1>
          <p>STFT 幅值残差嵌入 + 时间平均池化免同步解码</p>
        </div>
        <div class="os-head-tools">
          <span class="badge badge-accent">Encoder ${(encP / 1e6).toFixed(2)}M · ${eff.encoder.cuda_ms_mean.toFixed(2)} ms</span>
          <span class="badge badge-ok">Decoder ${(decP / 1e6).toFixed(2)}M · ${eff.decoder.cuda_ms_mean.toFixed(2)} ms</span>
        </div>
      </header>

      <div class="os-arch-hero" id="arch-hero" role="button" tabindex="0" aria-label="点击全屏放大 SyncGuard 架构图">
        <img src="${SG.assetUrl("assets/arch_diagram.jpg")}" alt="SyncGuard 音频水印系统架构图" />
        <span class="badge" style="position:absolute;right:14px;bottom:12px;background:rgba(13,16,22,.88);color:var(--text)">全屏放大 ↗</span>
      </div>

      <section class="os-arch-steps" aria-label="四步核心流程">
        <article class="os-arch-step">
          <h3><span class="badge badge-accent">01</span> 频谱变换与 32-bit 广播</h3>
          <p>提取 22.05 kHz 语音 STFT 幅值谱并保留原相位；将 32 位水印广播至每一时间帧，使任意片段都携带完整信息。</p>
        </article>
        <article class="os-arch-step">
          <h3><span class="badge badge-accent">02</span> 编码器隐蔽写入</h3>
          <p>4×DR + 3×DG 残差网络自适应缩放能量（sqrt_relative），写入听感无损残差后经 ISTFT 还原语音。</p>
        </article>
        <article class="os-arch-step">
          <h3><span class="badge badge-warn">03</span> 训练内失真与 OOD 泛化</h3>
          <p>训练内结合连续变调、纯变速与复合噪声建模鲁棒特征；7 项训练外分布（OOD）攻击严格不参与训练。</p>
        </article>
        <article class="os-arch-step">
          <h3><span class="badge badge-ok">04</span> 7.32 kHz 抗混叠免同步解码</h3>
          <p>解码入口零参数屏蔽高频混叠，经 4×DR 与时间全局平均池化，裁剪或变速后无需对齐起点即可解码。</p>
        </article>
      </section>

      <footer class="os-arch-meta">
        <span>主权重 <b>v4 EMA-${stepK}</b>（SHA256 <b>${sha ? sha.slice(0, 12) : "—"}</b>）</span>
        <span>算力 <b>${eff.encoder.conv_linear_macs_g.toFixed(1)}G / ${eff.decoder.conv_linear_macs_g.toFixed(1)}G MACs</b>（${SG.escHtml(eff.hardware)} ${SG.escHtml(String(eff.precision).toUpperCase())}）</span>
        <span>${p.utterances.toLocaleString()} 句均分 <b style="color:var(--ok-hi)">${avg18.toFixed(2)}%</b> · SNR <b>${p.snr_db_mean.toFixed(2)} dB</b> · PESQ <b>${p.pesq_wb16k_mean.toFixed(3)}</b></span>
      </footer>
    </div>`;

    const openZoom = () => SG.openLightbox("assets/arch_diagram.jpg", "SyncGuard v4 系统架构总览", "音频 STFT 幅值嵌入（4×DR + 3×DG）→ 去同步通道 → 7.32 kHz 抗混叠解码与时间平均池化。");
    const heroEl = document.getElementById("arch-hero");
    heroEl.addEventListener("click", openZoom);
    heroEl.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openZoom(); }
    });
  };
})(window.SG);
