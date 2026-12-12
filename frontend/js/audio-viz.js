/* HiDPI acoustic monitor, scientific spectrogram, clip waveforms & time ruler */
window.SG = window.SG || {};

(function (SG) {
  const LABEL_FONT = "500 12.5px SF Mono, Menlo, monospace";
  const LABEL_UI = "500 12.5px PingFang SC, sans-serif";

  function prepCanvas(canvas, wOverride, hOverride) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(80, Math.floor(wOverride || canvas.clientWidth || 300));
    const h = Math.max(24, Math.floor(hOverride || canvas.clientHeight || 80));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function specColor(norm) {
    const t = Math.max(0, Math.min(1, norm));
    const stops = [
      [9, 13, 20], [24, 46, 82], [58, 122, 206], [134, 188, 250], [238, 245, 255],
    ];
    const sc = t * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(sc));
    const f = sc - i;
    const a = stops[i], b = stops[i + 1];
    return [
      Math.round(a[0] + (b[0] - a[0]) * f),
      Math.round(a[1] + (b[1] - a[1]) * f),
      Math.round(a[2] + (b[2] - a[2]) * f),
    ];
  }

  const specCache = new WeakMap();

  SG.drawSpectrogram = function (canvas, spec, playFrac) {
    if (!canvas || !spec || !spec.data || !spec.rows) return;
    const { ctx, w, h } = prepCanvas(canvas);
    let off = specCache.get(spec);
    if (!off) {
      off = document.createElement("canvas");
      off.width = spec.cols;
      off.height = spec.rows;
      const octx = off.getContext("2d");
      const img = octx.createImageData(spec.cols, spec.rows);
      for (let r = 0; r < spec.rows; r++) {
        const row = spec.data[spec.rows - 1 - r];
        for (let c = 0; c < spec.cols; c++) {
          const [R, G, B] = specColor((row[c] + 80) / 80);
          const idx = (r * spec.cols + c) * 4;
          img.data[idx] = R; img.data[idx + 1] = G; img.data[idx + 2] = B; img.data[idx + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      specCache.set(spec, off);
    }
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 0, 0, w, h);

    // Exact log-frequency mapping matching engine.py: geomspace(60, 11025)
    const fMin = 60.0, fMax = 11025.0, logSpan = Math.log(fMax / fMin);
    const yForHz = hz => h * (1.0 - Math.log(hz / fMin) / logSpan);
    ctx.lineWidth = 1;
    ctx.fillStyle = "rgba(233, 238, 248, 0.74)";
    ctx.font = LABEL_FONT;
    [[8000, "8.0 kHz"], [4000, "4.0 kHz"], [2000, "2.0 kHz"], [500, "500 Hz"], [120, "120 Hz"]].forEach(([hz, lbl]) => {
      const y = Math.round(yForHz(hz)) + 0.5;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.09)";
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      ctx.fillText(lbl, 10, Math.max(15, Math.min(h - 5, y - 4)));
    });

    if (playFrac != null && playFrac >= 0 && playFrac <= 1) {
      const px = Math.round(playFrac * w) + 0.5;
      ctx.strokeStyle = "rgba(242, 244, 247, 0.92)";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
    }
  };

  SG.drawMonitorWaveforms = function (canvas, mainBins, subBins, mainColor, subColor, playFrac) {
    if (!canvas || !mainBins || !mainBins.length) return;
    const { ctx, w, h } = prepCanvas(canvas);
    ctx.fillStyle = "#090d14";
    ctx.fillRect(0, 0, w, h);

    const drawBand = (bins, top, bandH, color, label) => {
      const mid = top + bandH / 2;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
      ctx.beginPath(); ctx.moveTo(0, Math.round(mid) + 0.5); ctx.lineTo(w, Math.round(mid) + 0.5); ctx.stroke();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.15;
      const step = w / bins.length;
      const amp = bandH * 0.42;
      ctx.beginPath();
      for (let i = 0; i < bins.length; i++) {
        const pt = bins[i];
        const lo = Array.isArray(pt) ? pt[0] : Math.min(0, pt);
        const hi = Array.isArray(pt) ? pt[1] : Math.max(0, pt);
        const x = i * step + 0.5;
        ctx.moveTo(x, mid - Math.max(-1, Math.min(1, hi)) * amp);
        ctx.lineTo(x, mid - Math.max(-1, Math.min(1, lo)) * amp);
      }
      ctx.stroke();
      ctx.fillStyle = "rgba(218, 228, 244, 0.92)";
      ctx.font = LABEL_UI;
      ctx.fillText(label, 10, top + 18);
    };

    if (subBins && subBins.length) {
      const split = Math.round(h * 0.58);
      drawBand(mainBins, 0, split, mainColor || "#9FD0EC", "当前监听音轨");
      ctx.strokeStyle = "#2a374f";
      ctx.beginPath(); ctx.moveTo(0, split + 0.5); ctx.lineTo(w, split + 0.5); ctx.stroke();
      drawBand(subBins, split, h - split, subColor || "#6EE7C8", "隐形水印残差（10× 放大）");
    } else {
      drawBand(mainBins, 0, h, mainColor || "#9FD0EC", "语音波形");
    }
    if (playFrac != null && playFrac >= 0 && playFrac <= 1) {
      const px = Math.round(playFrac * w) + 0.5;
      ctx.strokeStyle = "rgba(242, 244, 247, 0.92)";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
    }
  };

  SG.drawClipWave = function (canvas, bins, color, highlightRange) {
    if (!canvas || !bins || !bins.length) return;
    const { ctx, w, h } = prepCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    if (highlightRange) {
      const [a, b] = highlightRange;
      ctx.fillStyle = "rgba(52, 211, 153, 0.16)";
      ctx.fillRect(a * w, 0, (b - a) * w, h);
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 1;
      ctx.strokeRect(a * w + 0.5, 0.5, (b - a) * w - 1, h - 1);
    }
    const mid = h / 2;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    ctx.beginPath(); ctx.moveTo(0, Math.round(mid) + 0.5); ctx.lineTo(w, Math.round(mid) + 0.5); ctx.stroke();
    ctx.strokeStyle = color || "#9FD0EC";
    ctx.lineWidth = 1.1;
    const step = w / bins.length;
    const amp = h * 0.44;
    ctx.beginPath();
    for (let i = 0; i < bins.length; i++) {
      const pt = bins[i];
      const lo = Array.isArray(pt) ? pt[0] : Math.min(0, pt);
      const hi = Array.isArray(pt) ? pt[1] : Math.max(0, pt);
      const x = i * step + 0.5;
      ctx.moveTo(x, mid - Math.max(-1, Math.min(1, hi)) * amp);
      ctx.lineTo(x, mid - Math.max(-1, Math.min(1, lo)) * amp);
    }
    ctx.stroke();
  };

  SG.drawTimeRuler = function (canvas, totalSec, leftPad) {
    if (!canvas) return;
    const { ctx, w, h } = prepCanvas(canvas);
    ctx.fillStyle = "#0d1016";
    ctx.fillRect(0, 0, w, h);
    const pad = leftPad || 12;
    const span = Math.max(10, w - pad * 2);
    const dur = Math.max(0.5, totalSec || 2.0);
    const majorStep = dur <= 2.5 ? 0.5 : dur <= 6 ? 1.0 : 2.0;
    const minorStep = majorStep / 5;
    ctx.font = LABEL_FONT;
    ctx.fillStyle = "#9fb0ca";
    ctx.strokeStyle = "#2a374f";
    ctx.lineWidth = 1;
    for (let t = 0; t <= dur + 1e-6; t += minorStep) {
      const x = Math.round(pad + (t / dur) * span) + 0.5;
      const isMajor = Math.abs(t / majorStep - Math.round(t / majorStep)) < 0.01;
      ctx.beginPath();
      ctx.moveTo(x, isMajor ? 6 : 13);
      ctx.lineTo(x, h);
      ctx.stroke();
      if (isMajor) {
        const lbl = `${t.toFixed(1)}s`;
        const tw = ctx.measureText(lbl).width;
        const tx = Math.max(4, Math.min(w - tw - 4, x + (t < 0.01 ? 9 : 4)));
        ctx.fillText(lbl, tx, 13);
      }
    }
  };
})(window.SG);
