/* Custom WebAudio Multi-Bus Transport Engine (Zero Native <audio> Elements) */
window.SG = window.SG || {};

(function (SG) {
  let ctx = null;
  let analyser = null;
  let timeDomain = null;
  let sourceNode = null;
  let buffers = { orig: null, wm: null, res: null, fx: null, preview: null };
  let stemVer = { orig: 0, wm: 0, res: 0, fx: 0, preview: 0 };
  let activeBus = "wm";
  let isPlaying = false;
  let loop = true;
  let startCtxTime = 0;
  let offsetSec = 0;
  let rafId = null;
  let smoothDb = -60;
  const listeners = new Set();

  function ensureCtx() {
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      ctx = new AC();
      analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      analyser.connect(ctx.destination);
      timeDomain = new Float32Array(analyser.fftSize);
    }
    if (ctx.state === "suspended") ctx.resume().catch(() => {});
  }

  async function decodeDataUrl(dataUrl) {
    if (!dataUrl) return null;
    ensureCtx();
    const b64 = dataUrl.split(",", 2)[1];
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return ctx.decodeAudioData(bytes.buffer.slice(0));
  }

  function currentBuffer() {
    return buffers[activeBus] || buffers.wm || buffers.orig || null;
  }

  function stopSource() {
    if (sourceNode) {
      try { sourceNode.onended = null; sourceNode.stop(); sourceNode.disconnect(); } catch (_) {}
      sourceNode = null;
    }
  }

  function getPos() {
    const buf = currentBuffer();
    const dur = buf ? buf.duration : 0;
    if (!isPlaying || !ctx) return { pos: Math.min(offsetSec, dur), dur };
    let elapsed = offsetSec + (ctx.currentTime - startCtxTime);
    if (dur > 0 && loop) elapsed = elapsed % dur;
    else if (dur > 0 && elapsed >= dur) elapsed = dur;
    return { pos: elapsed, dur };
  }

  function measureDbfs() {
    if (!isPlaying || !analyser || !timeDomain) {
      smoothDb = Math.max(-60, smoothDb - 3.5);
      return smoothDb;
    }
    analyser.getFloatTimeDomainData(timeDomain);
    let sum = 0;
    for (let i = 0; i < timeDomain.length; i++) sum += timeDomain[i] * timeDomain[i];
    const rms = Math.sqrt(sum / timeDomain.length);
    const db = rms > 1e-5 ? Math.max(-60, 20 * Math.log10(rms)) : -60;
    smoothDb = db > smoothDb ? db : smoothDb * 0.78 + db * 0.22;
    return smoothDb;
  }

  function emit() {
    const { pos, dur } = getPos();
    const db = measureDbfs();
    const snap = { pos, dur, db, playing: isPlaying, bus: activeBus, loop };
    listeners.forEach(fn => fn(snap));
  }

  function tick() {
    emit();
    if (isPlaying || smoothDb > -59.5) rafId = requestAnimationFrame(tick);
    else rafId = null;
  }

  function startPlaybackAt(sec) {
    const buf = currentBuffer();
    if (!buf) return;
    ensureCtx();
    stopSource();
    offsetSec = Math.max(0, Math.min(sec, Math.max(0, buf.duration - 0.01)));
    sourceNode = ctx.createBufferSource();
    sourceNode.buffer = buf;
    sourceNode.loop = loop;
    sourceNode.connect(analyser);
    sourceNode.onended = () => {
      if (!loop && isPlaying) {
        isPlaying = false;
        offsetSec = 0;
        emit();
      }
    };
    startCtxTime = ctx.currentTime;
    sourceNode.start(0, offsetSec);
    isPlaying = true;
    if (!rafId) rafId = requestAnimationFrame(tick);
  }

  SG.audio = {
    async loadStem(bus, dataUrl) {
      if (!(bus in buffers)) return;
      const ver = ++stemVer[bus];
      try {
        const decoded = await decodeDataUrl(dataUrl);
        if (ver !== stemVer[bus]) return;
        buffers[bus] = decoded;
        if (bus === activeBus && isPlaying) startPlaybackAt(getPos().pos);
        emit();
      } catch (_) {}
    },
    async loadEmbedStems(data) {
      this.pause();
      offsetSec = 0;
      ++stemVer.fx;
      buffers.fx = null;
      if (activeBus === "preview" || activeBus === "fx") activeBus = "wm";
      await Promise.all([
        this.loadStem("orig", data.orig_wav),
        this.loadStem("wm", data.marked_wav),
        this.loadStem("res", data.residual10x_wav),
      ]);
      emit();
    },
    async playPreview(dataUrl) {
      const ver = ++stemVer.preview;
      try {
        const decoded = await decodeDataUrl(dataUrl);
        if (ver !== stemVer.preview) return;
        buffers.preview = decoded;
        activeBus = "preview";
        offsetSec = 0;
        startPlaybackAt(0);
      } catch (_) {}
    },
    ensureEditorBus() {
      if (activeBus === "preview") {
        this.pause();
        activeBus = "wm";
        offsetSec = 0;
        emit();
      }
    },
    play() { startPlaybackAt(offsetSec); },
    pause() {
      if (isPlaying) offsetSec = getPos().pos;
      isPlaying = false;
      stopSource();
      emit();
    },
    toggle() { if (isPlaying) this.pause(); else this.play(); },
    rewind() {
      offsetSec = 0;
      if (isPlaying) startPlaybackAt(0);
      else emit();
    },
    seek(sec) {
      const buf = currentBuffer();
      const dur = buf ? buf.duration : 0;
      offsetSec = Math.max(0, Math.min(sec, dur));
      if (isPlaying) startPlaybackAt(offsetSec);
      else emit();
    },
    setBus(bus) {
      if (!buffers[bus]) return;
      const cur = getPos().pos;
      activeBus = bus;
      const dur = buffers[bus].duration;
      offsetSec = Math.min(cur, Math.max(0, dur - 0.01));
      if (isPlaying) startPlaybackAt(offsetSec);
      else emit();
    },
    setLoop(v) {
      const next = !!v;
      if (isPlaying && ctx) {
        offsetSec = getPos().pos;
        startCtxTime = ctx.currentTime;
      }
      loop = next;
      if (sourceNode) sourceNode.loop = loop;
      emit();
    },
    getState() { return { ...getPos(), db: smoothDb, playing: isPlaying, bus: activeBus, loop }; },
    subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
  };
})(window.SG);
