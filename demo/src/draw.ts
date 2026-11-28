import { encodeWavBlob } from "./audio";

export interface Segment {
  startFrame: number;
  endFrame: number;
  startTime: number;
  endTime: number;
  unit: number;
  label?: string;
  audio: HTMLAudioElement | null;
  audioUrl: string | null;
}

export interface SignalTrace {
  data: Float32Array;
  color: string;
  lineWidth: number;
  dashed?: boolean;
}

export function buildSegments(
  segmentIndices: Int32Array,
  units: Int32Array,
  wav: Float32Array,
  sampleRate: number,
  hop: number,
  labels?: string[],
): Segment[] {
  const duration = wav.length / sampleRate;
  const spans: Segment[] = [];
  let frame = 0;
  while (frame < segmentIndices.length) {
    const segId = segmentIndices[frame];
    let end = frame + 1;
    while (end < segmentIndices.length && segmentIndices[end] === segId) end += 1;
    const unit = segId >= 0 && segId < units.length ? units[segId] : -1;
    if (segId >= 0 && unit >= 0) {
      const s0 = Math.min(wav.length, frame * hop);
      const s1 = Math.min(wav.length, end * hop);
      let audio: HTMLAudioElement | null = null;
      let audioUrl: string | null = null;
      if (s1 > s0) {
        const blob = encodeWavBlob(wav.subarray(s0, s1), sampleRate);
        audioUrl = URL.createObjectURL(blob);
        audio = new Audio(audioUrl);
        audio.preload = "none";
      }
      spans.push({
        startFrame: frame,
        endFrame: end,
        startTime: Math.min(duration, (frame * hop) / sampleRate),
        endTime: Math.min(duration, (end * hop) / sampleRate),
        unit,
        label: labels?.[segId],
        audio,
        audioUrl,
      });
    }
    frame = end;
  }
  return spans;
}

/** Build clickable standalone-audio segments from boundaries only (no quantizer). */
export function buildBoundarySegments(
  segmentIndices: Int32Array,
  wav: Float32Array,
  sampleRate: number,
  hop: number,
  prefix = "W",
): Segment[] {
  const duration = wav.length / sampleRate;
  const spans: Segment[] = [];
  let frame = 0;
  let count = 0;
  while (frame < segmentIndices.length) {
    const segId = segmentIndices[frame];
    let end = frame + 1;
    while (end < segmentIndices.length && segmentIndices[end] === segId) end += 1;
    if (segId >= 0) {
      count += 1;
      const s0 = Math.min(wav.length, frame * hop);
      const s1 = Math.min(wav.length, end * hop);
      let audio: HTMLAudioElement | null = null;
      let audioUrl: string | null = null;
      if (s1 > s0) {
        const blob = encodeWavBlob(wav.subarray(s0, s1), sampleRate);
        audioUrl = URL.createObjectURL(blob);
        audio = new Audio(audioUrl);
        audio.preload = "none";
      }
      spans.push({
        startFrame: frame,
        endFrame: end,
        startTime: Math.min(duration, (frame * hop) / sampleRate),
        endTime: Math.min(duration, (end * hop) / sampleRate),
        unit: -1,
        label: `${prefix}${count}`,
        audio,
        audioUrl,
      });
    }
    frame = end;
  }
  return spans;
}

export function revokeSegmentAudio(segments: Segment[]): void {
  for (const seg of segments) {
    if (seg.audio) {
      seg.audio.pause();
      seg.audio.src = "";
    }
    if (seg.audioUrl) {
      URL.revokeObjectURL(seg.audioUrl);
    }
  }
}

export function segmentAtTime(segments: Segment[], time: number): number {
  return segments.findIndex((s) => time >= s.startTime && time < s.endTime);
}

/** Efficient WaveSurfer-style min/max bar waveform renderer (no external lib). */
export function drawWaveform(
  canvas: HTMLCanvasElement,
  samples: Float32Array,
  duration: number,
  playhead: number | null,
): void {
  const ctx = prepareCanvas(canvas);
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const mid = h / 2;
  ctx.strokeStyle = "rgba(152, 164, 179, 0.25)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();

  if (samples.length === 0) return;

  const ratio = window.devicePixelRatio || 1;
  const barStep = Math.max(1, Math.round(2 * ratio));
  const barWidth = Math.max(1, Math.round(1.5 * ratio));
  const totalBars = Math.max(1, Math.floor(w / barStep));

  let globalPeak = 1e-4;
  for (let i = 0; i < samples.length; i += 1) {
    const a = Math.abs(samples[i]);
    if (a > globalPeak) globalPeak = a;
  }

  const playX =
    playhead !== null && duration > 0 ? (playhead / duration) * w : -1;

  for (let b = 0; b < totalBars; b += 1) {
    const i0 = Math.floor((b / totalBars) * samples.length);
    const i1 = Math.max(i0 + 1, Math.floor(((b + 1) / totalBars) * samples.length));
    let min = 0;
    let max = 0;
    for (let i = i0; i < i1; i += 1) {
      const v = samples[i];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const x = b * barStep;
    const yTop = mid - (max / globalPeak) * (mid - 4 * ratio);
    const yBot = mid - (min / globalPeak) * (mid - 4 * ratio);
    ctx.fillStyle = x <= playX ? "#e09f5a" : "#6b8aad";
    ctx.fillRect(x, yTop, barWidth, Math.max(1, yBot - yTop));
  }

  drawPlayhead(ctx, w, h, playhead, duration);
}

export function spectrogramImage(spec: number[][]): HTMLCanvasElement {
  const frames = spec.length;
  const bins = spec[0]?.length ?? 0;
  const bitmap = document.createElement("canvas");
  bitmap.width = Math.max(1, frames);
  bitmap.height = Math.max(1, bins);
  const ctx = bitmap.getContext("2d");
  if (!ctx || frames === 0 || bins === 0) return bitmap;

  const img = ctx.createImageData(frames, bins);
  let min = Infinity;
  let max = -Infinity;
  for (const row of spec) {
    for (const v of row) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  const span = max - min || 1;
  for (let t = 0; t < frames; t += 1) {
    for (let b = 0; b < bins; b += 1) {
      const y = bins - 1 - b;
      const [r, g, bl] = magmaInk((spec[t][b] - min) / span);
      const off = (y * frames + t) * 4;
      img.data[off] = r;
      img.data[off + 1] = g;
      img.data[off + 2] = bl;
      img.data[off + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return bitmap;
}

export function drawSpectrogram(
  canvas: HTMLCanvasElement,
  bitmap: HTMLCanvasElement,
  duration: number,
  playhead: number | null,
): void {
  const ctx = prepareCanvas(canvas);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  drawPlayhead(ctx, canvas.width, canvas.height, playhead, duration);
}

export function drawSignalTrack(
  canvas: HTMLCanvasElement,
  traces: SignalTrace[],
  smoothForPeaks: Float32Array,
  peaks: Int32Array,
  segments: Segment[],
  silenceId: number,
  hoverIdx: number | null,
  activeIdx: number | null,
  accentColor: string,
  hop: number,
  sampleRate: number,
  duration: number,
  playhead: number | null,
  fixedRange?: [number, number],
): void {
  const ctx = prepareCanvas(canvas);
  const w = canvas.width;
  const h = canvas.height;
  const ratio = window.devicePixelRatio || 1;
  ctx.clearRect(0, 0, w, h);

  // Highlight hovered/active segment background across the signal track
  segments.forEach((seg, idx) => {
    const isHover = idx === hoverIdx;
    const isActive = idx === activeIdx;
    if (!isHover && !isActive) return;
    const x0 = timeToX(seg.startTime, duration, w);
    const x1 = timeToX(seg.endTime, duration, w);
    const isSil = seg.unit === silenceId;
    if (isSil) {
      ctx.fillStyle = isActive
        ? "rgba(170, 182, 196, 0.25)"
        : "rgba(150, 162, 176, 0.16)";
    } else {
      ctx.fillStyle = isActive
        ? hexWithAlpha(accentColor, 0.26)
        : hexWithAlpha(accentColor, 0.14);
    }
    ctx.fillRect(x0, 0, Math.max(1, x1 - x0), h);
  });

  let min = fixedRange ? fixedRange[0] : Infinity;
  let max = fixedRange ? fixedRange[1] : -Infinity;
  if (!fixedRange) {
    for (const t of traces) {
      for (const v of t.data) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    if (!Number.isFinite(min) || !Number.isFinite(max)) {
      min = -1;
      max = 1;
    }
  }
  const span = max - min || 1;
  const padY = 6 * ratio;
  const yOf = (val: number) =>
    h - padY - ((val - min) / span) * (h - 2 * padY);

  // Zero reference line
  if (min < 0 && max > 0) {
    const zy = yOf(0);
    ctx.strokeStyle = "rgba(152, 164, 179, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, zy);
    ctx.lineTo(w, zy);
    ctx.stroke();
  }

  // Vertical boundary bars at detected peaks
  ctx.fillStyle = "rgba(255, 95, 86, 0.35)";
  for (let f = 0; f < peaks.length; f += 1) {
    if (peaks[f] === 1) {
      const x = timeToX((f * hop) / sampleRate, duration, w);
      ctx.fillRect(Math.round(x), 0, Math.max(1, Math.round(1.5 * ratio)), h);
    }
  }

  // Signal traces
  for (const trace of traces) {
    if (trace.data.length === 0) continue;
    ctx.save();
    ctx.strokeStyle = trace.color;
    ctx.lineWidth = trace.lineWidth * ratio;
    if (trace.dashed) ctx.setLineDash([4 * ratio, 3 * ratio]);
    ctx.beginPath();
    for (let f = 0; f < trace.data.length; f += 1) {
      const x = timeToX(((f + 0.5) * hop) / sampleRate, duration, w);
      const y = yOf(trace.data[f]);
      if (f === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Peak dots on the smoothed curve
  ctx.fillStyle = "#ff5f56";
  for (let f = 0; f < peaks.length && f < smoothForPeaks.length; f += 1) {
    if (peaks[f] === 1) {
      const x = timeToX(((f + 0.5) * hop) / sampleRate, duration, w);
      const y = yOf(smoothForPeaks[f]);
      ctx.beginPath();
      ctx.arc(x, y, 3.2 * ratio, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  drawPlayhead(ctx, w, h, playhead, duration);
}

export function drawSegmentBars(
  canvas: HTMLCanvasElement,
  segments: Segment[],
  silenceId: number,
  duration: number,
  hoverIdx: number | null,
  activeIdx: number | null,
  playhead: number | null,
  accentColor = "#e09f5a",
): void {
  const ctx = prepareCanvas(canvas);
  const w = canvas.width;
  const h = canvas.height;
  const ratio = window.devicePixelRatio || 1;
  ctx.clearRect(0, 0, w, h);

  const hasTextLabel = segments.some((s) => Boolean(s.label));
  const barTop = hasTextLabel ? Math.round(18 * ratio) : Math.round(3 * ratio);
  const barHeight = Math.max(8, h - barTop - Math.round(3 * ratio));

  ctx.font = `${Math.round(11 * ratio)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  segments.forEach((seg, idx) => {
    const x0 = timeToX(seg.startTime, duration, w);
    const x1 = timeToX(seg.endTime, duration, w);
    const bw = Math.max(1, x1 - x0);
    const isSil = seg.unit === silenceId;
    const isHover = idx === hoverIdx;
    const isActive = idx === activeIdx;

    if (isSil) {
      ctx.fillStyle = isActive
        ? "rgba(170, 182, 196, 0.55)"
        : isHover
          ? "rgba(150, 162, 176, 0.42)"
          : "rgba(110, 120, 134, 0.25)";
    } else {
      ctx.fillStyle = isActive
        ? accentColor
        : isHover
          ? hexWithAlpha(accentColor, 0.72)
          : hexWithAlpha(accentColor, 0.36);
    }

    ctx.fillRect(x0 + 0.5, barTop, Math.max(1, bw - 1), barHeight);

    // Vertical boundary bar at segment start
    ctx.fillStyle = "rgba(238, 242, 246, 0.38)";
    ctx.fillRect(Math.round(x0), 0, Math.max(1, Math.round(ratio)), h);

    const text = isSil ? "SIL" : String(seg.unit);
    if (bw >= 24 * ratio) {
      ctx.fillStyle = isActive && !isSil ? "#0e1116" : "#eef2f6";
      ctx.fillText(text, (x0 + x1) / 2, barTop + barHeight / 2, bw - 4 * ratio);
    }

    if (hasTextLabel && seg.label && bw >= 18 * ratio) {
      ctx.fillStyle = "#b8c4d0";
      ctx.fillText(seg.label, (x0 + x1) / 2, Math.round(9 * ratio), bw - 2 * ratio);
    }
  });

  drawPlayhead(ctx, w, h, playhead, duration);
}

function drawPlayhead(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  playhead: number | null,
  duration: number,
): void {
  if (playhead === null || duration <= 0) return;
  const ratio = window.devicePixelRatio || 1;
  const x = timeToX(playhead, duration, w);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(Math.round(x), 0, Math.max(2, Math.round(1.5 * ratio)), h);
}

function timeToX(time: number, duration: number, width: number): number {
  if (duration <= 0) return 0;
  return (Math.min(Math.max(time, 0), duration) / duration) * width;
}

function prepareCanvas(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ratio = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 800;
  const cssH = canvas.clientHeight || 80;
  const targetW = Math.max(1, Math.floor(cssW * ratio));
  const targetH = Math.max(1, Math.floor(cssH * ratio));
  if (canvas.width !== targetW) canvas.width = targetW;
  if (canvas.height !== targetH) canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas context unavailable");
  return ctx;
}

function hexWithAlpha(hex: string, alpha: number): string {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function magmaInk(unit: number): [number, number, number] {
  const stops: Array<[number, number, number]> = [
    [12, 10, 16],
    [88, 28, 68],
    [196, 72, 42],
    [240, 196, 92],
    [255, 244, 220],
  ];
  const scaled = Math.min(1, Math.max(0, unit)) * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const mix = scaled - idx;
  const l = stops[idx];
  const r = stops[idx + 1];
  return [
    Math.round(l[0] + (r[0] - l[0]) * mix),
    Math.round(l[1] + (r[1] - l[1]) * mix),
    Math.round(l[2] + (r[2] - l[2]) * mix),
  ];
}
