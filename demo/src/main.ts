import "./style.css";
import initWasm, { mel_spectrogram_db } from "./vendor/rust-melspec-wasm/rust_melspec_wasm.js";
import wasmUrl from "./vendor/rust-melspec-wasm/rust_melspec_wasm_bg.wasm?url";

import { decodeAudioBlob, encodeWavBlob, Recorder } from "./audio";
import {
  buildBoundarySegments,
  buildSegments,
  drawSegmentBars,
  drawSignalTrack,
  drawSpectrogram,
  drawWaveform,
  revokeSegmentAudio,
  segmentAtTime,
  spectrogramImage,
  type Segment,
} from "./draw";
import {
  detectMemoryProfile,
  encodeClip,
  type EncodeResult,
  type MfaSyllable,
} from "./infer";
import { formatBytes, type BundleId, type Manifest, type WeightStore } from "./manifest";
import { segmentColorHex, Spool3DView } from "./spool3d";
import {
  cachedBundles,
  canPickFolder,
  clearBundleCache,
  downloadBundles,
  fetchManifest,
  opfsWeightStore,
  pickLocalFolder,
} from "./weights";

interface SampleEntry {
  id: string;
  label: string;
  file: string;
  duration: number;
  transcript: string;
  mfaSyllables: MfaSyllable[];
}

interface SystemTrackState {
  segments: Segment[];
  hoverIdx: number | null;
  activeIdx: number | null;
}

interface PrecomputedSampleJson {
  id: string;
  sampleRate?: number;
  hop?: number;
  silenceIds?: Manifest["silence_ids"];
  zerosyl?: {
    normsRaw: number[];
    normsSmooth: number[];
    peaks: number[];
    segmentIndices: number[];
    units: number[];
  };
  spool?: {
    cosRaw: number[];
    sinRaw: number[];
    cosSmooth: number[];
    peaks: number[];
    segmentIndices: number[];
    units: number[];
  };
  spoolWords?: {
    cosRaw: number[];
    sinRaw: number[];
    cosSmooth: number[];
    peaks: number[];
    segmentIndices: number[];
  };
  fixed5hz?: {
    segmentIndices: number[];
    units: number[];
  };
  fixed10hz?: {
    segmentIndices: number[];
    units: number[];
  };
  mfa?: {
    segmentIndices: number[];
    units: number[];
  };
}

const DEFAULT_SILENCE_IDS: Manifest["silence_ids"] = {
  zerosyl: 9084,
  spool: 8865,
  fixed_5hz: 8887,
  fixed_10hz: 8805,
  mfa: 8959,
};

const navDemo = document.querySelector<HTMLButtonElement>("#nav-demo")!;
const navCheckpoints = document.querySelector<HTMLButtonElement>("#nav-checkpoints")!;
const tabDemo = document.querySelector<HTMLElement>("#tab-demo")!;
const tabCheckpoints = document.querySelector<HTMLElement>("#tab-checkpoints")!;
const ckptBadge = document.querySelector<HTMLElement>("#ckpt-badge")!;
const runtimeNotice = document.querySelector<HTMLElement>("#runtime-notice")!;
const runtimeNoticeTitle = document.querySelector<HTMLElement>("#runtime-notice-title")!;
const runtimeNoticeText = document.querySelector<HTMLElement>("#runtime-notice-text")!;
const needWeightsBanner = document.querySelector<HTMLElement>("#need-weights")!;
const goCheckpointsBtn = document.querySelector<HTMLButtonElement>("#go-checkpoints")!;
const errorEl = document.querySelector<HTMLElement>("#error")!;

const sampleSelect = document.querySelector<HTMLSelectElement>("#sample-select")!;
const loadSampleBtn = document.querySelector<HTMLButtonElement>("#load-sample")!;
const yourAudioLabel = document.querySelector<HTMLElement>("#your-audio-label")!;
const uploadBtn = document.querySelector<HTMLButtonElement>("#upload-btn")!;
const fileInput = document.querySelector<HTMLInputElement>("#file-input")!;
const recordBtn = document.querySelector<HTMLButtonElement>("#record-btn")!;
const clipMeta = document.querySelector<HTMLElement>("#clip-meta")!;
const transcriptEl = document.querySelector<HTMLElement>("#transcript")!;
const playerRow = document.querySelector<HTMLElement>("#player-row")!;
const mainAudio = document.querySelector<HTMLAudioElement>("#main-audio")!;
const playbackRateSelect = document.querySelector<HTMLSelectElement>("#playback-rate")!;
const encodeStatus = document.querySelector<HTMLElement>("#encode-status")!;
const encodeFill = document.querySelector<HTMLElement>("#encode-fill")!;
const encodeLabel = document.querySelector<HTMLElement>("#encode-label")!;
const tracksEl = document.querySelector<HTMLElement>("#tracks")!;

const canvasWave = document.querySelector<HTMLCanvasElement>("#canvas-waveform")!;
const canvasSpec = document.querySelector<HTMLCanvasElement>("#canvas-spec")!;

const trackZerosyl = document.querySelector<HTMLElement>("#track-zerosyl")!;
const statusZerosyl = document.querySelector<HTMLElement>("#status-zerosyl")!;
const canvasZsSig = document.querySelector<HTMLCanvasElement>("#canvas-zerosyl-sig")!;
const canvasZsSeg = document.querySelector<HTMLCanvasElement>("#canvas-zerosyl-seg")!;

const trackSpool = document.querySelector<HTMLElement>("#track-spool")!;
const statusSpool = document.querySelector<HTMLElement>("#status-spool")!;
const canvasSpSig = document.querySelector<HTMLCanvasElement>("#canvas-spool-sig")!;
const canvasSpSeg = document.querySelector<HTMLCanvasElement>("#canvas-spool-seg")!;

const trackFixed5 = document.querySelector<HTMLElement>("#track-fixed5")!;
const statusFixed5 = document.querySelector<HTMLElement>("#status-fixed5")!;
const canvasF5Seg = document.querySelector<HTMLCanvasElement>("#canvas-fixed5-seg")!;

const trackFixed10 = document.querySelector<HTMLElement>("#track-fixed10")!;
const statusFixed10 = document.querySelector<HTMLElement>("#status-fixed10")!;
const canvasF10Seg = document.querySelector<HTMLCanvasElement>("#canvas-fixed10-seg")!;

const trackMfa = document.querySelector<HTMLElement>("#track-mfa")!;
const statusMfa = document.querySelector<HTMLElement>("#status-mfa")!;
const canvasMfaSeg = document.querySelector<HTMLCanvasElement>("#canvas-mfa-seg")!;

const bonus3dEl = document.querySelector<HTMLElement>("#bonus-3d")!;
const bonusAudio = document.querySelector<HTMLAudioElement>("#bonus-audio")!;
const bonusPlaybackRateSelect = document.querySelector<HTMLSelectElement>("#bonus-playback-rate")!;
const spool3dCanvasEl = document.querySelector<HTMLElement>("#spool3d-canvas")!;
const spool3dPillsEl = document.querySelector<HTMLElement>("#spool3d-segments")!;
const statusSpool3d = document.querySelector<HTMLElement>("#status-spool3d")!;
const spool3dFollow = document.querySelector<HTMLInputElement>("#spool3d-follow")!;
const spool3dReset = document.querySelector<HTMLButtonElement>("#spool3d-reset")!;
const spool3dModeSyllablesBtn = document.querySelector<HTMLButtonElement>("#spool3d-mode-syllables")!;
const spool3dModeWordsBtn = document.querySelector<HTMLButtonElement>("#spool3d-mode-words")!;

const downloadAllBtn = document.querySelector<HTMLButtonElement>("#download-all")!;
const pickFolderBtn = document.querySelector<HTMLButtonElement>("#pick-folder")!;
const clearAllBtn = document.querySelector<HTMLButtonElement>("#clear-all")!;
const ckptSourceInfo = document.querySelector<HTMLElement>("#ckpt-source-info")!;
const ckptProgress = document.querySelector<HTMLElement>("#ckpt-progress")!;
const ckptFill = document.querySelector<HTMLElement>("#ckpt-fill")!;
const ckptProgressLabel = document.querySelector<HTMLElement>("#ckpt-progress-label")!;
const bundleList = document.querySelector<HTMLElement>("#bundle-list")!;

let manifest: Manifest | null = null;
let manifestBaseUrl = "/weights";
let store: WeightStore = opfsWeightStore();
let availableBundles = new Set<BundleId>();
let samplesCatalog: SampleEntry[] = [];

let currentWav: Float32Array | null = null;
let currentDuration = 0;
let currentMfa: MfaSyllable[] | null = null;
let mainAudioUrl: string | null = null;
let specBitmap: HTMLCanvasElement | null = null;
let encodeResult: EncodeResult | null = null;

let recorder: Recorder | null = null;
let recordInterval = 0;
let encodingBusy = false;
let ckptBusy = false;
let rafId = 0;

let activeSegAudio: HTMLAudioElement | null = null;
let activeSegStartTime = 0;
let lastFullAudio: HTMLAudioElement = mainAudio;
let spool3d: Spool3DView | null = null;
let spool3dPillEls: HTMLButtonElement[] = [];
let spool3dMode: "syllables" | "words" = "syllables";
const spoolWordsState: SystemTrackState = { segments: [], hoverIdx: null, activeIdx: null };

const states: Record<"zerosyl" | "spool" | "fixed5hz" | "fixed10hz" | "mfa", SystemTrackState> = {
  zerosyl: { segments: [], hoverIdx: null, activeIdx: null },
  spool: { segments: [], hoverIdx: null, activeIdx: null },
  fixed5hz: { segments: [], hoverIdx: null, activeIdx: null },
  fixed10hz: { segments: [], hoverIdx: null, activeIdx: null },
  mfa: { segments: [], hoverIdx: null, activeIdx: null },
};

void boot();

async function boot(): Promise<void> {
  updateRuntimeNotice();
  bindEvents();
  try {
    await initWasm(wasmUrl);
    const resp = await fetch("/samples/samples.json");
    if (resp.ok) {
      samplesCatalog = (await resp.json()) as SampleEntry[];
      for (const s of samplesCatalog) {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = s.label;
        sampleSelect.appendChild(opt);
      }
    }

    const loaded = await fetchManifest();
    manifest = loaded.manifest;
    manifestBaseUrl = loaded.baseUrl;
    yourAudioLabel.textContent = `Your audio (${manifest.max_seconds}s max)`;
    availableBundles = await cachedBundles(manifest);
    refreshCheckpointsUI();

    if (!availableBundles.has("backbone") && manifestBaseUrl === "/weights") {
      // Local dev server has /weights available; still let Checkpoints tab manage OPFS.
      needWeightsBanner.hidden = false;
    }
  } catch (err) {
    showError(err);
  }
}

function updateRuntimeNotice(): void {
  const profile = detectMemoryProfile();
  const lowMem = profile.mode === "low";
  const smallScreen = window.innerWidth <= 768;

  if (lowMem || smallScreen) {
    runtimeNotice.className = "banner warn-large";
    runtimeNoticeTitle.hidden = false;
    runtimeNoticeTitle.textContent = "Desktop Recommended";

    const reasons: string[] = [];
    if (lowMem) {
      reasons.push(
        profile.deviceMemoryGb !== null
          ? `low device memory (~${profile.deviceMemoryGb} GB RAM detected)`
          : "a mobile/low-memory device",
      );
    }
    if (smallScreen) {
      reasons.push("a narrow/mobile-size screen");
    }

    runtimeNoticeText.textContent =
      `Detected ${reasons.join(" and ")}. This demo runs all neural models locally in your ` +
      `browser on your device's CPU (no audio is sent to a server), which requires substantial ` +
      `RAM and wide horizontal space to inspect the tracks. Using a desktop computer is strongly recommended.`;
  } else {
    runtimeNotice.className = "banner info";
    runtimeNoticeTitle.hidden = true;
    runtimeNoticeText.textContent =
      "All models run locally in your browser on the CPU (nothing is uploaded to a server) and require sufficient RAM.";
  }
}

function bindEvents(): void {
  navDemo.addEventListener("click", () => switchTab("demo"));
  navCheckpoints.addEventListener("click", () => switchTab("checkpoints"));
  goCheckpointsBtn.addEventListener("click", () => switchTab("checkpoints"));

  sampleSelect.addEventListener("change", () => void loadSelectedSample());
  loadSampleBtn.addEventListener("click", () => void loadSelectedSample());
  uploadBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) void loadUserBlob(file, file.name, null, null);
  });
  recordBtn.addEventListener("click", () => void toggleRecord());

  playbackRateSelect.addEventListener("change", () => {
    setPlaybackRate(Number(playbackRateSelect.value));
  });
  bonusPlaybackRateSelect.addEventListener("change", () => {
    setPlaybackRate(Number(bonusPlaybackRateSelect.value));
  });

  bindFullAudio(mainAudio, bonusAudio);
  bindFullAudio(bonusAudio, mainAudio);

  bindSeekCanvas(canvasWave);
  bindSeekCanvas(canvasSpec);

  bindSegmentCanvas(canvasZsSig, "zerosyl", statusZerosyl);
  bindSegmentCanvas(canvasZsSeg, "zerosyl", statusZerosyl);
  bindSegmentCanvas(canvasSpSig, "spool", statusSpool);
  bindSegmentCanvas(canvasSpSeg, "spool", statusSpool);
  bindSegmentCanvas(canvasF5Seg, "fixed5hz", statusFixed5);
  bindSegmentCanvas(canvasF10Seg, "fixed10hz", statusFixed10);
  bindSegmentCanvas(canvasMfaSeg, "mfa", statusMfa);

  window.addEventListener("resize", () => {
    updateRuntimeNotice();
    redrawAll();
  });

  downloadAllBtn.addEventListener("click", () => void handleDownloadAll());
  pickFolderBtn.disabled = !canPickFolder();
  pickFolderBtn.addEventListener("click", () => void handlePickFolder());
  clearAllBtn.addEventListener("click", () => void handleClearAll());

  spool3dFollow.addEventListener("change", () => {
    spool3d?.setFollowPlayhead(spool3dFollow.checked);
  });
  spool3dReset.addEventListener("click", () => {
    spool3d?.resetView();
  });
  spool3dModeSyllablesBtn.addEventListener("click", () => {
    setSpool3DMode("syllables");
  });
  spool3dModeWordsBtn.addEventListener("click", () => {
    setSpool3DMode("words");
  });
}

function switchTab(tab: "demo" | "checkpoints"): void {
  const isDemo = tab === "demo";
  navDemo.classList.toggle("active", isDemo);
  navCheckpoints.classList.toggle("active", !isDemo);
  tabDemo.hidden = !isDemo;
  tabCheckpoints.hidden = isDemo;
  if (isDemo) redrawAll();
}

function refreshCheckpointsUI(): void {
  if (!manifest) return;
  const totalBundles = manifest.bundles.length;
  ckptBadge.textContent = `${availableBundles.size}/${totalBundles}`;
  needWeightsBanner.hidden = availableBundles.has("backbone");

  const memProfile = detectMemoryProfile();
  ckptSourceInfo.textContent =
    `Weight source: ${store.label} (remote manifest: ${manifestBaseUrl}) · ` +
    `${memProfile.label}. Backbone + at least one system are required for encoding.`;

  bundleList.innerHTML = "";
  for (const bundle of manifest.bundles) {
    const cached = availableBundles.has(bundle.id);
    const row = document.createElement("div");
    row.className = "bundle-row";
    row.innerHTML = `
      <div class="bundle-info">
        <span class="bundle-title">${bundle.label}</span>
        <span class="meta">${formatBytes(bundle.bytes)}${bundle.required ? " · Required" : ""}</span>
      </div>
      <div class="inline">
        <span class="status-pill ${cached ? "cached" : "missing"}">${cached ? "Cached" : "Not downloaded"}</span>
        <button class="btn ${cached ? "" : "primary"}" data-dl="${bundle.id}" type="button" ${ckptBusy ? "disabled" : ""}>
          ${cached ? "Re-verify" : "Download"}
        </button>
        ${cached ? `<button class="btn danger" data-rm="${bundle.id}" type="button" ${ckptBusy ? "disabled" : ""}>Delete</button>` : ""}
      </div>
    `;
    row.querySelector<HTMLButtonElement>(`[data-dl="${bundle.id}"]`)?.addEventListener(
      "click",
      () => void handleDownloadBundle([bundle.id]),
    );
    row.querySelector<HTMLButtonElement>(`[data-rm="${bundle.id}"]`)?.addEventListener(
      "click",
      () => void handleRemoveBundle(bundle.id),
    );
    bundleList.appendChild(row);
  }
}

async function handleDownloadAll(): Promise<void> {
  if (!manifest) return;
  const missing = manifest.bundles
    .filter((b) => !availableBundles.has(b.id))
    .map((b) => b.id);
  const targets = missing.length > 0 ? missing : manifest.bundles.map((b) => b.id);
  await handleDownloadBundle(targets);
}

async function handleDownloadBundle(ids: BundleId[]): Promise<void> {
  if (!manifest || ckptBusy) return;
  clearError();
  ckptBusy = true;
  downloadAllBtn.disabled = true;
  clearAllBtn.disabled = true;
  pickFolderBtn.disabled = true;
  ckptProgress.hidden = false;
  refreshCheckpointsUI();

  try {
    store = opfsWeightStore();
    await downloadBundles(manifest, manifestBaseUrl, ids, (p) => {
      ckptFill.style.width = `${(100 * p.loaded) / Math.max(1, p.total)}%`;
      ckptProgressLabel.textContent = p.label;
    });
    availableBundles = await cachedBundles(manifest);
    if (currentWav && !encodeResult) void runInference();
  } catch (err) {
    showError(err);
  } finally {
    ckptBusy = false;
    downloadAllBtn.disabled = false;
    clearAllBtn.disabled = false;
    pickFolderBtn.disabled = !canPickFolder();
    refreshCheckpointsUI();
  }
}

async function handleRemoveBundle(id: BundleId): Promise<void> {
  if (!manifest || ckptBusy) return;
  await clearBundleCache(manifest, id);
  availableBundles = await cachedBundles(manifest);
  refreshCheckpointsUI();
}

async function handleClearAll(): Promise<void> {
  if (!manifest || ckptBusy) return;
  await clearBundleCache(manifest);
  availableBundles = await cachedBundles(manifest);
  refreshCheckpointsUI();
}

async function handlePickFolder(): Promise<void> {
  if (!manifest || ckptBusy) return;
  clearError();
  try {
    const picked = await pickLocalFolder(manifest);
    store = picked.store;
    availableBundles = picked.available;
    refreshCheckpointsUI();
    if (currentWav && !encodeResult) void runInference();
  } catch (err) {
    if ((err as DOMException)?.name === "AbortError") return;
    showError(err);
  }
}

function getSampleRate(): number {
  return manifest?.sample_rate ?? 16000;
}

function getHop(): number {
  return manifest?.hop ?? 320;
}

function getSilenceIds(): Manifest["silence_ids"] {
  return manifest?.silence_ids ?? DEFAULT_SILENCE_IDS;
}

function parsePrecomputedResult(data: PrecomputedSampleJson): EncodeResult {
  const numFrames =
    data.zerosyl?.normsRaw.length ??
    data.spool?.cosRaw.length ??
    data.fixed5hz?.segmentIndices.length ??
    0;
  return {
    numFrames,
    zerosyl: data.zerosyl
      ? {
          normsRaw: Float32Array.from(data.zerosyl.normsRaw),
          normsSmooth: Float32Array.from(data.zerosyl.normsSmooth),
          peaks: Int32Array.from(data.zerosyl.peaks),
          segmentIndices: Int32Array.from(data.zerosyl.segmentIndices),
          units: Int32Array.from(data.zerosyl.units),
        }
      : undefined,
    spool: data.spool
      ? {
          cosRaw: Float32Array.from(data.spool.cosRaw),
          sinRaw: Float32Array.from(data.spool.sinRaw),
          cosSmooth: Float32Array.from(data.spool.cosSmooth),
          peaks: Int32Array.from(data.spool.peaks),
          segmentIndices: Int32Array.from(data.spool.segmentIndices),
          units: Int32Array.from(data.spool.units),
        }
      : undefined,
    spoolWords: data.spoolWords
      ? {
          cosRaw: Float32Array.from(data.spoolWords.cosRaw),
          sinRaw: Float32Array.from(data.spoolWords.sinRaw),
          cosSmooth: Float32Array.from(data.spoolWords.cosSmooth),
          peaks: Int32Array.from(data.spoolWords.peaks),
          segmentIndices: Int32Array.from(data.spoolWords.segmentIndices),
        }
      : undefined,
    fixed5hz: data.fixed5hz
      ? {
          segmentIndices: Int32Array.from(data.fixed5hz.segmentIndices),
          units: Int32Array.from(data.fixed5hz.units),
        }
      : undefined,
    fixed10hz: data.fixed10hz
      ? {
          segmentIndices: Int32Array.from(data.fixed10hz.segmentIndices),
          units: Int32Array.from(data.fixed10hz.units),
        }
      : undefined,
    mfa: data.mfa
      ? {
          segmentIndices: Int32Array.from(data.mfa.segmentIndices),
          units: Int32Array.from(data.mfa.units),
        }
      : undefined,
  };
}

async function loadSelectedSample(): Promise<void> {
  const sample = samplesCatalog.find((s) => s.id === sampleSelect.value);
  if (!sample) return;
  clearError();
  const [audioResp, precomputedResp] = await Promise.all([
    fetch(sample.file),
    fetch(`/samples/${sample.id}.json`).catch(() => null),
  ]);
  if (!audioResp.ok) {
    showError(new Error(`Failed to load ${sample.file}`));
    return;
  }
  let precomputed: EncodeResult | null = null;
  if (precomputedResp && precomputedResp.ok) {
    precomputed = parsePrecomputedResult((await precomputedResp.json()) as PrecomputedSampleJson);
  }
  await loadUserBlob(
    await audioResp.blob(),
    sample.id,
    sample.transcript,
    sample.mfaSyllables,
    precomputed,
  );
}

async function toggleRecord(): Promise<void> {
  if (encodingBusy) return;
  if (recorder) {
    window.clearInterval(recordInterval);
    recordBtn.textContent = "Record mic";
    const blob = await recorder.stop();
    recorder = null;
    await loadUserBlob(blob, "Microphone recording", null, null);
    return;
  }
  try {
    recorder = new Recorder();
    await recorder.start();
    const t0 = performance.now();
    const maxSec = manifest?.max_seconds ?? 10;
    recordBtn.textContent = "Stop (0.0s)";
    recordInterval = window.setInterval(() => {
      const sec = (performance.now() - t0) / 1000;
      recordBtn.textContent = `Stop (${sec.toFixed(1)}s)`;
      if (sec >= maxSec) recordBtn.click();
    }, 100);
  } catch (err) {
    recorder = null;
    showError(err);
  }
}

async function loadUserBlob(
  blob: Blob,
  label: string,
  transcript: string | null,
  mfaSyllables: MfaSyllable[] | null,
  precomputed: EncodeResult | null = null,
): Promise<void> {
  if (encodingBusy) return;
  clearError();

  const sampleRate = getSampleRate();
  const maxSec = manifest?.max_seconds ?? 10;
  const samples = await decodeAudioBlob(blob, sampleRate);
  if (samples.length > maxSec * sampleRate) {
    showError(new Error(`Audio exceeds ${maxSec}s browser demo limit.`));
    return;
  }

  stopSegmentAudio();
  pauseFullAudio();
  clearAllSegments();

  currentWav = samples;
  currentDuration = samples.length / sampleRate;
  currentMfa = mfaSyllables;
  encodeResult = null;

  if (mainAudioUrl) URL.revokeObjectURL(mainAudioUrl);
  mainAudioUrl = URL.createObjectURL(encodeWavBlob(samples, sampleRate));
  const rate = Number(playbackRateSelect.value);
  mainAudio.src = mainAudioUrl;
  mainAudio.playbackRate = rate;
  bonusAudio.src = mainAudioUrl;
  bonusAudio.playbackRate = rate;

  clipMeta.textContent = `${label} · ${currentDuration.toFixed(2)}s (${samples.length.toLocaleString()} samples @ 16 kHz)`;
  if (transcript) {
    transcriptEl.hidden = false;
    transcriptEl.textContent = `"${transcript}"`;
  } else {
    transcriptEl.hidden = true;
  }
  playerRow.hidden = false;
  tracksEl.hidden = false;

  const spec = mel_spectrogram_db(sampleRate, samples, 512, 400, 160, 0, 8000, 80, 80) as number[][];
  specBitmap = spectrogramImage(spec);

  trackMfa.hidden = !(mfaSyllables && mfaSyllables.length > 0);
  bonus3dEl.hidden = true;
  spool3d?.clear();
  spool3dPillsEl.innerHTML = "";
  spool3dPillEls = [];
  redrawAll();

  if (precomputed) {
    encodeStatus.hidden = true;
    applyEncodeResult(precomputed);
    return;
  }

  await runInference();
}

function applyEncodeResult(res: EncodeResult): void {
  if (!currentWav) return;
  const sampleRate = getSampleRate();
  const hop = getHop();

  encodeResult = res;
  clearAllSegments();

  if (res.zerosyl) {
    states.zerosyl.segments = buildSegments(
      res.zerosyl.segmentIndices,
      res.zerosyl.units,
      currentWav,
      sampleRate,
      hop,
    );
    statusZerosyl.textContent = `${states.zerosyl.segments.length} segments (click a segment to listen)`;
  } else {
    statusZerosyl.textContent = "ZeroSyl weights not downloaded.";
  }

  if (res.spool) {
    states.spool.segments = buildSegments(
      res.spool.segmentIndices,
      res.spool.units,
      currentWav,
      sampleRate,
      hop,
    );
    statusSpool.textContent = `${states.spool.segments.length} segments (click a segment to listen)`;
  } else {
    statusSpool.textContent = "Spool weights not downloaded.";
  }

  if (res.spoolWords) {
    spoolWordsState.segments = buildBoundarySegments(
      res.spoolWords.segmentIndices,
      currentWav,
      sampleRate,
      hop,
      "W",
    );
  }

  refreshSpool3DView();

  if (res.fixed5hz) {
    states.fixed5hz.segments = buildSegments(
      res.fixed5hz.segmentIndices,
      res.fixed5hz.units,
      currentWav,
      sampleRate,
      hop,
    );
    statusFixed5.textContent = `${states.fixed5hz.segments.length} segments`;
  } else {
    statusFixed5.textContent = "Fixed 5 Hz weights not downloaded.";
  }

  if (res.fixed10hz) {
    states.fixed10hz.segments = buildSegments(
      res.fixed10hz.segmentIndices,
      res.fixed10hz.units,
      currentWav,
      sampleRate,
      hop,
    );
    statusFixed10.textContent = `${states.fixed10hz.segments.length} segments`;
  } else {
    statusFixed10.textContent = "Fixed 10 Hz weights not downloaded.";
  }

  if (res.mfa && currentMfa) {
    const labels = currentMfa.map((s) => s.text || "");
    states.mfa.segments = buildSegments(
      res.mfa.segmentIndices,
      res.mfa.units,
      currentWav,
      sampleRate,
      hop,
      labels,
    );
    statusMfa.textContent = `${states.mfa.segments.length} oracle segments`;
  } else if (!trackMfa.hidden) {
    statusMfa.textContent = "MFA weights not downloaded.";
  }

  trackZerosyl.hidden = false;
  trackSpool.hidden = false;
  trackFixed5.hidden = false;
  trackFixed10.hidden = false;

  redrawAll();
}

async function runInference(): Promise<void> {
  if (!manifest || !currentWav) return;
  if (!availableBundles.has("backbone")) {
    needWeightsBanner.hidden = false;
    statusZerosyl.textContent = "Download backbone + system weights in Checkpoints tab.";
    statusSpool.textContent = "Download backbone + system weights in Checkpoints tab.";
    statusFixed5.textContent = "Download backbone + system weights in Checkpoints tab.";
    statusFixed10.textContent = "Download backbone + system weights in Checkpoints tab.";
    statusMfa.textContent = "Download backbone + system weights in Checkpoints tab.";
    return;
  }

  encodingBusy = true;
  loadSampleBtn.disabled = true;
  uploadBtn.disabled = true;
  recordBtn.disabled = true;
  encodeStatus.hidden = false;
  clearError();

  try {
    const res = await encodeClip(
      store,
      manifest,
      availableBundles,
      currentWav,
      currentMfa,
      (step) => {
        encodeFill.style.width = `${(100 * step.done) / Math.max(1, step.total)}%`;
        encodeLabel.textContent = step.label;
      },
    );
    applyEncodeResult(res);
  } catch (err) {
    showError(err);
  } finally {
    encodingBusy = false;
    loadSampleBtn.disabled = false;
    uploadBtn.disabled = false;
    recordBtn.disabled = false;
  }
}

function clearAllSegments(): void {
  for (const key of Object.keys(states) as Array<keyof typeof states>) {
    revokeSegmentAudio(states[key].segments);
    states[key].segments = [];
    states[key].hoverIdx = null;
    states[key].activeIdx = null;
  }
  revokeSegmentAudio(spoolWordsState.segments);
  spoolWordsState.segments = [];
  spoolWordsState.hoverIdx = null;
  spoolWordsState.activeIdx = null;
}

function bindSeekCanvas(canvas: HTMLCanvasElement): void {
  canvas.addEventListener("click", (event) => {
    if (!currentDuration) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    const frac = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    stopSegmentAudio();
    syncFullAudioTime(frac * currentDuration);
    redrawAll();
  });
}

function bindSegmentCanvas(
  canvas: HTMLCanvasElement,
  key: keyof typeof states,
  statusEl: HTMLElement,
): void {
  canvas.addEventListener("mousemove", (event) => {
    const st = states[key];
    const idx = segmentUnderPointer(event, canvas, st.segments);
    if (idx === st.hoverIdx) return;
    st.hoverIdx = idx;
    updateSegmentStatus(key, statusEl);
    redrawAll();
  });

  canvas.addEventListener("mouseleave", () => {
    const st = states[key];
    if (st.hoverIdx === null) return;
    st.hoverIdx = null;
    updateSegmentStatus(key, statusEl);
    redrawAll();
  });

  canvas.addEventListener("click", (event) => {
    const st = states[key];
    const idx = segmentUnderPointer(event, canvas, st.segments);
    if (idx === null) return;
    const seg = st.segments[idx];
    for (const k of Object.keys(states) as Array<keyof typeof states>) {
      states[k].activeIdx = k === key ? idx : null;
    }
    playStandaloneSegment(seg, key, statusEl);
    redrawAll();
  });
}

function segmentUnderPointer(
  event: MouseEvent,
  canvas: HTMLCanvasElement,
  segments: Segment[],
): number | null {
  if (!currentDuration || segments.length === 0) return null;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0) return null;
  const time = ((event.clientX - rect.left) / rect.width) * currentDuration;
  const idx = segmentAtTime(segments, time);
  return idx < 0 ? null : idx;
}

function setPlaybackRate(rate: number): void {
  const str = String(rate);
  playbackRateSelect.value = str;
  bonusPlaybackRateSelect.value = str;
  mainAudio.playbackRate = rate;
  bonusAudio.playbackRate = rate;
  if (activeSegAudio) activeSegAudio.playbackRate = rate;
}

function pauseFullAudio(exclude?: HTMLAudioElement): void {
  if (exclude !== mainAudio && !mainAudio.paused) mainAudio.pause();
  if (exclude !== bonusAudio && !bonusAudio.paused) bonusAudio.pause();
}

function syncFullAudioTime(time: number, exclude?: HTMLAudioElement): void {
  for (const el of [mainAudio, bonusAudio]) {
    if (el === exclude) continue;
    const clamped = Math.min(el.duration || currentDuration, Math.max(0, time));
    if (Number.isFinite(clamped) && Math.abs(el.currentTime - clamped) > 0.01) {
      el.currentTime = clamped;
    }
  }
}

function bindFullAudio(primary: HTMLAudioElement, mirror: HTMLAudioElement): void {
  primary.addEventListener("play", () => {
    lastFullAudio = primary;
    stopSegmentAudio();
    pauseFullAudio(primary);
    primary.playbackRate = Number(playbackRateSelect.value);
    startPlayheadLoop();
  });
  primary.addEventListener("pause", () => {
    if (lastFullAudio === primary) {
      syncFullAudioTime(primary.currentTime, primary);
    }
    if (!isAnyPlaying()) stopPlayheadLoop();
    redrawAll();
  });
  primary.addEventListener("ended", () => {
    syncFullAudioTime(primary.currentTime, primary);
    if (!isAnyPlaying()) stopPlayheadLoop();
    redrawAll();
  });
  primary.addEventListener("seeked", () => {
    if (mirror.paused) {
      lastFullAudio = primary;
      syncFullAudioTime(primary.currentTime, primary);
    }
    redrawAll();
  });
  primary.addEventListener("timeupdate", () => {
    if (!primary.paused && mirror.paused && Math.abs(mirror.currentTime - primary.currentTime) > 0.15) {
      syncFullAudioTime(primary.currentTime, primary);
    } else if (primary.paused) {
      redrawAll();
    }
  });
}

function isAnyPlaying(): boolean {
  return (
    !mainAudio.paused ||
    !bonusAudio.paused ||
    Boolean(activeSegAudio && !activeSegAudio.paused)
  );
}

function playStandaloneSegment(
  seg: Segment,
  key: keyof typeof states,
  statusEl: HTMLElement,
): void {
  pauseFullAudio();
  stopSegmentAudio();
  syncFullAudioTime(seg.startTime);
  if (!seg.audio) return;

  activeSegAudio = seg.audio;
  activeSegStartTime = seg.startTime;
  seg.audio.currentTime = 0;
  seg.audio.playbackRate = Number(playbackRateSelect.value);
  seg.audio.onended = () => {
    if (activeSegAudio !== seg.audio) return;
    activeSegAudio = null;
    syncFullAudioTime(seg.endTime);
    stopPlayheadLoop();
    redrawAll();
  };
  void seg.audio.play();
  updateSegmentStatus(key, statusEl);
  startPlayheadLoop();
}

function stopSegmentAudio(): void {
  if (!activeSegAudio) return;
  activeSegAudio.pause();
  activeSegAudio.currentTime = 0;
  activeSegAudio.onended = null;
  activeSegAudio = null;
}

function updateSegmentStatus(key: keyof typeof states, statusEl: HTMLElement): void {
  const st = states[key];
  const idx = st.hoverIdx ?? st.activeIdx;
  if (idx === null || !st.segments[idx]) {
    statusEl.textContent = `${st.segments.length} segments (click a segment to listen)`;
    return;
  }
  const seg = st.segments[idx];
  const sysMap: Record<keyof typeof states, keyof Manifest["silence_ids"]> = {
    zerosyl: "zerosyl",
    spool: "spool",
    fixed5hz: "fixed_5hz",
    fixed10hz: "fixed_10hz",
    mfa: "mfa",
  };
  const silId = getSilenceIds()[sysMap[key]];
  const unitLabel = seg.unit === silId ? `SIL (${seg.unit})` : `Unit ${seg.unit}`;
  const textPart = seg.label ? ` · "${seg.label}"` : "";
  statusEl.textContent = `${unitLabel}${textPart} · ${seg.startTime.toFixed(2)}–${seg.endTime.toFixed(2)} s`;
}

function currentPlayhead(): number | null {
  if (activeSegAudio && !activeSegAudio.paused) {
    return activeSegStartTime + activeSegAudio.currentTime;
  }
  const activeFull = !bonusAudio.paused
    ? bonusAudio
    : !mainAudio.paused
      ? mainAudio
      : lastFullAudio;
  if (!activeFull.paused || activeFull.currentTime > 0) {
    return activeFull.currentTime;
  }
  return null;
}

function startPlayheadLoop(): void {
  cancelAnimationFrame(rafId);
  const tick = () => {
    redrawAll();
    if (isAnyPlaying()) {
      rafId = requestAnimationFrame(tick);
    }
  };
  rafId = requestAnimationFrame(tick);
}

function stopPlayheadLoop(): void {
  cancelAnimationFrame(rafId);
  rafId = 0;
}

function redrawAll(): void {
  if (!currentWav || !currentDuration) return;
  const playhead = currentPlayhead();
  const sampleRate = getSampleRate();
  const hop = getHop();
  const silIds = getSilenceIds();

  drawWaveform(canvasWave, currentWav, currentDuration, playhead);
  if (specBitmap) {
    drawSpectrogram(canvasSpec, specBitmap, currentDuration, playhead);
  }

  // ZeroSyl
  if (encodeResult?.zerosyl) {
    drawSignalTrack(
      canvasZsSig,
      [
        { data: encodeResult.zerosyl.normsRaw, color: "#7f8c9b", lineWidth: 1.2, dashed: true },
        { data: encodeResult.zerosyl.normsSmooth, color: "#f3efe6", lineWidth: 2 },
      ],
      encodeResult.zerosyl.normsSmooth,
      encodeResult.zerosyl.peaks,
      states.zerosyl.segments,
      silIds.zerosyl,
      states.zerosyl.hoverIdx,
      states.zerosyl.activeIdx,
      "#e09f5a",
      hop,
      sampleRate,
      currentDuration,
      playhead,
    );
  } else {
    drawSignalTrack(
      canvasZsSig,
      [],
      new Float32Array(),
      new Int32Array(),
      states.zerosyl.segments,
      silIds.zerosyl,
      states.zerosyl.hoverIdx,
      states.zerosyl.activeIdx,
      "#e09f5a",
      hop,
      sampleRate,
      currentDuration,
      playhead,
    );
  }
  drawSegmentBars(
    canvasZsSeg,
    states.zerosyl.segments,
    silIds.zerosyl,
    currentDuration,
    states.zerosyl.hoverIdx,
    states.zerosyl.activeIdx,
    playhead,
    "#e09f5a",
  );

  // Spool
  if (encodeResult?.spool) {
    drawSignalTrack(
      canvasSpSig,
      [
        { data: encodeResult.spool.cosRaw, color: "#64b5f6", lineWidth: 1.1, dashed: true },
        { data: encodeResult.spool.sinRaw, color: "#c586c0", lineWidth: 1.1, dashed: true },
        { data: encodeResult.spool.cosSmooth, color: "#f3efe6", lineWidth: 2 },
      ],
      encodeResult.spool.cosSmooth,
      encodeResult.spool.peaks,
      states.spool.segments,
      silIds.spool,
      states.spool.hoverIdx,
      states.spool.activeIdx,
      "#5aa9c4",
      hop,
      sampleRate,
      currentDuration,
      playhead,
      [-1.08, 1.08],
    );
  } else {
    drawSignalTrack(
      canvasSpSig,
      [],
      new Float32Array(),
      new Int32Array(),
      states.spool.segments,
      silIds.spool,
      states.spool.hoverIdx,
      states.spool.activeIdx,
      "#5aa9c4",
      hop,
      sampleRate,
      currentDuration,
      playhead,
      [-1.08, 1.08],
    );
  }
  drawSegmentBars(
    canvasSpSeg,
    states.spool.segments,
    silIds.spool,
    currentDuration,
    states.spool.hoverIdx,
    states.spool.activeIdx,
    playhead,
    "#5aa9c4",
  );

  drawSegmentBars(
    canvasF5Seg,
    states.fixed5hz.segments,
    silIds.fixed_5hz,
    currentDuration,
    states.fixed5hz.hoverIdx,
    states.fixed5hz.activeIdx,
    playhead,
    "#8fb870",
  );

  drawSegmentBars(
    canvasF10Seg,
    states.fixed10hz.segments,
    silIds.fixed_10hz,
    currentDuration,
    states.fixed10hz.hoverIdx,
    states.fixed10hz.activeIdx,
    playhead,
    "#a89be0",
  );

  if (!trackMfa.hidden) {
    drawSegmentBars(
      canvasMfaSeg,
      states.mfa.segments,
      silIds.mfa,
      currentDuration,
      states.mfa.hoverIdx,
      states.mfa.activeIdx,
      playhead,
      "#e07b9b",
    );
  }

  syncSpool3D(playhead);
}

function setSpool3DMode(mode: "syllables" | "words"): void {
  if (spool3dMode === mode) return;
  spool3dMode = mode;
  refreshSpool3DView();
}

function active3DState(): SystemTrackState {
  return spool3dMode === "words" ? spoolWordsState : states.spool;
}

function refreshSpool3DView(): void {
  if (!encodeResult) return;
  const hasSyl = Boolean(encodeResult.spool);
  const hasWords = Boolean(encodeResult.spoolWords);
  spool3dModeSyllablesBtn.disabled = !hasSyl;
  spool3dModeWordsBtn.disabled = !hasWords;

  if (!hasSyl && !hasWords) {
    bonus3dEl.hidden = true;
    spool3d?.clear();
    return;
  }

  if (spool3dMode === "syllables" && !hasSyl && hasWords) {
    spool3dMode = "words";
  } else if (spool3dMode === "words" && !hasWords && hasSyl) {
    spool3dMode = "syllables";
  }

  spool3dModeSyllablesBtn.classList.toggle("active", spool3dMode === "syllables");
  spool3dModeWordsBtn.classList.toggle("active", spool3dMode === "words");

  if (spool3dMode === "words" && encodeResult.spoolWords) {
    setupSpool3D(encodeResult.spoolWords, spoolWordsState.segments, null);
  } else if (encodeResult.spool) {
    setupSpool3D(encodeResult.spool, states.spool.segments, getSilenceIds().spool);
  }
}

function playBonusSegment(seg: Segment): void {
  pauseFullAudio();
  stopSegmentAudio();
  syncFullAudioTime(seg.startTime);
  if (!seg.audio) return;

  activeSegAudio = seg.audio;
  activeSegStartTime = seg.startTime;
  seg.audio.currentTime = 0;
  seg.audio.playbackRate = Number(playbackRateSelect.value);
  seg.audio.onended = () => {
    if (activeSegAudio !== seg.audio) return;
    activeSegAudio = null;
    syncFullAudioTime(seg.endTime);
    stopPlayheadLoop();
    redrawAll();
  };
  void seg.audio.play();
  startPlayheadLoop();
}

function setupSpool3D(
  spool: NonNullable<EncodeResult["spool"]> | NonNullable<EncodeResult["spoolWords"]>,
  segments: Segment[],
  silenceId: number | null,
): void {
  bonus3dEl.hidden = false;
  if (!spool3d) {
    spool3d = new Spool3DView(spool3dCanvasEl, {
      onHover: (idx) => {
        const st = active3DState();
        st.hoverIdx = idx;
        if (spool3dMode === "syllables") {
          updateSegmentStatus("spool", statusSpool);
        }
        updateSpool3DStatus();
        redrawAll();
      },
      onClick: (idx) => {
        const st = active3DState();
        const seg = st.segments[idx];
        if (!seg) return;
        for (const k of Object.keys(states) as Array<keyof typeof states>) {
          states[k].activeIdx = spool3dMode === "syllables" && k === "spool" ? idx : null;
        }
        spoolWordsState.activeIdx = spool3dMode === "words" ? idx : null;
        if (spool3dMode === "syllables") {
          playStandaloneSegment(seg, "spool", statusSpool);
        } else {
          playBonusSegment(seg);
        }
        updateSpool3DStatus();
        redrawAll();
      },
    });
    spool3d.setFollowPlayhead(spool3dFollow.checked);
  }

  spool3d.setData(
    spool,
    segments,
    silenceId,
    currentDuration,
    getSampleRate(),
    getHop(),
  );

  spool3dPillsEl.innerHTML = "";
  spool3dPillEls = [];
  segments.forEach((seg, idx) => {
    const isSil = silenceId !== null && seg.unit === silenceId;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "seg-pill";
    btn.style.borderLeftColor = segmentColorHex(idx, isSil);
    const shortText =
      silenceId === null
        ? seg.label || `W${idx + 1}`
        : isSil
          ? "SIL"
          : String(seg.unit);
    const fullLabel =
      silenceId === null
        ? `Word ${idx + 1}`
        : isSil
          ? `SIL (${seg.unit})`
          : `Unit ${seg.unit}`;
    btn.textContent = shortText;
    btn.title = `${fullLabel} · ${seg.startTime.toFixed(2)}–${seg.endTime.toFixed(2)} s`;

    btn.addEventListener("mouseenter", () => {
      const st = active3DState();
      st.hoverIdx = idx;
      if (spool3dMode === "syllables") {
        updateSegmentStatus("spool", statusSpool);
      }
      updateSpool3DStatus();
      redrawAll();
    });
    btn.addEventListener("mouseleave", () => {
      const st = active3DState();
      if (st.hoverIdx === idx) {
        st.hoverIdx = null;
        if (spool3dMode === "syllables") {
          updateSegmentStatus("spool", statusSpool);
        }
        updateSpool3DStatus();
        redrawAll();
      }
    });
    btn.addEventListener("click", () => {
      for (const k of Object.keys(states) as Array<keyof typeof states>) {
        states[k].activeIdx = spool3dMode === "syllables" && k === "spool" ? idx : null;
      }
      spoolWordsState.activeIdx = spool3dMode === "words" ? idx : null;
      spool3d?.focusSegment(idx);
      if (spool3dMode === "syllables") {
        playStandaloneSegment(seg, "spool", statusSpool);
      } else {
        playBonusSegment(seg);
      }
      updateSpool3DStatus();
      redrawAll();
    });

    spool3dPillsEl.appendChild(btn);
    spool3dPillEls.push(btn);
  });

  updateSpool3DStatus();
  syncSpool3D(currentPlayhead());
}

function updateSpool3DStatus(): void {
  const st = active3DState();
  const idx = st.hoverIdx ?? st.activeIdx;
  if (idx === null || !st.segments[idx]) {
    const kind = spool3dMode === "words" ? "word" : "syllable";
    statusSpool3d.textContent = `${st.segments.length} ${kind} segments — hover or click on the 3D spiral or pills below.`;
    return;
  }
  const seg = st.segments[idx];
  if (spool3dMode === "words") {
    statusSpool3d.textContent = `Word #${idx + 1} · ${seg.startTime.toFixed(2)}–${seg.endTime.toFixed(2)} s`;
  } else {
    const isSil = seg.unit === getSilenceIds().spool;
    const label = isSil ? `SIL (${seg.unit})` : `Unit ${seg.unit}`;
    statusSpool3d.textContent = `#${idx + 1} · ${label} · ${seg.startTime.toFixed(2)}–${seg.endTime.toFixed(2)} s`;
  }
}

function syncSpool3D(playhead: number | null): void {
  if (!spool3d || bonus3dEl.hidden) return;
  const st = active3DState();
  const isPlaying = isAnyPlaying();
  const playingSegIdx =
    playhead !== null && isPlaying ? segmentAtTime(st.segments, playhead) : -1;
  const effectiveActive = playingSegIdx >= 0 ? playingSegIdx : st.activeIdx;

  spool3d.setHighlight(st.hoverIdx, effectiveActive);
  spool3d.setPlayhead(playhead, isPlaying);

  for (let i = 0; i < spool3dPillEls.length; i += 1) {
    spool3dPillEls[i].classList.toggle("hovered", i === st.hoverIdx);
    spool3dPillEls[i].classList.toggle("active", i === effectiveActive);
  }
  if (st.hoverIdx === null && effectiveActive !== null) {
    updateSpool3DStatus();
  }
}

function showError(err: unknown): void {
  errorEl.hidden = false;
  errorEl.textContent = err instanceof Error ? err.message : String(err);
}

function clearError(): void {
  errorEl.hidden = true;
  errorEl.textContent = "";
}
