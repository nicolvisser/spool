import * as ort from "onnxruntime-web/wasm";

import type { BundleId, Manifest, TensorSpec, WeightStore } from "./manifest";

export interface EncodeStep {
  done: number;
  total: number;
  label: string;
}

export interface MfaSyllable {
  start: number;
  end: number;
  text: string;
}

export interface ZeroSylOutput {
  normsRaw: Float32Array;
  normsSmooth: Float32Array;
  peaks: Int32Array;
  segmentIndices: Int32Array;
  units: Int32Array;
}

export interface SpoolOutput {
  cosRaw: Float32Array;
  sinRaw: Float32Array;
  cosSmooth: Float32Array;
  peaks: Int32Array;
  segmentIndices: Int32Array;
  units: Int32Array;
}

export interface SpoolWordsOutput {
  cosRaw: Float32Array;
  sinRaw: Float32Array;
  cosSmooth: Float32Array;
  peaks: Int32Array;
  segmentIndices: Int32Array;
}

export interface FixedOutput {
  segmentIndices: Int32Array;
  units: Int32Array;
}

export interface MfaOutput {
  segmentIndices: Int32Array;
  units: Int32Array;
}

export interface EncodeResult {
  numFrames: number;
  zerosyl?: ZeroSylOutput;
  spool?: SpoolOutput;
  spoolWords?: SpoolWordsOutput;
  fixed5hz?: FixedOutput;
  fixed10hz?: FixedOutput;
  mfa?: MfaOutput;
}

export interface MemoryProfile {
  mode: "low" | "standard";
  deviceMemoryGb: number | null;
  numThreads: number;
  label: string;
}

let runtimeReady = false;
let cachedProfile: MemoryProfile | null = null;

export function detectMemoryProfile(): MemoryProfile {
  if (cachedProfile) return cachedProfile;
  const deviceMemory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  const deviceMemoryGb =
    typeof deviceMemory === "number" && Number.isFinite(deviceMemory)
      ? deviceMemory
      : null;
  const isMobile = /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
  const lowMem = isMobile || (deviceMemoryGb !== null && deviceMemoryGb <= 4);

  const threads = lowMem
    ? 1
    : crossOriginIsolated
      ? Math.min(8, navigator.hardwareConcurrency || 1)
      : 1;

  const memText = deviceMemoryGb !== null ? `${deviceMemoryGb} GB RAM` : isMobile ? "mobile" : "desktop";
  const modeText = lowMem ? "Low-memory mode" : "Standard mode";
  cachedProfile = {
    mode: lowMem ? "low" : "standard",
    deviceMemoryGb,
    numThreads: threads,
    label: `${modeText} (${memText} · ${threads} ${threads === 1 ? "thread" : "threads"})`,
  };
  return cachedProfile;
}

function prepareRuntime(): MemoryProfile {
  const profile = detectMemoryProfile();
  if (!runtimeReady) {
    if (import.meta.env.PROD) {
      ort.env.wasm.wasmPaths = "/ort/";
    }
    ort.env.wasm.numThreads = profile.numThreads;
    runtimeReady = true;
  }
  return profile;
}

/** Match ``extract_boundaries_from_timestamps`` + ``build_segment_indices`` in Python. */
export function buildMfaSegmentIndices(
  syllables: MfaSyllable[],
  numFrames: number,
  sampleRate: number,
  hop: number,
): Int32Array {
  const factor = sampleRate / hop;
  const rawBounds = syllables.map((s) =>
    Math.min(numFrames, Math.max(0, Math.round(s.start * factor))),
  );
  rawBounds.push(numFrames);

  const bounds: number[] = [];
  for (const b of rawBounds) {
    if (bounds.length === 0 || bounds[bounds.length - 1] !== b) {
      if (b > 0) bounds.push(b);
    }
  }

  const out = new Int32Array(numFrames);
  let bi = 0;
  for (let t = 0; t < numFrames; t += 1) {
    while (bi < bounds.length && bounds[bi] <= t) bi += 1;
    out[t] = bi;
  }
  return out;
}

export async function encodeClip(
  store: WeightStore,
  manifest: Manifest,
  availableBundles: Set<BundleId>,
  wav: Float32Array,
  mfaSyllables: MfaSyllable[] | null,
  onStep: (step: EncodeStep) => void,
): Promise<EncodeResult> {
  const profile = prepareRuntime();
  const isLowMem = profile.mode === "low";

  const total = manifest.num_layers + 2;
  const options: ort.InferenceSession.SessionOptions = isLowMem
    ? {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "basic",
        enableCpuMemArena: false,
        enableMemPattern: false,
      }
    : {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      };

  const stepPause = () => (isLowMem ? yieldForGc() : paint());

  onStep({ done: 0, total, label: "Running WavLM convolutional frontend..." });
  await paint();
  let hidden: ort.Tensor;
  {
    const frontend = await createSessionFromStore(store, "onnx-frontend.onnx", options);
    const wavTensor = new ort.Tensor("float32", wav, [1, 1, wav.length]);
    const first = await frontend.run({ wav: wavTensor });
    wavTensor.dispose();
    hidden = first.hidden;
    await frontend.release();
  }
  const numFrames = Number(hidden.dims[1]);
  onStep({ done: 1, total, label: "Computing relative position bias..." });
  await stepPause();

  let bias: ort.Tensor;
  {
    const biasSession = await createSessionFromStore(
      store,
      "onnx-position_bias.onnx",
      options,
    );
    bias = (await biasSession.run({ hidden })).position_bias;
    await biasSession.release();
  }

  let layer13: ort.Tensor | null = null;
  let layer22: ort.Tensor | null = null;

  {
    const layer = await createSessionFromStore(store, "onnx-layer.onnx", options);
    for (let index = 0; index < manifest.num_layers; index += 1) {
      const file = manifest.files.find(
        (item) => item.role === "layer" && item.layer === index,
      );
      if (!file?.tensors) {
        throw new Error(`Missing layer ${index} weights in manifest`);
      }
      onStep({
        done: index + 1,
        total,
        label: `Running WavLM transformer layer ${index + 1} / ${manifest.num_layers}`,
      });
      let weights: Record<string, ort.Tensor> | null = tensorsFrom(
        await store.read(file.name),
        file.tensors,
      );
      const out = await layer.run({
        hidden,
        position_bias: bias,
        ...weights,
      });
      const next = out.hidden_out;
      if (index + 1 === manifest.boundary_layer) layer13 = cloneTensor(next);
      if (index + 1 === manifest.output_layer) layer22 = cloneTensor(next);
      hidden.dispose();
      for (const t of Object.values(weights)) t.dispose();
      weights = null;
      hidden = next;
      await paint();
    }
    await layer.release();
  }

  hidden.dispose();
  bias.dispose();
  await stepPause();

  if (!layer13 || !layer22) {
    throw new Error("Failed to capture WavLM layer 13 or layer 22 hidden states");
  }

  onStep({ done: total - 1, total, label: "Pooling and quantizing segments..." });
  await paint();

  const result: EncodeResult = { numFrames };

  try {
    if (availableBundles.has("zerosyl")) {
      const sess = await createSessionFromStore(
        store,
        "onnx-postprocess_zerosyl.onnx",
        options,
      );
      const out = await sess.run({ layer13, layer22 });
      await sess.release();
      result.zerosyl = {
        normsRaw: asFloats(out.norms_raw),
        normsSmooth: asFloats(out.norms_smooth),
        peaks: asInts(out.peaks),
        segmentIndices: asInts(out.segment_indices),
        units: asInts(out.units),
      };
      disposeOutputs(out);
      await stepPause();
    }

    if (availableBundles.has("spool")) {
      const sess = await createSessionFromStore(
        store,
        "onnx-postprocess_spool.onnx",
        options,
      );
      const out = await sess.run({ layer13, layer22 });
      await sess.release();
      result.spool = {
        cosRaw: asFloats(out.cos_raw),
        sinRaw: asFloats(out.sin_raw),
        cosSmooth: asFloats(out.cos_smooth),
        peaks: asInts(out.peaks),
        segmentIndices: asInts(out.segment_indices),
        units: asInts(out.units),
      };
      disposeOutputs(out);
      await stepPause();
    }

    const wordsUsesLayer13 = manifest.spool_words_layer === 13;
    if (availableBundles.has("spool_words") && wordsUsesLayer13) {
      result.spoolWords = await runSpoolWords(store, options, layer13);
      await stepPause();
    }

    // Free layer13 early before loading remaining 40 MB layer-22 postprocessors.
    layer13.dispose();
    layer13 = null;

    if (availableBundles.has("spool_words") && !wordsUsesLayer13) {
      result.spoolWords = await runSpoolWords(store, options, layer22);
      await stepPause();
    }

    if (availableBundles.has("fixed_5hz")) {
      const sess = await createSessionFromStore(
        store,
        "onnx-postprocess_fixed_5hz.onnx",
        options,
      );
      const out = await sess.run({ layer22 });
      await sess.release();
      result.fixed5hz = {
        segmentIndices: asInts(out.segment_indices),
        units: asInts(out.units),
      };
      disposeOutputs(out);
      await stepPause();
    }

    if (availableBundles.has("fixed_10hz")) {
      const sess = await createSessionFromStore(
        store,
        "onnx-postprocess_fixed_10hz.onnx",
        options,
      );
      const out = await sess.run({ layer22 });
      await sess.release();
      result.fixed10hz = {
        segmentIndices: asInts(out.segment_indices),
        units: asInts(out.units),
      };
      disposeOutputs(out);
      await stepPause();
    }

    if (availableBundles.has("mfa") && mfaSyllables && mfaSyllables.length > 0) {
      const mfaSegIndices = buildMfaSegmentIndices(
        mfaSyllables,
        numFrames,
        manifest.sample_rate,
        manifest.hop,
      );
      const segBig = new BigInt64Array(numFrames);
      for (let i = 0; i < numFrames; i += 1) segBig[i] = BigInt(mfaSegIndices[i]);
      const segTensor = new ort.Tensor("int64", segBig, [1, numFrames]);
      const sess = await createSessionFromStore(
        store,
        "onnx-postprocess_mfa.onnx",
        options,
      );
      const out = await sess.run({ layer22, segment_indices: segTensor });
      await sess.release();
      segTensor.dispose();
      result.mfa = {
        segmentIndices: mfaSegIndices,
        units: asInts(out.units),
      };
      disposeOutputs(out);
    }
  } finally {
    layer13?.dispose();
    layer22.dispose();
  }

  onStep({ done: total, total, label: "Done" });
  return result;
}

async function createSessionFromStore(
  store: WeightStore,
  name: string,
  options: ort.InferenceSession.SessionOptions,
): Promise<ort.InferenceSession> {
  const bytes = await store.read(name);
  return ort.InferenceSession.create(bytes, options);
}

async function runSpoolWords(
  store: WeightStore,
  options: ort.InferenceSession.SessionOptions,
  boundaryInput: ort.Tensor,
): Promise<SpoolWordsOutput> {
  const sess = await createSessionFromStore(
    store,
    "onnx-postprocess_spool_words.onnx",
    options,
  );
  const out = await sess.run({ boundary_features: boundaryInput });
  await sess.release();
  const res: SpoolWordsOutput = {
    cosRaw: asFloats(out.cos_raw),
    sinRaw: asFloats(out.sin_raw),
    cosSmooth: asFloats(out.cos_smooth),
    peaks: asInts(out.peaks),
    segmentIndices: asInts(out.segment_indices),
  };
  disposeOutputs(out);
  return res;
}

function disposeOutputs(outputs: Record<string, ort.Tensor>): void {
  for (const t of Object.values(outputs)) {
    t.dispose();
  }
}

function tensorsFrom(buffer: ArrayBuffer, specs: TensorSpec[]): Record<string, ort.Tensor> {
  const tensors: Record<string, ort.Tensor> = {};
  for (const spec of specs) {
    const data =
      spec.dtype === "float16"
        ? float16ToFloat32(new Uint16Array(buffer, spec.offset, spec.nbytes / 2))
        : new Float32Array(buffer, spec.offset, spec.nbytes / 4);
    tensors[spec.name] = new ort.Tensor("float32", data, spec.shape);
  }
  return tensors;
}

function float16ToFloat32(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i += 1) {
    const h = src[i];
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) {
      out[i] = (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    } else if (e === 0x1f) {
      out[i] = f ? NaN : (s ? -Infinity : Infinity);
    } else {
      out[i] = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
    }
  }
  return out;
}

function cloneTensor(tensor: ort.Tensor): ort.Tensor {
  return new ort.Tensor("float32", new Float32Array(asFloats(tensor)), tensor.dims);
}

function asFloats(tensor: ort.Tensor): Float32Array {
  if (tensor.data instanceof Float32Array) return new Float32Array(tensor.data);
  return Float32Array.from(tensor.data as ArrayLike<number>);
}

function asInts(tensor: ort.Tensor): Int32Array {
  const data = tensor.data;
  if (data instanceof BigInt64Array || data instanceof BigUint64Array) {
    const out = new Int32Array(data.length);
    for (let i = 0; i < data.length; i += 1) out[i] = Number(data[i]);
    return out;
  }
  return Int32Array.from(data as ArrayLike<number>);
}

function paint(): Promise<void> {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

function yieldForGc(): Promise<void> {
  return new Promise((resolve) =>
    requestAnimationFrame(() => window.setTimeout(resolve, 0)),
  );
}
