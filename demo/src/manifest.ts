export type BundleId =
  | "backbone"
  | "zerosyl"
  | "spool"
  | "spool_words"
  | "fixed_5hz"
  | "fixed_10hz"
  | "mfa";

export type SystemId = Exclude<BundleId, "backbone" | "spool_words">;

export interface TensorSpec {
  name: string;
  dtype: "float32" | "float16";
  shape: number[];
  offset: number;
  nbytes: number;
}

export interface ManifestFile {
  name: string;
  role: "frontend" | "position_bias" | "layer_graph" | "postprocess" | "layer";
  bundle: BundleId;
  sha256: string;
  bytes: number;
  layer?: number;
  tensors?: TensorSpec[];
}

export interface BundleSpec {
  id: BundleId;
  label: string;
  required: boolean;
  bytes: number;
}

export interface Manifest {
  format: number;
  id: string;
  total_bytes: number;
  sample_rate: number;
  hop: number;
  num_layers: number;
  boundary_layer: number;
  output_layer: number;
  spool_words_layer?: number;
  max_seconds: number;
  silence_ids: Record<SystemId, number>;
  bundles: BundleSpec[];
  files: ManifestFile[];
}

export interface WeightStore {
  label: string;
  read: (name: string) => Promise<ArrayBuffer>;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value.toFixed(value >= 10 || index === 0 ? 1 : 2)} ${units[index]}`;
}
