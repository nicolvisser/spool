import {
  formatBytes,
  type BundleId,
  type Manifest,
  type ManifestFile,
  type WeightStore,
} from "./manifest";

declare global {
  interface Window {
    showDirectoryPicker?: (options?: {
      mode?: "read" | "readwrite";
      id?: string;
    }) => Promise<FileSystemDirectoryHandle>;
  }
}

export interface Progress {
  loaded: number;
  total: number;
  label: string;
}

type ProgressFn = (progress: Progress) => void;

const OPFS_DIR = "spool-onnx";

export function baseUrlCandidates(): string[] {
  return ["/weights", "/releases"];
}

export async function fetchManifest(): Promise<{ manifest: Manifest; baseUrl: string }> {
  const bust = Date.now();
  for (const base of baseUrlCandidates()) {
    try {
      const resp = await fetch(`${base}/onnx-manifest.json?t=${bust}`, { cache: "no-store" });
      if (resp.ok) {
        const manifest = (await resp.json()) as Manifest;
        if (manifest && Array.isArray(manifest.files) && Array.isArray(manifest.bundles)) {
          return { manifest, baseUrl: base };
        }
      }
    } catch {
      // Try next base URL.
    }
  }
  throw new Error(
    "Could not load onnx-manifest.json from /weights or /releases. " +
      "Upload the ONNX weights to GCS or export them locally.",
  );
}

async function opfsRoot(): Promise<FileSystemDirectoryHandle> {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(OPFS_DIR, { create: true });
}

async function readOpfsBytes(root: FileSystemDirectoryHandle, name: string): Promise<ArrayBuffer> {
  const handle = await root.getFileHandle(name);
  return (await handle.getFile()).arrayBuffer();
}

async function opfsFileMatches(
  root: FileSystemDirectoryHandle,
  file: ManifestFile,
): Promise<boolean> {
  try {
    const handle = await root.getFileHandle(file.name);
    const f = await handle.getFile();
    return f.size === file.bytes;
  } catch {
    return false;
  }
}

export async function cachedBundles(manifest: Manifest): Promise<Set<BundleId>> {
  const ready = new Set<BundleId>();
  const root = await opfsRoot();
  for (const bundle of manifest.bundles) {
    const files = manifest.files.filter((f) => f.bundle === bundle.id);
    if (files.length === 0) continue;
    let ok = true;
    for (const file of files) {
      if (!(await opfsFileMatches(root, file))) {
        ok = false;
        break;
      }
    }
    if (ok) ready.add(bundle.id);
  }
  return ready;
}

export function opfsWeightStore(): WeightStore {
  return {
    label: "Browser OPFS cache",
    read: async (name: string) => {
      const root = await opfsRoot();
      return readOpfsBytes(root, name);
    },
  };
}

export async function downloadBundles(
  manifest: Manifest,
  baseUrl: string,
  bundleIds: BundleId[],
  onProgress: ProgressFn,
): Promise<void> {
  try {
    await navigator.storage.persist();
  } catch {
    // Best-effort persistence.
  }

  const targetSet = new Set(bundleIds);
  const files = manifest.files.filter((f) => targetSet.has(f.bundle));
  const totalBytes = files.reduce((acc, f) => acc + f.bytes, 0);

  const root = await opfsRoot();
  let loaded = 0;
  let completedFiles = 0;
  let nextIdx = 0;
  const CONCURRENCY = 6;
  let lastReport = 0;

  const report = (force = false) => {
    const now = performance.now();
    if (!force && now - lastReport < 100) return;
    lastReport = now;
    onProgress({
      loaded,
      total: totalBytes,
      label: `Downloading checkpoints — ${completedFiles} / ${files.length} files done (${formatBytes(loaded)} / ${formatBytes(totalBytes)})`,
    });
  };

  report(true);

  const downloadOne = async (file: ManifestFile): Promise<void> => {
    if (await opfsFileMatches(root, file)) {
      const existing = await readOpfsBytes(root, file.name);
      if ((await sha256(existing)) === file.sha256) {
        loaded += file.bytes;
        completedFiles += 1;
        report(true);
        return;
      }
    }

    const resp = await fetch(`${baseUrl}/${file.name}?v=${file.sha256.slice(0, 12)}`, {
      cache: "no-store",
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`Failed to fetch ${baseUrl}/${file.name} (HTTP ${resp.status})`);
    }

    const [hashStream, writeStreamBody] = resp.body.tee();
    const hashPromise = new Response(hashStream).arrayBuffer().then(sha256);

    const handle = await root.getFileHandle(file.name, { create: true });
    const writable = await handle.createWritable();
    const counted = writeStreamBody.pipeThrough(
      new TransformStream<Uint8Array, Uint8Array>({
        transform(chunk, controller) {
          loaded += chunk.byteLength;
          report();
          controller.enqueue(chunk);
        },
      }),
    );
    await counted.pipeTo(writable);

    const digest = await hashPromise;
    if (digest !== file.sha256) {
      await root.removeEntry(file.name);
      throw new Error(`Checksum mismatch for ${file.name}`);
    }
    completedFiles += 1;
    report(true);
  };

  const workers = Array.from({ length: Math.min(CONCURRENCY, files.length) }, async () => {
    while (nextIdx < files.length) {
      const idx = nextIdx;
      nextIdx += 1;
      await downloadOne(files[idx]);
    }
  });
  await Promise.all(workers);

  onProgress({
    loaded: totalBytes,
    total: totalBytes,
    label: `Downloaded ${formatBytes(totalBytes)} into browser storage.`,
  });
}

export async function clearBundleCache(manifest: Manifest, bundleId?: BundleId): Promise<void> {
  if (!bundleId) {
    const root = await navigator.storage.getDirectory();
    await root.removeEntry(OPFS_DIR, { recursive: true }).catch(() => undefined);
    return;
  }
  const root = await opfsRoot();
  for (const file of manifest.files.filter((f) => f.bundle === bundleId)) {
    await root.removeEntry(file.name).catch(() => undefined);
  }
}

export function canPickFolder(): boolean {
  return typeof window.showDirectoryPicker === "function";
}

export async function pickLocalFolder(
  manifest: Manifest,
): Promise<{ store: WeightStore; available: Set<BundleId> }> {
  const picker = window.showDirectoryPicker;
  if (!picker) {
    throw new Error("This browser does not support folder selection.");
  }
  const dir = await picker({ mode: "read", id: "spool-weights" });
  const available = new Set<BundleId>();
  for (const bundle of manifest.bundles) {
    const files = manifest.files.filter((f) => f.bundle === bundle.id);
    let ok = files.length > 0;
    for (const file of files) {
      try {
        const h = await dir.getFileHandle(file.name);
        const f = await h.getFile();
        if (f.size !== file.bytes) {
          ok = false;
          break;
        }
      } catch {
        ok = false;
        break;
      }
    }
    if (ok) available.add(bundle.id);
  }
  if (!available.has("backbone")) {
    throw new Error("Selected folder is missing the WavLM-Large backbone ONNX files.");
  }
  return {
    store: {
      label: `Local folder (${dir.name})`,
      read: async (name: string) => {
        const h = await dir.getFileHandle(name);
        return (await h.getFile()).arrayBuffer();
      },
    },
    available,
  };
}

async function sha256(buffer: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return [...new Uint8Array(digest)]
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}
