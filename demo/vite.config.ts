import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const root = path.dirname(fileURLToPath(import.meta.url));
const weightsDir = path.resolve(root, "weights");

function localWeights(): Plugin {
  const handle = (
    req: { url?: string },
    res: NodeJS.WritableStream & {
      setHeader: (name: string, value: string) => void;
      statusCode?: number;
    },
    next: () => void,
  ) => {
    const url = decodeURIComponent((req.url ?? "").split("?")[0]);
    if (!url.startsWith("/weights/")) {
      next();
      return;
    }
    const relative = url.slice("/weights/".length);
    const file = path.normalize(path.join(weightsDir, relative));
    if (!file.startsWith(weightsDir + path.sep) && file !== weightsDir) {
      next();
      return;
    }
    if (!fs.existsSync(file) || !fs.statSync(file).isFile()) {
      next();
      return;
    }
    const stat = fs.statSync(file);
    const type = file.endsWith(".json")
      ? "application/json"
      : "application/octet-stream";
    res.statusCode = 200;
    res.setHeader("Content-Type", type);
    res.setHeader("Content-Length", String(stat.size));
    fs.createReadStream(file).pipe(res);
  };

  return {
    name: "spool-local-weights",
    configureServer(server) {
      server.middlewares.use(handle);
    },
    configurePreviewServer(server) {
      server.middlewares.use(handle);
    },
  };
}

const isolated = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  plugins: [localWeights()],
  server: { port: 5173, headers: isolated },
  preview: { headers: isolated },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  assetsInclude: ["**/*.wasm"],
});
