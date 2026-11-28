#!/usr/bin/env bash
# Build and publish the Spool browser demo site via Netlify.
#
# How the deployment works:
#   1. Google Cloud Storage hosts the ONNX model files
#      (`https://storage.googleapis.com/zerospeech-checkpoints/spool-demo/<file>`).
#   2. Netlify hosts the static Vite build (`demo/dist/`) and uses `demo/netlify.toml`
#      + `demo/netlify/edge-functions/releases.ts` to:
#        - Proxy `/releases/*` -> `https://storage.googleapis.com/zerospeech-checkpoints/spool-demo/*`
#          with `Cross-Origin-Resource-Policy: cross-origin` so the browser can
#          download checkpoints into OPFS under COEP.
#        - Set Cross-Origin-Opener-Policy & Cross-Origin-Embedder-Policy headers
#          so multi-threaded ONNX Runtime WebAssembly runs at full speed.
#
# Option A — One-command CLI deploy (this script):
#   1. Upload `demo/weights/onnx-*` to `gs://zerospeech-checkpoints/spool-demo/`.
#   2. Authenticate once: `npx netlify-cli login`
#   3. Run: `./publish_demo.sh`
#
# Option B — Continuous deploy via Netlify Dashboard + GitHub:
#   1. Push the `spool/` directory as the root of `github.com/nicolvisser/spool`.
#   2. In Netlify -> Add new site -> Import from GitHub -> select `nicolvisser/spool`.
#   3. Set Base directory: `demo`, Build command: `npm run build`,
#      Publish directory: `demo/dist` (automatically picked up from `demo/netlify.toml`).
#   4. Optionally point your `github.io` CNAME or link from your GitHub Pages README
#      to the published Netlify URL (`https://<site-name>.netlify.app`).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMO_DIR="$SCRIPT_DIR/demo"

cd "$DEMO_DIR"
npm ci
npm run build

if [[ "${1:-}" == "--build-only" ]]; then
  echo "Build succeeded at $DEMO_DIR/dist"
  exit 0
fi

npx netlify-cli deploy --prod --dir=dist
