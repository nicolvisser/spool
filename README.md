# Spool

Models and interactive browser demo for:

> **Do Better Syllable Boundaries Improve Pure Spoken Language Models?**
> Nicol Visser and Herman Kamper
>
> *Submitted to IEEE Signal Processing Letters. arXiv preprint coming soon.*

## Repository Layout

- `models/` — Minimal, standalone PyTorch implementations of WavLM-Large (`WavLMEncoder`), boundary/pooling strategies (`ZeroSylPooler`, `SpoolPooler`, `TimestampPooler`, `FixedPooler`), spherical *k*-means quantizers (`FeatureQuantizer`), and OPT-125M spoken language model loading (`load_opt_lm`).
- `samples/` — Five LibriSpeech `dev-clean` utterances (`.flac`) with matching MFA `.TextGrid` syllable alignments.
- `example_usage.py` — End-to-end example encoding audio into discrete units for all five systems (ZeroSyl, Spool, MFA, Fixed 5 Hz, Fixed 10 Hz) and running a forward pass through the ZeroSyl OPT-125M spoken language model.
- `export_onnx.py` — Exports the 22-layer WavLM-Large backbone and all five system heads to ONNX for browser inference.
- `demo/` — Browser demo (ONNX Runtime Web + WebAssembly mel spectrogram + Canvas waveform/signal/segment player).
- `tests/` — Bit-for-bit verification tests against the main research repo and ONNX Runtime.

## Quick Start (Python)

Install dependencies (for example with `uv`):

```bash
uv sync
```

Download the checkpoints from the [`v1.0.0` GitHub Release](https://github.com/nicolvisser/spool/releases/tag/v1.0.0) into `checkpoints/`:

```bash
mkdir -p checkpoints/quantizers checkpoints/opt125m/zerosyl-10k

# Base WavLM-Large and Spool linear phasor predictors (syllables + bonus word-level)
gh release download v1.0.0 --repo nicolvisser/spool -D checkpoints \
  -p "WavLM-Large.pt" \
  -p "spool-syllables-boundary_layer-13.pt" \
  -p "spool-words-boundary_layer-22.pt"

# Quantizers
gh release download v1.0.0 --repo nicolvisser/spool -D checkpoints/quantizers \
  -p "quantizer-*.tar.gz"
for f in checkpoints/quantizers/quantizer-*.tar.gz; do
  tar -xzf "$f" -C checkpoints/quantizers && rm "$f"
done

# ZeroSyl OPT-125M language model
gh release download v1.0.0 --repo nicolvisser/spool -D checkpoints/opt125m/zerosyl-10k \
  -p "opt125m-zerosyl-10k.pt"
mv checkpoints/opt125m/zerosyl-10k/opt125m-zerosyl-10k.pt \
   checkpoints/opt125m/zerosyl-10k/zerosyl-10k.pt
```

Run the minimal example:

```bash
python example_usage.py
```

## Browser Demo

To run the ONNX browser demo locally:

```bash
# 1. Export ONNX weights into demo/weights/ (requires `onnx`, `onnxruntime`, `onnxscript`)
python export_onnx.py

# 2. Start the Vite dev server
cd demo
npm install
npm run dev
```

Open the URL printed by Vite, switch to the **Checkpoints** tab to cache the ONNX weights into browser storage (OPFS) or select `demo/weights/`, then use the **Demo** tab to inspect LibriSpeech samples, upload audio, or record from your microphone.

See `publish_demo.sh` for Netlify deployment instructions (including GitHub Releases CORS proxying and COOP/COEP headers).

---

*Note: This public demo repository and interactive web application were assembled with AI assistance by extracting and packaging the authors' models and checkpoints from the original research repository, with all outputs verified against the original PyTorch implementation. To halve download size in the browser demo, the 22 WavLM-Large transformer layer `.bin` files are stored in `float16` (upcast to `float32` at runtime); the Python checkpoints remain full `float32`.*
