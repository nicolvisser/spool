# Spool

Models and interactive demo for:

> **Do Better Syllable Boundaries Improve Pure Spoken Language Models?**
> Nicol Visser and Herman Kamper
>
> *Submitted to IEEE Signal Processing Letters.*

## Paper

![arXiv](https://img.shields.io/badge/arXiv-Coming_Soon-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)

> **Abstract**
>
> Pure spoken language models are trained on discrete units from self-supervised speech encoders without using any text. Syllable-scale units have recently reduced sequence lengths and bitrates of spoken language models, while showing strong syntactic modeling performance. However, current unsupervised syllable boundaries still fall short of oracle boundaries, so an obvious next step is to improve them. We examine whether pursuing better boundary detection is worthwhile. We compare different strategies in a controlled pipeline where only the boundaries change: fixed-rate boundaries, unsupervised boundaries using the ZeroSyl method, a lightweight supervised predictor, and oracle forced alignments. Every system mean-pools the same self-supervised features within its segments, quantizes them, and trains a language model. We find that the clustered representations obtained using supervised and oracle boundaries follow true syllables more closely on clustering metrics. However, this does not clearly carry over downstream: unsupervised boundaries remain competitive, even leading on lexical probing tasks, while oracle boundaries give only modest gains on syntax and narrative probes. Boundary quality is therefore not the bottleneck. However, boundaries still matter at low bitrate: at roughly 50 bit/s, fixed-rate pooling trails on every probe. Higher-rate fixed pooling is competitive on lexical and narrative probes, though it still lags on syntax. Variable-rate segmentation therefore still matters for low-bitrate spoken language modeling.

## Demo

[![Open Interactive Demo](https://img.shields.io/badge/Interactive_Demo-Open_in_Browser-2563eb?style=for-the-badge&logo=netlify&logoColor=white)](https://spool-demo.netlify.app/)

Please open an issue if you encounter any problems.

## Quick Start (Python)

Install dependencies (for example with `uv`):

```bash
uv sync
```

Download the checkpoints from the `v1.0.0` [GitHub Release](https://github.com/nicolvisser/spool/releases/tag/v1.0.0) into `checkpoints/`:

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

---

*Note: This public demo repository and interactive web application were assembled with AI assistance by extracting and packaging the authors' models and checkpoints from the original research repository, with all outputs verified against the original PyTorch implementation. To halve download size in the browser demo, the 22 WavLM-Large transformer layer* `.bin` *files are stored in* `float16` *(upcast to* `float32` *at runtime); the Python checkpoints remain full* `float32`*.*
