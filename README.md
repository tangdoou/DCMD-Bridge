# DCMD-Bridge

Official code for **"Decoupled Dual-Consumer Manifold Distillation: Accelerating Frozen Hierarchical Speech Models"**.

<p align="center">
  <a href="https://arxiv.org/abs/2612.13983">
    <img src="assets/dcmd_bridge_architecture.png" alt="DCMD-Bridge method overview" width="100%">
  </a>
</p>
<p align="center">
  <em>DCMD-Bridge method overview. The frozen prefix path feeds two independently distilled heads inside one full-frame static CUDA graph, with offline calibration through the frozen waveform and backbone consumers.</em>
</p>

- **Paper**: [arXiv:2612.13983](https://arxiv.org/abs/2612.13983)
- **Hugging Face Paper**: [https://huggingface.co/papers/2612.13983](https://huggingface.co/papers/2612.13983)
- **Repository**: `https://github.com/tangdoou/DCMD-Bridge`
- **Checkpoints & Audio Demos**: `https://huggingface.co/tangdoou/DCMD-Bridge`

DCMD-Bridge is a lightweight bridge for frozen `Qwen/Qwen3-Omni-30B-A3B-Instruct`
backbones. It predicts the codec residuals of a truncated `K`-step depth prefix
inside a single **full-frame static CUDA graph** replay. Two small heads are
distilled through the frozen talker and waveform decoder; a zero-sync MoE kernel
keeps inference on one device timeline.

## Benchmark Summary (Qwen3-Omni-30B-A3B)

Dedicated NVIDIA A800 BF16 standalone full-frame static CUDA graph timings (`B=1`, `max_seq=384`, unfused PyTorch HF kernels) and held-out bilingual closed-loop quality (`N=210`, official decoding `T=0.9, top_k=50, rep=1.05`):

| Configuration | Depth `K` | Latency (`B=1`) | Speedup vs. Native CG | UTMOS ↑ | SIM-O ↑ | AVG ERR (%) ↓ | Release Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Native `K=15` (Static CG) | `15` | `20.086 ms` | `1.00×` | `4.269` | `1.0000` | `3.33` | Upstream baseline |
| **DCMD-Bridge `K=4` (`Sym-Skip`, `γ=(1,1)`)** | `4` | `10.743 ms` | `1.87×` | `4.195` | `0.9785` | `3.80` | **Released on HF** |
| **DCMD-Bridge `K=2` (`Sym-Skip`, `γ=(1,1)`)** | `2` | `9.014 ms` | `2.23×` | `3.629` | `0.9726` | `3.47` | **Released on HF** |
| DCMD-Bridge `K=4` (`Asym-Skip`, `γ=(0,1)`) | `4` | `≈10.74 ms`† | `1.87×`† | `4.197` | `0.9765` | `3.61` | Paper best (upcoming follow-up) |
| DCMD-Bridge `K=2` (`Asym-Skip`, `γ=(0,1)`) | `2` | `≈9.01 ms`† | `2.23×`† | `3.726` | `0.9713` | `3.79` | Paper best (upcoming follow-up) |

† Same-session paired benchmarks confirm `Asym-Skip` (`γ=(0,1)`) cuts bridge parameters by `33.8%` (`15.56M → 10.31M`) while matching or slightly improving static-graph latency. Under fused `vLLM-Omni 0.32.0` MRv2 Stage-1 Talker decoding on A800, `K=4` reaches `2.23×–2.78×` (`2.11×–2.68×` OmniRunner E2E) and `K=2` reaches `2.70×–4.13×`.

## Repository layout

```
dcmd_bridge/
  modules.py          bridge heads and ridge fitting
  losses.py           mel, STFT, decoder feature, and talker losses
  geometry.py         Jacobian rank and subspace diagnostics
  qwen3_runtime.py    static-cache runners and Triton MoE kernel
scripts/
  train_qwen3_bridge.py
  benchmark_cudagraph.py
  generate_speech.py
```

## Installation

Requires Python >= 3.11, Linux, and an NVIDIA GPU with CUDA (tested with Python 3.12.3).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The runtime expects a local Qwen3-Omni checkpoint with `model.safetensors.index.json`.
`--trajectories-pt` and `--bridge-ckpt` use `weights_only=True`; only use trusted files.

## Training

```bash
python scripts/train_qwen3_bridge.py \
  --model-dir /path/to/Qwen3-Omni \
  --trajectories-pt /path/to/trajectories.pt \
  --depth-k 2 \
  --d-bottleneck-talker 256 \
  --d-bottleneck-c2w 512 \
  --centering tab \
  --output-dir outputs/bridge_k2
```

Each trajectory contains `codes` `[T, 16]`, `past_hidden` `[T, H]`, depth
states `z_steps` `[T, 15, H]` (or `z4` `[T, 4, H]`), plus the source text
and speaker fields. Training first solves the frozen ridge skip, then distills
the talker and codec residual heads separately.

## CUDA Graph latency

```bash
python scripts/benchmark_cudagraph.py \
  --model-dir /path/to/Qwen3-Omni \
  --bridge-ckpt outputs/bridge_k2/bridge_k2.pt \
  --depth-k 2 \
  --batches 1 8 32 \
  --output-json outputs/latency.json
```

The benchmark captures one graph per batch size and reports mean, median, and
ninetieth-percentile frame latency. Add `--verify-eager` to compare one eager
talker step against its captured graph.

## Pretrained Checkpoints

Pretrained `Qwen3-Omni-30B-A3B-Instruct` **`Sym-Skip` (`γ=(1,1)`)** bridge
checkpoints (`K=4` and `K=2`, `centering=tab`, `causal_k=1`,
`d_bottleneck=(256, 512)`) are hosted on Hugging Face (`tangdoou/DCMD-Bridge`):

> **Release roadmap**: This initial release covers Qwen3-Omni-30B-A3B `Sym-Skip` (`K=4/2`) weights and full-frame static CUDA graph runtime. `Asym-Skip` (`γ=(0,1)`) and Sesame CSM-1B checkpoints and runtime support will be released incrementally following the arXiv preprint.

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download tangdoou/DCMD-Bridge \
  qwen3_omni_dcmd_k4_mutab.pt qwen3_omni_dcmd_k2_mutab.pt --local-dir checkpoints
```

## Speech Generation

Run closed-loop speech synthesis to produce a 24 kHz WAV file (stopping when
`codebook_zero == eos_id` inside the runtime loop):

```bash
python scripts/generate_speech.py \
  --model-dir /path/to/Qwen3-Omni-30B-A3B-Instruct \
  --bridge-ckpt checkpoints/qwen3_omni_dcmd_k4_mutab.pt \
  --depth-k 4 \
  --speaker ethan \
  --text "Hello! This is DCMD-Bridge running on Qwen3-Omni." \
  --output-wav outputs/sample_k4.wav
```

## Citation

```bibtex
@misc{tang2026dcmdbridge,
  title         = {Decoupled Dual-Consumer Manifold Distillation: Accelerating Frozen Hierarchical Speech Models},
  author        = {Yixuan Tang},
  year          = {2026},
  eprint        = {2612.13983},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.13983},
  note          = {Code: https://github.com/tangdoou/DCMD-Bridge}
}
```

## License

Apache License 2.0. See `LICENSE`.
