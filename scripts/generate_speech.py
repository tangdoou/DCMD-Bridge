#!/usr/bin/env python3
"""Generate closed-loop Qwen3-Omni speech WAV using DCMD-Bridge checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys
import wave

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcmd_bridge.qwen3_runtime import (
    extract_codebook_tables,
    generate_speech_waveform,
    load_bridge_checkpoint,
    load_qwen3_models,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Synthesize speech with Qwen3-Omni and DCMD-Bridge.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--bridge-ckpt", default="")
    parser.add_argument("--depth-k", type=int, default=4)
    parser.add_argument("--user-text", default="Please read the following sentence clearly.")
    parser.add_argument(
        "--text",
        default="Hello! This is a quick test of DCMD-Bridge running on Qwen3-Omni.",
    )
    parser.add_argument("--speaker", default="ethan", choices=["ethan", "chelsie", "aiden"])
    parser.add_argument("--output-wav", default="output.wav")
    parser.add_argument("--max-frames", type=int, default=240)
    parser.add_argument("--max-seq", type=int, default=384)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def save_pcm16_wav(path: str, wav: np.ndarray, sample_rate: int = 24000) -> float:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    clipped = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    peak_abs = float(np.max(np.abs(clipped))) if clipped.size else 0.0
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16.tobytes())
    return peak_abs


def main():
    args = parse_args()
    if not 0 <= args.depth_k <= 15:
        raise ValueError(f"--depth-k must be in [0, 15], got {args.depth_k}.")
    if not args.bridge_ckpt and args.depth_k < 15:
        raise ValueError("--bridge-ckpt is required unless --depth-k 15.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3-Omni speech generation.")

    set_seed(args.seed)
    device = "cuda"
    config, tokenizer, thinker_embed, talker, code2wav = load_qwen3_models(args.model_dir, device)
    tables = extract_codebook_tables(talker, code2wav, device=device)

    if args.bridge_ckpt:
        talker_bridge, codec_bridge, means, checkpoint_depth = load_bridge_checkpoint(
            args.bridge_ckpt,
            device,
            expected_depth=args.depth_k,
        )
        if checkpoint_depth != args.depth_k:
            raise ValueError(
                f"Checkpoint depth {checkpoint_depth} does not match --depth-k {args.depth_k}."
            )
    else:
        talker_bridge, codec_bridge, means = None, None, None

    result = generate_speech_waveform(
        config=config,
        tokenizer=tokenizer,
        thinker_embed=thinker_embed,
        talker=talker,
        code2wav=code2wav,
        tables=tables,
        user_text=args.user_text,
        assistant_text=args.text,
        speaker=args.speaker,
        depth_k=args.depth_k,
        talker_bridge=talker_bridge,
        codec_bridge=codec_bridge,
        means=means,
        max_frames=args.max_frames,
        max_seq=args.max_seq,
        do_sample=not args.greedy,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        device=device,
    )
    peak_abs = save_pcm16_wav(args.output_wav, result["wav"], result["sample_rate"])
    summary = {
        "output_wav": os.path.basename(args.output_wav),
        "depth_k": args.depth_k,
        "speaker": args.speaker,
        "num_frames": result["num_frames"],
        "duration_sec": result["duration_sec"],
        "ended_eos": result["ended_eos"],
        "peak_abs": round(peak_abs, 4),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
