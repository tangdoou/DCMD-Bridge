#!/usr/bin/env python3
"""Measure single-graph full-frame latency for the static Qwen3-Omni runtime."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcmd_bridge.qwen3_runtime import (
    StaticCodePredictorRunner,
    StaticTalkerCGRunner,
    build_talker_inputs_from_text,
    extract_codebook_tables,
    load_bridge_checkpoint,
    load_qwen3_models,
    set_seed,
    verify_step_parity,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark the unified frame CUDA Graph.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--bridge-ckpt", default="")
    parser.add_argument("--depth-k", type=int, default=2)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--output-json", default="cudagraph_benchmark.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-eager", action="store_true")
    return parser.parse_args()


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def benchmark_batch(
    batch_size: int,
    config,
    tokenizer,
    thinker_embed,
    talker,
    tables,
    talker_bridge,
    codec_bridge,
    means,
    depth_k: int,
    max_seq: int,
    warmup: int,
    iters: int,
    verify_eager: bool,
    device: str,
):
    inputs = build_talker_inputs_from_text(
        config,
        tokenizer,
        thinker_embed,
        talker,
        "Describe the scene in one sentence.",
        "A quiet room with warm afternoon light.",
        speaker="ethan",
        device=device,
    )
    runner = StaticTalkerCGRunner(
        talker,
        config,
        batch_size=batch_size,
        max_seq=max_seq,
        device=device,
    )
    codebook_zero, past_hidden, prefix_len, rope_deltas = runner.prefill_from_inputs(inputs)
    hidden_size = int(
        getattr(
            talker.config.text_config,
            "hidden_size",
            talker.get_input_embeddings().embedding_dim,
        )
    )
    if tuple(past_hidden.shape) != (batch_size, 1, hidden_size):
        raise ValueError("prefill_from_inputs returned an unexpected hidden-state shape.")
    if prefix_len + 2 > max_seq:
        raise ValueError(f"max_seq={max_seq} is too small for prefix length {prefix_len}.")

    safe_cb0 = torch.where(
        (codebook_zero < 0) | (codebook_zero >= 2048) | (codebook_zero == runner.eos_id),
        torch.zeros_like(codebook_zero),
        codebook_zero,
    )
    trailing = inputs["trailing_text_hidden"]
    pad = inputs["tts_pad_embed"]
    if pad.dim() == 2:
        pad = pad.unsqueeze(1)
    next_text = trailing[:, :1, :] if trailing.shape[1] > 0 else pad[:, :1, :]
    runner.static_embed.copy_(talker.get_input_embeddings()(safe_cb0) + next_text)
    runner.static_kv_pos.fill_(prefix_len)
    runner.static_rope_pos.copy_(rope_deltas + prefix_len)
    runner.static_attn_mask.fill_(-1e4)
    runner.static_attn_mask[:, :, :, : prefix_len + 1].zero_()

    verification = None
    if verify_eager:
        verification = verify_step_parity(runner)
        print("[Verify]", json.dumps(verification))

    code_runner = StaticCodePredictorRunner(
        talker.code_predictor,
        batch_size=batch_size,
        device=device,
    )
    graph, _, refs = runner.capture_unified_frame_graph(
        code_runner,
        tables,
        depth_k,
        talker_head=talker_bridge,
        codec_head=codec_bridge,
        means=means,
    )

    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for index in range(iters):
        starts[index].record()
        graph.replay()
        ends[index].record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in zip(starts, ends)]

    result = {
        "batch_size": batch_size,
        "mean_ms": round(statistics.mean(times), 3),
        "p50_ms": round(percentile(times, 0.50), 3),
        "p90_ms": round(percentile(times, 0.90), 3),
        "min_ms": round(min(times), 3),
        "frames_per_sec": round(batch_size * 1000.0 / statistics.mean(times), 2),
        "prefix_len": int(prefix_len),
        "max_seq": int(max_seq),
    }
    if verification is not None:
        result["verification"] = verification
    del graph, refs, code_runner, runner
    torch.cuda.empty_cache()
    return result


def main():
    args = parse_args()
    if not 0 <= args.depth_k <= 15:
        raise ValueError(f"--depth-k must be in [0, 15], got {args.depth_k}.")
    set_seed(args.seed)
    device = "cuda"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for graph capture.")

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

    results = []
    for batch_size in args.batches:
        print(f"[Benchmark] batch={batch_size}")
        results.append(
            benchmark_batch(
                batch_size,
                config,
                tokenizer,
                thinker_embed,
                talker,
                tables,
                talker_bridge,
                codec_bridge,
                means,
                args.depth_k,
                args.max_seq,
                args.warmup,
                args.iters,
                args.verify_eager,
                device,
            )
        )

    payload = {
        "depth_k": args.depth_k,
        "hidden_size": int(config.talker_config.text_config.hidden_size),
        "num_layers": int(config.talker_config.text_config.num_hidden_layers),
        "bridge_checkpoint": bool(args.bridge_ckpt),
        "results": results,
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
