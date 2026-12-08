#!/usr/bin/env python3
"""Train talker and codec bridges on frozen Qwen3-Omni consumers."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
from transformers import AutoTokenizer, Qwen3OmniMoeConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeCode2Wav,
    Qwen3OmniMoeTalkerForConditionalGeneration,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcmd_bridge.losses import MultiScaleMelLoss, code2wav_distillation_loss, code2wav_forward_with_features
from dcmd_bridge.losses import talker_distillation_loss
from dcmd_bridge.modules import FrozenSkipBridge, StatelessFrontierBridge, fit_ridge_head
from dcmd_bridge.qwen3_runtime import (
    build_talker_inputs_from_text,
    extract_codebook_tables,
    load_submodules_from_safetensors,
    pack_moe_experts,
    set_seed,
    strip_prefix,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train DCMD-Bridge heads on a single GPU.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--trajectories-pt", required=True)
    parser.add_argument("--depth-k", type=int, default=2)
    parser.add_argument("--d-bottleneck-talker", type=int, default=256)
    parser.add_argument("--d-bottleneck-c2w", type=int, default=512)
    parser.add_argument("--centering", choices=("tab", "emp"), default="tab")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs-talker", type=int, default=6)
    parser.add_argument("--epochs-codec", type=int, default=12)
    parser.add_argument("--lr-talker", type=float, default=5e-4)
    parser.add_argument("--lr-codec", type=float, default=6e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _check_tensor(value, name: str, ndim: int, floating: bool | None = None):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if value.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {value.ndim}.")
    if floating is True and not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor.")
    if floating is False and (value.is_floating_point() or value.is_complex()):
        raise TypeError(f"{name} must be an integer tensor.")
    return value


def _validate_trajectory(traj, index: int, depth_k=None):
    if not isinstance(traj, dict):
        raise TypeError(f"Trajectory {index} must be a dict.")
    for key in ("codes", "past_hidden", "user_text", "assistant_text"):
        if key not in traj:
            raise ValueError(f"Trajectory {index} is missing '{key}'.")
    codes = _check_tensor(traj["codes"], f"trajectories[{index}].codes", 2, floating=False)
    hidden = _check_tensor(traj["past_hidden"], f"trajectories[{index}].past_hidden", 2, floating=True)
    if codes.shape[1] != 16:
        raise ValueError(f"trajectories[{index}].codes must have shape [T, 16].")
    if hidden.shape[0] != codes.shape[0] or hidden.shape[1] <= 0:
        raise ValueError(f"trajectories[{index}].past_hidden must have shape [T, H].")
    if codes.numel() > 0 and (int(codes.min()) < 0 or int(codes.max()) >= 2048):
        raise ValueError(f"trajectories[{index}].codes must be in [0, 2047].")
    for key in ("user_text", "assistant_text"):
        if not isinstance(traj[key], str):
            raise TypeError(f"trajectories[{index}].{key} must be a string.")
    if "speaker" in traj and not isinstance(traj["speaker"], str):
        raise TypeError(f"trajectories[{index}].speaker must be a string.")
    for key, depth_count in (("z_steps", 15), ("z4", 4)):
        if key in traj:
            value = _check_tensor(traj[key], f"trajectories[{index}].{key}", 3, floating=True)
            if value.shape != (codes.shape[0], depth_count, hidden.shape[1]):
                raise ValueError(
                    f"trajectories[{index}].{key} must have shape "
                    f"[{codes.shape[0]}, {depth_count}, {hidden.shape[1]}]."
                )
    if depth_k is not None and depth_k > 0:
        if depth_k > 4 and "z_steps" not in traj:
            raise ValueError(f"Trajectory {index} needs 'z_steps' for depth_k={depth_k}.")
        if depth_k <= 4 and "z_steps" not in traj and "z4" not in traj:
            raise ValueError(f"Trajectory {index} needs 'z_steps' or 'z4' for depth_k={depth_k}.")
    elif depth_k is None and "z_steps" not in traj and "z4" not in traj:
        raise ValueError(f"Trajectory {index} needs 'z_steps' or 'z4' depth states.")


def load_trajectories(path: str, depth_k=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "train" in payload:
        if not isinstance(payload["train"], list) or not isinstance(payload.get("val", []), list):
            raise TypeError("Trajectory splits must be lists.")
        train, val = list(payload["train"]), list(payload.get("val", []))
    elif isinstance(payload, list):
        train, val = payload, []
    else:
        raise ValueError("Trajectory file must be a list or a dict with a 'train' split.")
    if not train:
        raise ValueError("Trajectory file contains no training items.")
    for index, traj in enumerate(train + val):
        _validate_trajectory(traj, index, depth_k=depth_k)
    return train, val


def split_train_val(trajs, val_fraction: float):
    if not trajs:
        raise ValueError("No training trajectories were found.")
    count = len(trajs)
    val_count = max(1, int(round(count * val_fraction))) if count > 1 else 0
    indices = list(range(count))
    random.Random(0).shuffle(indices)
    val_indices = set(indices[:val_count])
    train = [traj for index, traj in enumerate(trajs) if index not in val_indices]
    val = [traj for index, traj in enumerate(trajs) if index in val_indices]
    return train, val


def depth_feature(traj, depth_k: int) -> torch.Tensor:
    if depth_k == 0:
        raise ValueError("depth_k must be positive when depth features are requested.")
    if "z_steps" in traj:
        return traj["z_steps"][:, depth_k - 1, :].float()
    if "z4" in traj and depth_k <= 4:
        return traj["z4"][:, depth_k - 1, :].float()
    raise ValueError("Trajectories need 'z_steps' [T,15,H] or 'z4' [T,4,H] for the selected depth.")


def build_pack(trajs, depth_k: int, tables: dict, centering: str, device: str, mu_t=None, mu_c=None):
    talker_weights = tables["t_w"]
    codec_weights = tables["c2w_w"]
    talker_means = tables["t_means"]
    codec_means = tables["c2w_means"]

    features, raw_talker, raw_codec = [], [], []
    sum_talker, sum_codec, slices = [], [], []
    offset = 0
    for traj in trajs:
        codes = traj["codes"].to(device=device, dtype=torch.long)
        hidden = traj["past_hidden"].to(device=device, dtype=torch.float32)
        length = codes.shape[0]
        indices = torch.arange(16, device=device).unsqueeze(0).expand(length, -1)
        talker_embeds = talker_weights[indices, codes].float()
        codec_embeds = codec_weights[indices, codes].float()

        talker_prefix = talker_embeds[:, : depth_k + 1, :].sum(dim=1)
        codec_prefix = codec_embeds[:, : depth_k + 1, :].sum(dim=1)
        target_talker = talker_embeds[:, depth_k + 1 :, :].sum(dim=1)
        target_codec = codec_embeds[:, depth_k + 1 :, :].sum(dim=1)

        if depth_k == 0:
            feat = torch.cat([hidden, talker_prefix, codec_prefix], dim=-1)
        else:
            z_k = depth_feature(traj, depth_k).to(device=device)
            e_k = talker_embeds[:, depth_k, :]
            feat = torch.cat([hidden, z_k, e_k, talker_prefix, codec_prefix], dim=-1)

        features.append(feat.cpu())
        raw_talker.append(target_talker.cpu())
        raw_codec.append(target_codec.cpu())
        sum_talker.append(talker_prefix.cpu())
        sum_codec.append(codec_prefix.cpu())
        slices.append((offset, offset + length))
        offset += length

    raw_talker = torch.cat(raw_talker, dim=0)
    raw_codec = torch.cat(raw_codec, dim=0)
    if mu_t is None or mu_c is None:
        if centering == "tab":
            mu_t = talker_means[depth_k + 1 :].float().sum(dim=0).cpu()
            mu_c = codec_means[depth_k + 1 :].float().sum(dim=0).cpu()
        else:
            mu_t = raw_talker.mean(dim=0)
            mu_c = raw_codec.mean(dim=0)
    return {
        "X": torch.cat(features, dim=0),
        "Y_t": raw_talker - mu_t,
        "Y_c": raw_codec - mu_c,
        "mu_t": mu_t,
        "mu_c": mu_c,
        "sum_t": sum_talker,
        "sum_c": sum_codec,
        "slices": slices,
    }


def prepare_utterance(traj, config, tokenizer, thinker_embed, talker, device):
    for key in ("user_text", "assistant_text"):
        if key not in traj:
            raise ValueError(f"Trajectory is missing '{key}' for talker input construction.")
    inputs = build_talker_inputs_from_text(
        config,
        tokenizer,
        thinker_embed,
        talker,
        traj["user_text"],
        traj["assistant_text"],
        speaker=traj.get("speaker", "ethan"),
        device=device,
    )
    length = traj["codes"].shape[0]
    trailing = inputs["trailing_text_hidden"][0]
    pad = inputs["tts_pad_embed"][0, 0]
    index = torch.arange(length, device=device)
    if trailing.shape[0] > 0:
        next_text = torch.where(
            (index < trailing.shape[0]).unsqueeze(1),
            trailing[index.clamp(max=trailing.shape[0] - 1)],
            pad.unsqueeze(0),
        )
    else:
        next_text = pad.unsqueeze(0).expand(length, -1)
    return {
        "prefill": inputs["inputs_embeds"],
        "talker_ids": inputs["talker_input_ids"],
        "next_text": next_text,
        "prefix_len": inputs["inputs_embeds"].shape[1],
    }


def run_talker(talker, prepared, sum_prefix, mu_t, delta, suppress_mask):
    length = delta.shape[0]
    prefix_len = prepared["prefix_len"]
    next_text = prepared["next_text"][:length]
    audio_input = (sum_prefix[:length] + mu_t + delta + next_text).unsqueeze(0).to(torch.bfloat16)
    embeds = torch.cat([prepared["prefill"], audio_input], dim=1)
    talker_ids = torch.cat(
        [prepared["talker_ids"], torch.zeros((1, length), device=delta.device, dtype=torch.long)],
        dim=1,
    )
    attention_mask = torch.ones((1, prefix_len + length), device=delta.device, dtype=torch.long)
    talker.rope_deltas = None
    out = talker(
        inputs_embeds=embeds,
        talker_input_ids=talker_ids,
        attention_mask=attention_mask,
        use_cache=False,
        output_hidden_states=True,
    )
    logits = out.logits[0, prefix_len : prefix_len + length, :].float()
    logits = logits.masked_fill(suppress_mask.unsqueeze(0), -1e4)
    hidden = out.hidden_states[0][-1][0, prefix_len : prefix_len + length, :].float()
    return logits, hidden


def evaluate_talker(bridge, talker, pack, prepared, val_indices, y_scale, suppress_mask, device):
    bridge.eval()
    values = []
    with torch.no_grad():
        for utt in val_indices:
            start, end = pack["slices"][utt]
            features = pack["X"][start:end].to(device)
            target = pack["Y_t"][start:end].to(device)
            sum_prefix = pack["sum_t"][utt].to(device)
            ref_logits, ref_hidden = run_talker(
                talker, prepared[utt], sum_prefix, pack["mu_t"].to(device), target, suppress_mask
            )
            prediction = bridge(features)
            residual = bridge.residual(features)
            logits, hidden = run_talker(
                talker, prepared[utt], sum_prefix, pack["mu_t"].to(device), prediction, suppress_mask
            )
            _, parts = talker_distillation_loss(
                logits, ref_logits, hidden, ref_hidden, residual, y_scale
            )
            values.append(parts["kl"])
    return sum(values) / max(len(values), 1)


def train_talker(
    bridge,
    talker,
    pack,
    prepared,
    train_indices,
    val_indices,
    y_scale,
    suppress_mask,
    args,
    device,
    val_pack=None,
    val_prepared=None,
):
    trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr_talker, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs_talker, 1))
    best_kl = float("inf")
    best_state = {key: value.detach().cpu().clone() for key, value in bridge.state_dict().items()}

    for epoch in range(args.epochs_talker):
        bridge.train()
        order = list(train_indices)
        random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for step, utt in enumerate(order):
            start, end = pack["slices"][utt]
            features = pack["X"][start:end].to(device)
            target = pack["Y_t"][start:end].to(device)
            sum_prefix = pack["sum_t"][utt].to(device)
            mu_t = pack["mu_t"].to(device)
            with torch.no_grad():
                ref_logits, ref_hidden = run_talker(
                    talker, prepared[utt], sum_prefix, mu_t, target, suppress_mask
                )
            prediction = bridge(features)
            residual = bridge.residual(features)
            logits, hidden = run_talker(
                talker, prepared[utt], sum_prefix, mu_t, prediction, suppress_mask
            )
            loss, parts = talker_distillation_loss(
                logits, ref_logits, hidden, ref_hidden, residual, y_scale
            )
            (loss / args.grad_accum).backward()
            running += parts["kl"]
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 10 == 0:
                print(f"  talker epoch {epoch + 1} step {step + 1}/{len(order)} kl={running / (step + 1):.4f}")
        scheduler.step()
        if val_pack is not None and val_indices:
            val_kl = evaluate_talker(
                bridge,
                talker,
                val_pack,
                val_prepared,
                val_indices,
                y_scale,
                suppress_mask,
                device,
            )
        else:
            val_kl = running / max(len(order), 1)
        print(f"[Talker] epoch {epoch + 1}: val_kl={val_kl:.4f}")
        if val_kl < best_kl:
            best_kl = val_kl
            best_state = {key: value.detach().cpu().clone() for key, value in bridge.state_dict().items()}

    bridge.load_state_dict(best_state)
    return {"best_val_kl": best_kl}


def evaluate_codec(bridge, code2wav, pack, val_indices, mel_fn, mu_c, device):
    bridge.eval()
    values = []
    with torch.no_grad():
        for utt in val_indices:
            start, end = pack["slices"][utt]
            features = pack["X"][start:end].to(device)
            target = pack["Y_c"][start:end].to(device)
            sum_prefix = pack["sum_c"][utt].to(device)
            true_hidden = ((sum_prefix + mu_c + target) / 16.0).unsqueeze(0).to(torch.bfloat16)
            _, _, _, ref_wav = code2wav_forward_with_features(code2wav, true_hidden)
            prediction = bridge(features)
            pred_hidden = ((sum_prefix + mu_c + prediction) / 16.0).unsqueeze(0).to(torch.bfloat16)
            _, _, _, pred_wav = code2wav_forward_with_features(code2wav, pred_hidden)
            mel, _ = mel_fn(pred_wav, ref_wav)
            values.append(float(mel))
    return sum(values) / max(len(values), 1)


def train_codec(
    bridge,
    code2wav,
    pack,
    train_indices,
    val_indices,
    mu_c,
    args,
    device,
    val_pack=None,
):
    mel_fn = MultiScaleMelLoss(device=device)
    trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr_codec, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs_codec, 1))
    best_mel = float("inf")
    best_state = {key: value.detach().cpu().clone() for key, value in bridge.state_dict().items()}

    for epoch in range(args.epochs_codec):
        bridge.train()
        order = list(train_indices)
        random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for step, utt in enumerate(order):
            start, end = pack["slices"][utt]
            features = pack["X"][start:end].to(device)
            target = pack["Y_c"][start:end].to(device)
            sum_prefix = pack["sum_c"][utt].to(device)
            with torch.no_grad():
                true_hidden = ((sum_prefix + mu_c + target) / 16.0).unsqueeze(0).to(torch.bfloat16)
                _, _, ref_features, ref_wav = code2wav_forward_with_features(code2wav, true_hidden)
            prediction = bridge(features)
            pred_hidden = ((sum_prefix + mu_c + prediction) / 16.0).unsqueeze(0).to(torch.bfloat16)
            _, _, pred_features, pred_wav = code2wav_forward_with_features(code2wav, pred_hidden)
            loss, parts = code2wav_distillation_loss(
                pred_wav, ref_wav, pred_features, ref_features, mel_fn
            )
            (loss / args.grad_accum).backward()
            running += parts["mel"]
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 10 == 0:
                print(f"  codec epoch {epoch + 1} step {step + 1}/{len(order)} mel={running / (step + 1):.4f}")
        scheduler.step()
        if val_pack is not None and val_indices:
            val_mel = evaluate_codec(
                bridge,
                code2wav,
                val_pack,
                val_indices,
                mel_fn,
                val_pack["mu_c"].to(device),
                device,
            )
        else:
            val_mel = running / max(len(order), 1)
        print(f"[Codec] epoch {epoch + 1}: val_mel={val_mel:.4f}")
        if val_mel < best_mel:
            best_mel = val_mel
            best_state = {key: value.detach().cpu().clone() for key, value in bridge.state_dict().items()}

    bridge.load_state_dict(best_state)
    return {"best_val_mel": best_mel}


def main():
    args = parse_args()
    if not 0 <= args.depth_k < 15:
        raise ValueError(
            "--depth-k must be in [0, 14]; full-depth decoding does not require a trained bridge."
        )
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda"

    config = Qwen3OmniMoeConfig.from_pretrained(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    raw = load_submodules_from_safetensors(
        args.model_dir,
        ["talker.", "code2wav.", "thinker.model.embed_tokens.weight"],
    )
    thinker_embed = raw["thinker.model.embed_tokens.weight"].to(device=device, dtype=torch.bfloat16)

    num_experts = int(getattr(config.talker_config.text_config, "num_experts", 128))
    talker_state = pack_moe_experts(strip_prefix(raw, "talker."), num_experts=num_experts)
    talker = Qwen3OmniMoeTalkerForConditionalGeneration(config.talker_config).to(dtype=torch.bfloat16)
    talker.load_state_dict(talker_state, strict=True)
    talker = talker.to(device).eval()
    for parameter in talker.parameters():
        parameter.requires_grad_(False)

    code2wav_state = strip_prefix(raw, "code2wav.")
    code2wav = Qwen3OmniMoeCode2Wav(config.code2wav_config).to(dtype=torch.bfloat16)
    code2wav.load_state_dict(code2wav_state, strict=True)
    code2wav = code2wav.to(device).eval()
    for parameter in code2wav.parameters():
        parameter.requires_grad_(False)
    del raw, talker_state, code2wav_state
    torch.cuda.empty_cache()

    tables = extract_codebook_tables(talker, code2wav, device=device)
    train_trajs, val_trajs = load_trajectories(args.trajectories_pt, depth_k=args.depth_k)
    if not val_trajs:
        train_trajs, val_trajs = split_train_val(train_trajs, args.val_fraction)
    if len(train_trajs) + len(val_trajs) < 2:
        raise ValueError("At least two trajectories are required for a ridge holdout split.")
    train_pack = build_pack(train_trajs, args.depth_k, tables, args.centering, device)
    val_pack = (
        build_pack(
            val_trajs,
            args.depth_k,
            tables,
            args.centering,
            device,
            mu_t=train_pack["mu_t"],
            mu_c=train_pack["mu_c"],
        )
        if val_trajs
        else None
    )

    if len(train_trajs) >= 2:
        fit_count = min(len(train_trajs) - 1, max(1, int(0.9 * len(train_trajs))))
        fit_slices = train_pack["slices"][:fit_count]
        hold_slices = train_pack["slices"][fit_count:]
        fit_rows = torch.cat([torch.arange(start, end) for start, end in fit_slices])
        hold_rows = torch.cat([torch.arange(start, end) for start, end in hold_slices])
        fit_x, fit_yt, fit_yc = train_pack["X"][fit_rows], train_pack["Y_t"][fit_rows], train_pack["Y_c"][fit_rows]
        hold_x, hold_yt, hold_yc = train_pack["X"][hold_rows], train_pack["Y_t"][hold_rows], train_pack["Y_c"][hold_rows]
    else:
        if val_pack is None:
            raise ValueError("A validation trajectory is required when only one training trajectory is provided.")
        fit_x, fit_yt, fit_yc = train_pack["X"], train_pack["Y_t"], train_pack["Y_c"]
        hold_x, hold_yt, hold_yc = val_pack["X"], val_pack["Y_t"], val_pack["Y_c"]
    ridge_t, lam_t = fit_ridge_head(
        fit_x,
        fit_yt,
        hold_x,
        hold_yt,
        device=device,
    )
    ridge_c, lam_c = fit_ridge_head(
        fit_x,
        fit_yc,
        hold_x,
        hold_yc,
        device=device,
    )
    print(f"[Ridge] talker lambda={lam_t:g} | codec lambda={lam_c:g}")

    y_scale_t = float(train_pack["Y_t"].std().item())
    y_scale_c = float(train_pack["Y_c"].std().item())
    talker_bridge = FrozenSkipBridge(
        ridge_t,
        d_bottleneck=args.d_bottleneck_talker,
        y_scale=y_scale_t,
        causal_k=3,
    ).to(device)
    codec_bridge = StatelessFrontierBridge(
        ridge_c,
        d_bottleneck=args.d_bottleneck_c2w,
        y_scale=y_scale_c,
        dropout=0.05,
    ).to(device)

    prepared_train = [
        prepare_utterance(traj, config, tokenizer, thinker_embed, talker, device) for traj in train_trajs
    ]
    prepared_val = [
        prepare_utterance(traj, config, tokenizer, thinker_embed, talker, device) for traj in val_trajs
    ]

    vocab_size = int(config.talker_config.text_config.vocab_size)
    eos_id = int(config.talker_config.codec_eos_token_id)
    suppress_mask = torch.zeros(vocab_size, device=device, dtype=torch.bool)
    suppress_mask[
        torch.tensor(
            [index for index in range(vocab_size - 1024, vocab_size) if index != eos_id],
            device=device,
        )
    ] = True

    val_indices = list(range(len(val_trajs))) if val_pack is not None else []
    talker_log = train_talker(
        talker_bridge,
        talker,
        train_pack,
        prepared_train,
        list(range(len(train_trajs))),
        val_indices,
        y_scale_t,
        suppress_mask,
        args,
        device,
        val_pack=val_pack,
        val_prepared=prepared_val,
    )
    codec_log = train_codec(
        codec_bridge,
        code2wav,
        train_pack,
        list(range(len(train_trajs))),
        val_indices,
        train_pack["mu_c"].to(device),
        args,
        device,
        val_pack=val_pack,
    )

    if val_pack is not None:
        talker_log["val_kl"] = evaluate_talker(
            talker_bridge,
            talker,
            val_pack,
            prepared_val,
            list(range(len(val_trajs))),
            y_scale_t,
            suppress_mask,
            device,
        )
        codec_log["val_mel"] = evaluate_codec(
            codec_bridge,
            code2wav,
            val_pack,
            list(range(len(val_trajs))),
            MultiScaleMelLoss(device=device),
            val_pack["mu_c"].to(device),
            device,
        )

    checkpoint = {
        "format": "dcmd-bridge-v1",
        "depth_k": args.depth_k,
        "causal_k": 3,
        "centering": args.centering,
        "d_bottleneck_talker": args.d_bottleneck_talker,
        "d_bottleneck_c2w": args.d_bottleneck_c2w,
        "y_scale_t": y_scale_t,
        "y_scale_c": y_scale_c,
        "mu_t": train_pack["mu_t"].cpu(),
        "mu_c": train_pack["mu_c"].cpu(),
        "ridge_t": {key: value.cpu() for key, value in ridge_t.linear.state_dict().items()},
        "ridge_c": {key: value.cpu() for key, value in ridge_c.linear.state_dict().items()},
        "theta_t": {key: value.cpu() for key, value in talker_bridge.state_dict().items()},
        "theta_c": {key: value.cpu() for key, value in codec_bridge.state_dict().items()},
    }
    checkpoint_path = os.path.join(args.output_dir, f"bridge_k{args.depth_k}.pt")
    torch.save(checkpoint, checkpoint_path)
    summary = {
        "checkpoint": os.path.basename(checkpoint_path),
        "depth_k": args.depth_k,
        "centering": args.centering,
        "num_train": len(train_trajs),
        "num_val": len(val_trajs),
        "talker": talker_log,
        "codec": codec_log,
    }
    with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[Saved] {checkpoint_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
