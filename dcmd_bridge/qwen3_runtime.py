"""Static-cache CUDA Graph runtime for Qwen3-Omni talker and codec modules."""

import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import safe_open
from transformers import AutoTokenizer, Qwen3OmniMoeConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeCode2Wav,
    Qwen3OmniMoeTalkerForConditionalGeneration,
    apply_rotary_pos_emb,
    repeat_kv,
)

from .modules import (
    FrozenSkipBridge,
    LinearBridgeHead,
    StatelessFrontierBridge,
    wrap_bridge_for_cudagraph,
)


def _as_rope_table(table: torch.Tensor, expected_len: int, name: str) -> torch.Tensor:
    """Normalize a rotary table to [positions, head_dim] across transformers layouts."""
    if table.ndim == 4:
        table = table[0]
    if table.ndim == 3:
        if table.shape[0] in (1, 3):
            table = table[0]
        elif table.shape[1] == 1:
            table = table[:, 0]
    if table.ndim != 2:
        raise ValueError(f"{name} must reduce to a 2D tensor, got shape {tuple(table.shape)}.")
    if table.shape[0] < expected_len:
        raise ValueError(
            f"{name} has {table.shape[0]} positions but {expected_len} are required."
        )
    return table.contiguous()


def _safe_codebook(codes: torch.Tensor, eos_id: int, codebook_size: int = 2048) -> torch.Tensor:
    """Map EOS and out-of-range codes to index zero for static-graph embedding lookups."""
    invalid = (codes < 0) | (codes >= codebook_size) | (codes == eos_id)
    return torch.where(invalid, torch.zeros_like(codes), codes)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_submodules_from_safetensors(model_dir: str, prefixes) -> dict:
    """Load only the parameter groups whose names start with one of the prefixes."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path, "r", encoding="utf-8") as handle:
        weight_map = json.load(handle)["weight_map"]

    shard_to_keys = defaultdict(list)
    for key, shard in weight_map.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                shard_to_keys[shard].append(key)
                break

    tensors = {}
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as handle:
            for key in keys:
                tensors[key] = handle.get_tensor(key)
    return tensors


def strip_prefix(state_dict: dict, prefix: str) -> dict:
    length = len(prefix)
    return {key[length:]: value for key, value in state_dict.items() if key.startswith(prefix)}


def pack_moe_experts(state_dict: dict, num_experts: int = 128) -> dict:
    """Fuse per-expert gate/up/down projections into stacked tensors."""
    packed = {}
    grouped = defaultdict(dict)
    for key, value in state_dict.items():
        marker = ".mlp.experts."
        if marker in key:
            head, rest = key.split(marker, 1)
            parts = rest.split(".")
            if parts[0].isdigit():
                grouped[(head, parts[1])][int(parts[0])] = value
                continue
        packed[key] = value

    for head in sorted({head for head, _ in grouped}):
        gates = [grouped[(head, "gate_proj")][index] for index in range(num_experts)]
        ups = [grouped[(head, "up_proj")][index] for index in range(num_experts)]
        downs = [grouped[(head, "down_proj")][index] for index in range(num_experts)]
        packed[f"{head}.mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat([gate, up], dim=0) for gate, up in zip(gates, ups)],
            dim=0,
        )
        packed[f"{head}.mlp.experts.down_proj"] = torch.stack(downs, dim=0)
    return packed


@triton.jit
def _moe_gate_up_silu_kernel(
    X_ptr, W_ptr, Idx_ptr, Out_ptr,
    N, K_e, H: tl.constexpr, I: tl.constexpr,
    stride_xn, stride_xh,
    stride_we, stride_wm, stride_wk,
    stride_in, stride_ik,
    stride_on, stride_ok, stride_oi,
    BLOCK_I: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid_nk = tl.program_id(0)
    pid_i = tl.program_id(1)
    n = pid_nk // K_e
    k = pid_nk % K_e
    e_id = tl.load(Idx_ptr + n * stride_in + k * stride_ik)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < I
    acc_g = tl.zeros((BLOCK_I,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_I,), dtype=tl.float32)

    w_base = W_ptr + e_id * stride_we
    x_base = X_ptr + n * stride_xn
    for h0 in range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        x_vec = tl.load(x_base + offs_h * stride_xh, mask=mask_h, other=0.0).to(tl.float32)
        wg = tl.load(
            w_base + offs_i[:, None] * stride_wm + offs_h[None, :] * stride_wk,
            mask=mask_i[:, None] & mask_h[None, :],
            other=0.0,
        ).to(tl.float32)
        wu = tl.load(
            w_base + (offs_i[:, None] + I) * stride_wm + offs_h[None, :] * stride_wk,
            mask=mask_i[:, None] & mask_h[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_g += tl.sum(wg * x_vec[None, :], axis=1)
        acc_u += tl.sum(wu * x_vec[None, :], axis=1)

    silu_g = acc_g * tl.sigmoid(acc_g)
    value = (silu_g * acc_u).to(tl.bfloat16)
    tl.store(Out_ptr + n * stride_on + k * stride_ok + offs_i * stride_oi, value, mask=mask_i)


@triton.jit
def _moe_down_sum_kernel(
    Act_ptr, W_ptr, Idx_ptr, Wgt_ptr, Out_ptr,
    N, K_e: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
    stride_an, stride_ak, stride_ai,
    stride_we, stride_wh, stride_wi,
    stride_in, stride_ik,
    stride_wn, stride_wk,
    stride_on, stride_oh,
    BLOCK_H: tl.constexpr, BLOCK_I: tl.constexpr,
):
    n = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for k in range(K_e):
        e_id = tl.load(Idx_ptr + n * stride_in + k * stride_ik)
        rw = tl.load(Wgt_ptr + n * stride_wn + k * stride_wk).to(tl.float32)
        w_base = W_ptr + e_id * stride_we
        a_base = Act_ptr + n * stride_an + k * stride_ak
        sub = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for i0 in range(0, I, BLOCK_I):
            offs_i = i0 + tl.arange(0, BLOCK_I)
            mask_i = offs_i < I
            a_vec = tl.load(a_base + offs_i * stride_ai, mask=mask_i, other=0.0).to(tl.float32)
            wd = tl.load(
                w_base + offs_h[:, None] * stride_wh + offs_i[None, :] * stride_wi,
                mask=mask_h[:, None] & mask_i[None, :],
                other=0.0,
            ).to(tl.float32)
            sub += tl.sum(wd * a_vec[None, :], axis=1)
        acc += sub * rw

    tl.store(Out_ptr + n * stride_on + offs_h * stride_oh, acc.to(tl.bfloat16), mask=mask_h)


def zero_sync_moe_forward(mlp_block, hidden_states: torch.Tensor) -> torch.Tensor:
    """MoE forward with no host-device synchronization on the routing path."""
    batch, seq_len, hidden = hidden_states.shape
    x = hidden_states.reshape(-1, hidden).contiguous()
    num_tokens = x.shape[0]

    shared_out = mlp_block.shared_expert(x)
    shared_out = F.sigmoid(mlp_block.shared_expert_gate(x)) * shared_out

    _, top_k_weights, top_k_index = mlp_block.gate(x)
    top_k = top_k_index.shape[1]

    experts = mlp_block.experts
    intermediate = experts.intermediate_dim
    act = torch.empty((num_tokens, top_k, intermediate), device=x.device, dtype=x.dtype)
    expert_out = torch.empty((num_tokens, hidden), device=x.device, dtype=x.dtype)

    gate_up = experts.gate_up_proj
    down = experts.down_proj
    block_i = 32
    block_h = 64
    _moe_gate_up_silu_kernel[(num_tokens * top_k, triton.cdiv(intermediate, block_i))](
        x, gate_up, top_k_index, act,
        num_tokens, top_k, hidden, intermediate,
        x.stride(0), x.stride(1),
        gate_up.stride(0), gate_up.stride(1), gate_up.stride(2),
        top_k_index.stride(0), top_k_index.stride(1),
        act.stride(0), act.stride(1), act.stride(2),
        BLOCK_I=block_i, BLOCK_H=block_h,
    )
    _moe_down_sum_kernel[(num_tokens, triton.cdiv(hidden, block_h))](
        act, down, top_k_index, top_k_weights, expert_out,
        num_tokens, top_k, hidden, intermediate,
        act.stride(0), act.stride(1), act.stride(2),
        down.stride(0), down.stride(1), down.stride(2),
        top_k_index.stride(0), top_k_index.stride(1),
        top_k_weights.stride(0), top_k_weights.stride(1),
        expert_out.stride(0), expert_out.stride(1),
        BLOCK_H=block_h, BLOCK_I=block_i,
    )
    return (expert_out + shared_out).view(batch, seq_len, hidden)


class StaticCodePredictorRunner:
    """Static-KV runner for the depth transformer used by residual codebooks."""

    def __init__(self, code_predictor, batch_size: int = 1, device: str = "cuda", dtype=torch.bfloat16):
        self.cp = code_predictor
        self.cfg = code_predictor.config
        self.batch_size = int(batch_size)
        self.num_layers = int(self.cfg.num_hidden_layers)
        self.num_heads = int(self.cfg.num_attention_heads)
        self.num_kv_heads = int(self.cfg.num_key_value_heads)
        self.num_rep = self.num_heads // self.num_kv_heads
        self.head_dim = int(
            getattr(
                self.cfg,
                "head_dim",
                self.cfg.hidden_size // self.cfg.num_attention_heads,
            )
        )
        self.max_len = 17
        self.device = device
        self.dtype = dtype

        self.k_cache = torch.zeros(
            (self.num_layers, self.batch_size, self.num_kv_heads, self.max_len, self.head_dim),
            device=device,
            dtype=dtype,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        positions = torch.arange(self.max_len, device=device).unsqueeze(0).expand(self.batch_size, -1)
        dummy = torch.zeros((self.batch_size, self.max_len, self.cfg.hidden_size), device=device, dtype=dtype)
        cos, sin = self.cp.model.rotary_emb(dummy, positions)
        self.cos_all = cos
        self.sin_all = sin
        self.prefill_mask = torch.triu(
            torch.full((1, 1, 2, 2), float("-inf"), device=device, dtype=dtype),
            diagonal=1,
        )

    def _layer_step(self, layer_index: int, x: torch.Tensor, pos_start: int, seq_len: int) -> torch.Tensor:
        layer = self.cp.model.layers[layer_index]
        attn = layer.self_attn
        residual = x
        h = layer.input_layernorm(x)

        batch, length, _ = h.shape
        q = attn.q_norm(attn.q_proj(h).view(batch, length, self.num_heads, self.head_dim)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(batch, length, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = attn.v_proj(h).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos = self.cos_all[:, pos_start : pos_start + length, :]
        sin = self.sin_all[:, pos_start : pos_start + length, :]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        self.k_cache[layer_index, :, :, pos_start : pos_start + length, :].copy_(k)
        self.v_cache[layer_index, :, :, pos_start : pos_start + length, :].copy_(v)

        kv_len = pos_start + length
        k_full = repeat_kv(self.k_cache[layer_index, :, :, :kv_len, :], self.num_rep)
        v_full = repeat_kv(self.v_cache[layer_index, :, :, :kv_len, :], self.num_rep)

        if length > 1:
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=self.prefill_mask)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, length, -1)
        x = residual + attn.o_proj(attn_out)
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        return x

    def forward_k_steps(self, prefill_embeds: torch.Tensor, k_steps: int, return_z_steps: int = 0):
        """Decode k residual codebooks from a two-token depth-transformer prefix."""
        assert k_steps >= 1
        x = prefill_embeds
        for layer_index in range(self.num_layers):
            x = self._layer_step(layer_index, x, pos_start=0, seq_len=2)
        h = self.cp.model.norm(x)
        z_step = h[:, -1:, :]
        token = self.cp.lm_head[0](z_step).argmax(dim=-1)

        embeddings = self.cp.get_input_embeddings()
        codes = [token]
        last_embed = embeddings[0](token)
        embed_sum = last_embed
        z_list = [z_step] if return_z_steps >= 1 else None

        for step in range(1, k_steps):
            x = last_embed
            for layer_index in range(self.num_layers):
                x = self._layer_step(layer_index, x, pos_start=step + 1, seq_len=1)
            z_step = self.cp.model.norm(x)
            token = self.cp.lm_head[step](z_step).argmax(dim=-1)
            codes.append(token)
            last_embed = embeddings[step](token)
            embed_sum = embed_sum + last_embed
            if return_z_steps > step:
                z_list.append(z_step)

        code_tensor = torch.cat(codes, dim=-1)
        z_tensor = torch.cat(z_list, dim=1) if return_z_steps > 0 else z_step
        return code_tensor, embed_sum, z_tensor, last_embed


class StaticTalkerCGRunner:
    """Static-cache full-frame CUDA Graph runner for the talker transformer."""

    def __init__(self, talker, config, batch_size: int = 1, max_seq: int = 384, device: str = "cuda", dtype=torch.bfloat16):
        self.talker = talker
        self.config = config
        self.text_config = config.talker_config.text_config
        self.batch_size = int(batch_size)
        self.num_layers = int(self.text_config.num_hidden_layers)
        self.num_q_heads = int(self.text_config.num_attention_heads)
        self.num_kv_heads = int(self.text_config.num_key_value_heads)
        self.head_dim = int(
            getattr(
                self.text_config,
                "head_dim",
                self.text_config.hidden_size // self.text_config.num_attention_heads,
            )
        )
        self.hidden_size = int(self.text_config.hidden_size)
        self.max_seq = int(max_seq)
        self.device = device
        self.dtype = dtype

        self.eos_id = int(config.talker_config.codec_eos_token_id)
        vocab_size = int(self.text_config.vocab_size)
        suppress_mask = torch.zeros(vocab_size, device=device, dtype=torch.bool)
        suppress_ids = torch.tensor(
            [index for index in range(vocab_size - 1024, vocab_size) if index != self.eos_id],
            device=device,
            dtype=torch.long,
        )
        suppress_mask.scatter_(0, suppress_ids, True)
        self.suppress_mask = suppress_mask

        self.k_cache = torch.zeros(
            (self.num_layers, self.batch_size, self.num_kv_heads, self.max_seq, self.head_dim),
            device=device,
            dtype=dtype,
        )
        self.v_cache = torch.zeros_like(self.k_cache)

        with torch.no_grad():
            positions = torch.arange(self.max_seq, device=device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
            dummy = torch.zeros((1, self.max_seq, self.hidden_size), device=device, dtype=dtype)
            cos, sin = talker.model.rotary_emb(dummy, positions)
            self.cos_table = _as_rope_table(cos, self.max_seq, "cos_table")
            self.sin_table = _as_rope_table(sin, self.max_seq, "sin_table")

        self.static_embed = torch.zeros((self.batch_size, 1, self.hidden_size), device=device, dtype=dtype)
        self.static_kv_pos = torch.zeros((1,), device=device, dtype=torch.long)
        self.static_rope_pos = torch.zeros((self.batch_size, 1), device=device, dtype=torch.long)
        self.static_attn_mask = torch.full(
            (self.batch_size, 1, 1, self.max_seq),
            -1e4,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def prefill_from_inputs(self, inputs: dict):
        """Populate the static cache from the text/codec prefix."""
        self.k_cache.zero_()
        self.v_cache.zero_()
        cache = DynamicCache()
        self.talker.rope_deltas = None
        talker_ids = inputs.get("talker_input_ids", inputs.get("input_ids"))
        out = self.talker(
            inputs_embeds=inputs["inputs_embeds"],
            talker_input_ids=talker_ids,
            attention_mask=inputs["attention_mask"],
            cache=cache,
            use_cache=True,
            output_hidden_states=True,
        )
        prefix_len = inputs["inputs_embeds"].shape[1]
        assert prefix_len < self.max_seq - 16, f"Prefix length {prefix_len} exceeds the static cache budget"
        for layer_index in range(self.num_layers):
            layer_cache = out.cache.layers[layer_index]
            keys = layer_cache.keys
            values = layer_cache.values
            if keys.shape[0] == 1 and self.batch_size > 1:
                keys = keys.expand(self.batch_size, -1, -1, -1)
                values = values.expand(self.batch_size, -1, -1, -1)
            self.k_cache[layer_index, :, :, :prefix_len, :].copy_(keys)
            self.v_cache[layer_index, :, :, :prefix_len, :].copy_(values)

        logits = out.logits[:, -1, :].clone()
        logits.masked_fill_(self.suppress_mask.unsqueeze(0), -1e4)
        self.last_prefill_logits = logits
        codebook_zero = logits.argmax(dim=-1, keepdim=True)
        past_hidden = out.hidden_states[0][-1][:, -1:, :].contiguous()
        rope_deltas = self.talker.rope_deltas.to(device=self.device, dtype=torch.long)
        if codebook_zero.shape[0] == 1 and self.batch_size > 1:
            codebook_zero = codebook_zero.expand(self.batch_size, -1).contiguous()
            past_hidden = past_hidden.expand(self.batch_size, -1, -1).contiguous()
            rope_deltas = rope_deltas.expand(self.batch_size, -1).contiguous()

        first_embed = self.talker.get_input_embeddings()(_safe_codebook(codebook_zero, self.eos_id))
        trailing = inputs.get("trailing_text_hidden")
        pad = inputs.get("tts_pad_embed")
        if trailing is not None and trailing.shape[1] > 0:
            next_text = trailing[:, :1, :]
        elif pad is not None:
            next_text = pad[:, :1, :] if pad.dim() == 3 else pad.view(1, 1, -1)
        else:
            next_text = None
        if next_text is not None:
            first_embed = first_embed + next_text.to(first_embed.dtype)

        self.static_embed.copy_(first_embed)
        self.static_kv_pos.fill_(prefix_len)
        self.static_rope_pos.copy_(rope_deltas + prefix_len)
        self.static_attn_mask.fill_(-1e4)
        self.static_attn_mask[:, :, :, : prefix_len + 1].zero_()
        return codebook_zero, past_hidden, prefix_len, rope_deltas

    def talker_decode_step(self, x_embed, kv_pos, rope_pos, attn_mask):
        cos = self.cos_table[rope_pos]
        sin = self.sin_table[rope_pos]
        hidden = x_embed
        for layer_index, layer in enumerate(self.talker.model.layers):
            residual = hidden
            h = layer.input_layernorm(hidden)
            attn = layer.self_attn
            q = attn.q_norm(attn.q_proj(h).view(self.batch_size, 1, self.num_q_heads, self.head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(h).view(self.batch_size, 1, self.num_kv_heads, self.head_dim)).transpose(1, 2)
            v = attn.v_proj(h).view(self.batch_size, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
            self.k_cache[layer_index].index_copy_(2, kv_pos, k)
            self.v_cache[layer_index].index_copy_(2, kv_pos, v)
            attn_out = F.scaled_dot_product_attention(
                q,
                self.k_cache[layer_index],
                self.v_cache[layer_index],
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=False,
                enable_gqa=True,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(
                self.batch_size,
                1,
                self.num_q_heads * self.head_dim,
            )
            hidden = residual + attn.o_proj(attn_out)
            residual = hidden
            h = layer.post_attention_layernorm(hidden)
            hidden = residual + zero_sync_moe_forward(layer.mlp, h)
        last_hidden = self.talker.model.norm(hidden)
        logits = self.talker.codec_head(last_hidden)[:, 0, :]
        masked_logits = logits.masked_fill(self.suppress_mask.unsqueeze(0), -1e4)
        codebook_zero = masked_logits.argmax(dim=-1, keepdim=True)
        return codebook_zero, last_hidden, masked_logits

    @torch.no_grad()
    def capture_talker_step_graph(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.talker_decode_step(
                    self.static_embed,
                    self.static_kv_pos,
                    self.static_rope_pos,
                    self.static_attn_mask,
                )
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self.talker_decode_step(
                self.static_embed,
                self.static_kv_pos,
                self.static_rope_pos,
                self.static_attn_mask,
            )
        torch.cuda.synchronize()
        return graph, out

    @torch.no_grad()
    def capture_unified_frame_graph(
        self,
        code_runner,
        tables,
        depth_k: int,
        talker_head=None,
        codec_head=None,
        means=None,
    ):
        """Capture one graph that emits a complete frame: codebook zero through all residuals."""
        codec_weights = tables["c2w_w"]
        talker_head_bf = (
            wrap_bridge_for_cudagraph(talker_head, dtype=self.dtype, batch_size=self.batch_size, device=self.device)
            if talker_head is not None
            else None
        )
        codec_head_bf = (
            wrap_bridge_for_cudagraph(codec_head, dtype=self.dtype, batch_size=self.batch_size, device=self.device)
            if codec_head is not None
            else None
        )

        if means is not None:
            mu_t = means["mu_t"].to(device=self.device, dtype=self.dtype)
            mu_c = means["mu_c"].to(device=self.device, dtype=self.dtype)
        elif depth_k < 15:
            mu_t = tables["t_means"][depth_k + 1 :].float().sum(dim=0).to(device=self.device, dtype=self.dtype)
            mu_c = tables["c2w_means"][depth_k + 1 :].float().sum(dim=0).to(device=self.device, dtype=self.dtype)
        else:
            mu_t = None
            mu_c = None
        embedding = self.talker.get_input_embeddings()

        def unified_step():
            codebook_zero, past_hidden, _ = self.talker_decode_step(
                self.static_embed,
                self.static_kv_pos,
                self.static_rope_pos,
                self.static_attn_mask,
            )
            # EOS and invalid codes are mapped to index zero inside the static graph.
            # Callers must stop generation when the returned codebook equals eos_id.
            safe_cb0 = _safe_codebook(codebook_zero, self.eos_id)
            codebook_zero_embed = embedding(safe_cb0)
            codec_sum = codec_weights[0][safe_cb0[:, 0]]
            if depth_k == 15:
                prefix = torch.cat((past_hidden, codebook_zero_embed), dim=1)
                codes, residual_sum, _, _ = code_runner.forward_k_steps(prefix, k_steps=15, return_z_steps=0)
                talker_total = codebook_zero_embed[:, 0, :] + residual_sum[:, 0, :]
                safe_codes = _safe_codebook(codes, self.eos_id)
                for index in range(1, 16):
                    codec_sum = codec_sum + codec_weights[index][safe_codes[:, index - 1]]
                codec_frame = codec_sum * (1.0 / 16.0)
            elif depth_k == 0:
                talker_sum = codebook_zero_embed[:, 0, :]
                features = torch.cat([past_hidden[:, 0, :], talker_sum, codec_sum], dim=-1)
                talker_total = talker_sum + mu_t + (talker_head_bf(features) if talker_head_bf is not None else 0.0)
                codec_total = codec_sum + mu_c + (codec_head_bf(features) if codec_head_bf is not None else 0.0)
                codec_frame = codec_total * (1.0 / 16.0)
            else:
                prefix = torch.cat((past_hidden, codebook_zero_embed), dim=1)
                codes, residual_sum, z_last, last_embed = code_runner.forward_k_steps(
                    prefix,
                    k_steps=depth_k,
                    return_z_steps=0,
                )
                talker_sum = codebook_zero_embed[:, 0, :] + residual_sum[:, 0, :]
                safe_codes = _safe_codebook(codes, self.eos_id)
                for index in range(1, depth_k + 1):
                    codec_sum = codec_sum + codec_weights[index][safe_codes[:, index - 1]]
                features = torch.cat(
                    [past_hidden[:, 0, :], z_last[:, 0, :], last_embed[:, 0, :], talker_sum, codec_sum],
                    dim=-1,
                )
                talker_total = talker_sum + mu_t
                if talker_head_bf is not None:
                    talker_total = talker_total + talker_head_bf(features)
                codec_total = codec_sum + mu_c
                if codec_head_bf is not None:
                    codec_total = codec_total + codec_head_bf(features)
                codec_frame = codec_total * (1.0 / 16.0)
            return codebook_zero, talker_total, codec_frame

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                unified_step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = unified_step()
        torch.cuda.synchronize()
        keep_refs = {
            "talker_head": talker_head_bf,
            "codec_head": codec_head_bf,
            "mu_t": mu_t,
            "mu_c": mu_c,
        }
        return graph, out, keep_refs


@torch.no_grad()
def verify_step_parity(runner: "StaticTalkerCGRunner", atol: float = 1e-3, rtol: float = 1e-2) -> dict:
    """Compare one eager talker step with the captured static graph."""
    graph, graph_out = runner.capture_talker_step_graph()
    k_backup = runner.k_cache.clone()
    v_backup = runner.v_cache.clone()

    eager_cb0, eager_hidden, eager_logits = runner.talker_decode_step(
        runner.static_embed,
        runner.static_kv_pos,
        runner.static_rope_pos,
        runner.static_attn_mask,
    )
    runner.k_cache.copy_(k_backup)
    runner.v_cache.copy_(v_backup)
    graph.replay()
    graph_cb0, graph_hidden, graph_logits = graph_out

    hidden_diff = float((graph_hidden.float() - eager_hidden.float()).abs().max())
    logits_diff = float((graph_logits.float() - eager_logits.float()).abs().max())
    return {
        "cb0_match": bool(torch.equal(graph_cb0, eager_cb0)),
        "hidden_shape": list(graph_hidden.shape),
        "logits_shape": list(graph_logits.shape),
        "hidden_finite": bool(torch.isfinite(graph_hidden).all()),
        "logits_finite": bool(torch.isfinite(graph_logits).all()),
        "hidden_allclose": bool(
            torch.allclose(graph_hidden.float(), eager_hidden.float(), atol=atol, rtol=rtol)
        ),
        "logits_allclose": bool(
            torch.allclose(graph_logits.float(), eager_logits.float(), atol=atol, rtol=rtol)
        ),
        "hidden_max_abs_diff": hidden_diff,
        "logits_max_abs_diff": logits_diff,
    }


@torch.no_grad()
def build_talker_inputs_from_text(
    config,
    tokenizer,
    thinker_embed_weight,
    talker,
    user_text: str,
    assistant_text: str,
    speaker: str = "ethan",
    device: str = "cuda",
):
    """Assemble the talker prefix, trailing text states, and attention mask."""
    prefix_text = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"
    full_text = prefix_text + f"{assistant_text}<|im_end|>"
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    sequence = torch.tensor([full_ids], dtype=torch.long, device=device)
    thinker_embed = F.embedding(sequence, thinker_embed_weight)

    im_start_id = config.im_start_token_id
    assistant_id = config.assistant_token_id
    assistant_start = None
    for index in range(len(prefix_ids) - 1):
        if prefix_ids[index] == im_start_id and prefix_ids[index + 1] == assistant_id:
            assistant_start = index
    assert assistant_start is not None

    talker_user_embeds = talker.text_projection(thinker_embed[:, :assistant_start]).to(talker.dtype)
    talker_user_ids = sequence[:, :assistant_start]

    special = torch.tensor(
        [[config.tts_bos_token_id, config.tts_eos_token_id, config.tts_pad_token_id]],
        dtype=torch.long,
        device=device,
    )
    tts_bos_embed, tts_eos_embed, tts_pad_embed = (
        talker.text_projection(F.embedding(special, thinker_embed_weight)).to(talker.dtype).chunk(3, dim=1)
    )

    speaker_id = config.talker_config.speaker_id[speaker.lower()]
    assistant_hidden = talker.text_projection(thinker_embed[:, assistant_start:]).to(talker.dtype)
    assistant_text_hidden = torch.cat(
        (
            assistant_hidden[:, :3],
            tts_pad_embed.expand(1, 4, -1),
            tts_bos_embed.expand(1, -1, -1),
            assistant_hidden[:, 3:4],
        ),
        dim=1,
    )
    codec_special = torch.tensor(
        [
            [
                config.talker_config.codec_nothink_id,
                config.talker_config.codec_think_bos_id,
                config.talker_config.codec_think_eos_id,
                speaker_id,
                config.talker_config.codec_pad_id,
                config.talker_config.codec_bos_id,
            ]
        ],
        device=device,
        dtype=torch.long,
    )
    codec_special_embeds = talker.get_input_embeddings()(codec_special).to(talker.dtype)
    hidden_size = int(
        getattr(
            talker.config.text_config,
            "hidden_size",
            talker.get_input_embeddings().embedding_dim,
        )
    )
    assistant_codec_hidden = torch.cat(
        (torch.zeros((1, 3, hidden_size), device=device, dtype=talker.dtype), codec_special_embeds),
        dim=1,
    )
    assistant_part = assistant_text_hidden + assistant_codec_hidden
    talker_input_embed = torch.cat((talker_user_embeds, assistant_part), dim=1)
    talker_input_id = torch.cat(
        (talker_user_ids, torch.zeros((1, assistant_part.shape[1]), device=device, dtype=torch.long)),
        dim=1,
    )
    trailing_text_hidden = torch.cat((assistant_hidden[:, 4:], tts_eos_embed), dim=1)
    attention_mask = torch.ones((1, talker_input_embed.shape[1]), device=device, dtype=torch.long)
    return {
        "inputs_embeds": talker_input_embed,
        "trailing_text_hidden": trailing_text_hidden,
        "tts_pad_embed": tts_pad_embed,
        "talker_input_ids": talker_input_id,
        "attention_mask": attention_mask,
    }


@torch.no_grad()
def extract_codebook_tables(talker, code2wav, device: str = "cuda") -> dict:
    """Collect per-depth codec and talker embedding tables with their means."""
    codec_weights = code2wav.code_embedding.weight.detach().to(device=device, dtype=torch.bfloat16).view(16, 2048, -1)
    codec_means = codec_weights.float().mean(dim=1).to(torch.bfloat16)
    talker_tables = [
        talker.get_input_embeddings().weight[:2048].detach().to(device=device, dtype=torch.bfloat16)
    ]
    for embedding in talker.code_predictor.get_input_embeddings():
        talker_tables.append(embedding.weight[:2048].detach().to(device=device, dtype=torch.bfloat16))
    talker_weights = torch.stack(talker_tables, dim=0)
    talker_means = talker_weights.float().mean(dim=1).to(torch.bfloat16)
    return {
        "c2w_w": codec_weights,
        "c2w_means": codec_means,
        "t_w": talker_weights,
        "t_means": talker_means,
    }


@torch.no_grad()
def decode_code2wav_from_hidden(code2wav, hidden_seq: torch.Tensor) -> torch.Tensor:
    """Decode a sequence of codec hidden states into a waveform."""
    h = code2wav.pre_transformer(inputs_embeds=hidden_seq).last_hidden_state
    h = h.permute(0, 2, 1)
    for blocks in code2wav.upsample:
        for block in blocks:
            h = block(h)
    wav = h
    for block in code2wav.decoder:
        wav = block(wav)
    return wav.clamp(min=-1, max=1)


@torch.no_grad()
def decode_code2wav_chunked(
    code2wav,
    hidden_seq: torch.Tensor,
    chunk_size: int = 300,
    left_context_size: int = 25,
) -> np.ndarray:
    """Decode arbitrarily long codec hidden sequences into a 1D float32 waveform."""
    total_frames = int(hidden_seq.shape[1])
    if total_frames <= chunk_size:
        return decode_code2wav_from_hidden(code2wav, hidden_seq)[0, 0].float().cpu().numpy()
    upsample_factor = int(getattr(code2wav, "total_upsample", 1920))
    wav_chunks = []
    start_idx = 0
    while start_idx < total_frames:
        end_idx = min(start_idx + chunk_size, total_frames)
        ctx_size = min(left_context_size, start_idx)
        slice_hid = hidden_seq[:, start_idx - ctx_size : end_idx, :]
        chunk_wav = decode_code2wav_from_hidden(code2wav, slice_hid)[0, 0].float().cpu().numpy()
        if ctx_size > 0:
            chunk_wav = chunk_wav[ctx_size * upsample_factor :]
        wav_chunks.append(chunk_wav)
        start_idx = end_idx
    return np.concatenate(wav_chunks, axis=0)


def load_qwen3_models(model_dir: str, device: str):
    """Load Qwen3-Omni config, tokenizer, thinker embedding, talker, and code2wav."""
    config = Qwen3OmniMoeConfig.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    raw = load_submodules_from_safetensors(
        model_dir,
        ["talker.", "code2wav.", "thinker.model.embed_tokens.weight"],
    )
    thinker_embed = raw["thinker.model.embed_tokens.weight"].to(device=device, dtype=torch.bfloat16)

    num_experts = int(getattr(config.talker_config.text_config, "num_experts", 128))
    talker_state = pack_moe_experts(strip_prefix(raw, "talker."), num_experts=num_experts)
    talker = Qwen3OmniMoeTalkerForConditionalGeneration(config.talker_config).to(dtype=torch.bfloat16)
    talker.load_state_dict(talker_state, strict=True)
    talker = talker.to(device).eval()

    code2wav_state = strip_prefix(raw, "code2wav.")
    code2wav = Qwen3OmniMoeCode2Wav(config.code2wav_config).to(dtype=torch.bfloat16)
    code2wav.load_state_dict(code2wav_state, strict=True)
    code2wav = code2wav.to(device).eval()
    del raw, talker_state, code2wav_state
    torch.cuda.empty_cache()
    return config, tokenizer, thinker_embed, talker, code2wav


def _check_state_dict(name: str, state):
    if not isinstance(state, dict) or not state:
        raise TypeError(f"{name} must be a non-empty state dict.")
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must map strings to tensors.")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"{name}.{key} contains non-finite values.")


def validate_bridge_checkpoint(payload, expected_depth=None):
    """Validate a dcmd-bridge-v1 checkpoint payload loaded with weights_only=True."""
    if not isinstance(payload, dict):
        raise TypeError("Bridge checkpoint must be a dict.")
    if "causal_k" in payload:
        causal_k = payload["causal_k"]
        if not isinstance(causal_k, int) or isinstance(causal_k, bool) or causal_k < 1:
            raise ValueError("causal_k must be a positive integer.")
    required = {
        "format",
        "depth_k",
        "centering",
        "d_bottleneck_talker",
        "d_bottleneck_c2w",
        "y_scale_t",
        "y_scale_c",
        "mu_t",
        "mu_c",
        "ridge_t",
        "ridge_c",
        "theta_t",
        "theta_c",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"Bridge checkpoint is missing fields: {missing}.")
    if payload["format"] != "dcmd-bridge-v1":
        raise ValueError("Unsupported bridge checkpoint format.")
    depth_k = int(payload["depth_k"])
    if not 0 <= depth_k < 15:
        raise ValueError("Bridge checkpoints are only defined for 0 <= depth_k < 15.")
    if expected_depth is not None and depth_k != int(expected_depth):
        raise ValueError(f"Checkpoint depth {depth_k} does not match --depth-k {expected_depth}.")
    if payload["centering"] not in ("tab", "emp"):
        raise ValueError("Bridge checkpoint has an unknown centering mode.")
    for key in ("d_bottleneck_talker", "d_bottleneck_c2w"):
        if not isinstance(payload[key], int) or payload[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("y_scale_t", "y_scale_c"):
        value = float(payload[key])
        if not torch.isfinite(torch.tensor(value)) or value < 0:
            raise ValueError(f"{key} must be a finite non-negative scalar.")
    for key in ("mu_t", "mu_c"):
        value = payload[key]
        if not isinstance(value, torch.Tensor) or value.ndim != 1 or not value.is_floating_point():
            raise TypeError(f"{key} must be a 1D floating-point tensor.")
        if not torch.isfinite(value).all():
            raise ValueError(f"{key} contains non-finite values.")
    for ridge_key, theta_key in (("ridge_t", "theta_t"), ("ridge_c", "theta_c")):
        ridge = payload[ridge_key]
        theta = payload[theta_key]
        _check_state_dict(ridge_key, ridge)
        _check_state_dict(theta_key, theta)
        for key in ("weight", "bias"):
            if key not in ridge:
                raise ValueError(f"{ridge_key} is missing '{key}'.")
        if ridge["weight"].ndim != 2 or ridge["bias"].ndim != 1:
            raise ValueError(f"{ridge_key} weight/bias must be 2D/1D.")
        if ridge["weight"].shape[0] != ridge["bias"].shape[0]:
            raise ValueError(f"{ridge_key} weight and bias output sizes differ.")
        for key in ("skip.weight", "skip.bias"):
            if key not in theta:
                raise ValueError(f"{theta_key} is missing '{key}'.")
        if theta["skip.weight"].shape != ridge["weight"].shape:
            raise ValueError(f"{theta_key}.skip.weight does not match {ridge_key}.weight.")
        if theta["skip.bias"].shape != ridge["bias"].shape:
            raise ValueError(f"{theta_key}.skip.bias does not match {ridge_key}.bias.")
        mu = payload["mu_t"] if ridge_key == "ridge_t" else payload["mu_c"]
        if mu.shape[0] != ridge["bias"].shape[0]:
            raise ValueError(f"{ridge_key} output size does not match its mean vector.")
    return payload


def load_bridge_checkpoint(path: str, device: str, expected_depth=None):
    """Load a validated dcmd-bridge-v1 checkpoint onto device."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    validate_bridge_checkpoint(payload, expected_depth=expected_depth)
    ridge_t = LinearBridgeHead.from_parameters(
        payload["ridge_t"]["weight"],
        payload["ridge_t"]["bias"],
    )
    ridge_c = LinearBridgeHead.from_parameters(
        payload["ridge_c"]["weight"],
        payload["ridge_c"]["bias"],
    )
    talker_bridge = FrozenSkipBridge(
        ridge_t,
        d_bottleneck=int(payload["d_bottleneck_talker"]),
        y_scale=float(payload["y_scale_t"]),
        causal_k=int(payload.get("causal_k", 3)),
    )
    try:
        talker_bridge.load_state_dict(payload["theta_t"])
    except RuntimeError as exc:
        raise ValueError("theta_t does not match the talker bridge architecture.") from exc
    codec_bridge = StatelessFrontierBridge(
        ridge_c,
        d_bottleneck=int(payload["d_bottleneck_c2w"]),
        y_scale=float(payload["y_scale_c"]),
    )
    try:
        codec_bridge.load_state_dict(payload["theta_c"])
    except RuntimeError as exc:
        raise ValueError("theta_c does not match the codec bridge architecture.") from exc
    means = {"mu_t": payload["mu_t"], "mu_c": payload["mu_c"]}
    depth_k = int(payload["depth_k"])
    return talker_bridge.to(device).eval(), codec_bridge.to(device).eval(), means, depth_k


def sample_talker_codebook_zero(
    logits_1d: torch.Tensor,
    suppress_mask: torch.Tensor,
    seen_ids: set[int],
    temperature: float,
    top_k: int,
    repetition_penalty: float,
    rng_gen: torch.Generator,
) -> torch.Tensor:
    """Sample one codebook-0 token using repetition penalty, top-k, and temperature."""
    scores = logits_1d.float().clone()
    if repetition_penalty != 1.0 and seen_ids:
        idx_tensor = torch.tensor(list(seen_ids), device=scores.device, dtype=torch.long)
        selected = scores.index_select(0, idx_tensor)
        penalized = torch.where(
            selected < 0.0,
            selected * repetition_penalty,
            selected / repetition_penalty,
        )
        scores.index_copy_(0, idx_tensor, penalized)
    scores.masked_fill_(suppress_mask, -float("inf"))
    if temperature > 0.0 and temperature != 1.0:
        scores = scores / temperature
    if top_k > 0 and top_k < scores.numel():
        top_vals, top_idx = torch.topk(scores, top_k)
        probs = F.softmax(top_vals, dim=-1)
        picked = torch.multinomial(probs, num_samples=1, generator=rng_gen)
        token = top_idx.gather(0, picked)
    else:
        probs = F.softmax(scores, dim=-1)
        token = torch.multinomial(probs, num_samples=1, generator=rng_gen)
    return token.view(1, 1)


@torch.no_grad()
def generate_speech_waveform(
    config,
    tokenizer,
    thinker_embed,
    talker,
    code2wav,
    tables: dict,
    user_text: str,
    assistant_text: str,
    speaker: str = "ethan",
    depth_k: int = 4,
    talker_bridge=None,
    codec_bridge=None,
    means=None,
    max_frames: int = 240,
    max_seq: int = 384,
    do_sample: bool = True,
    temperature: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.05,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Run closed-loop Qwen3-Omni speech synthesis with optional DCMD-Bridge heads."""
    if not 0 <= depth_k <= 15:
        raise ValueError(f"depth_k must be in [0, 15], got {depth_k}.")
    inputs = build_talker_inputs_from_text(
        config,
        tokenizer,
        thinker_embed,
        talker,
        user_text,
        assistant_text,
        speaker=speaker,
        device=device,
    )
    runner = StaticTalkerCGRunner(talker, config, batch_size=1, max_seq=max_seq, device=device)
    code_runner = StaticCodePredictorRunner(talker.code_predictor, batch_size=1, device=device)
    _, past_hidden, prefix_len, rope_deltas = runner.prefill_from_inputs(inputs)
    if prefix_len + 2 > max_seq:
        raise ValueError(f"max_seq={max_seq} is too small for prefix length {prefix_len}.")
    step_limit = min(int(max_frames), max_seq - int(prefix_len) - 1)
    step_graph, step_out = runner.capture_talker_step_graph()

    if means is not None:
        mu_t = means["mu_t"].to(device=device, dtype=torch.float32)
        mu_c = means["mu_c"].to(device=device, dtype=torch.float32)
    elif depth_k < 15:
        mu_t = tables["t_means"][depth_k + 1 :].float().sum(dim=0)
        mu_c = tables["c2w_means"][depth_k + 1 :].float().sum(dim=0)
    else:
        mu_t, mu_c = None, None

    talker_buf = None
    if talker_bridge is not None and hasattr(talker_bridge, "init_stream_buf"):
        talker_buf = talker_bridge.init_stream_buf(1, device=device, dtype=torch.float32)

    rng_gen = None
    if do_sample:
        rng_gen = torch.Generator(device=device)
        rng_gen.manual_seed(int(seed))

    seen_ids: set[int] = set()
    logits0 = runner.last_prefill_logits[0]
    if do_sample:
        cb0 = sample_talker_codebook_zero(
            logits0, runner.suppress_mask, seen_ids, temperature, top_k, repetition_penalty, rng_gen
        )
    else:
        masked0 = logits0.float().masked_fill(runner.suppress_mask, -float("inf"))
        cb0 = torch.argmax(masked0, dim=-1).view(1, 1)

    eos_id = runner.eos_id
    embedding = talker.get_input_embeddings()
    codec_weights = tables["c2w_w"]
    trailing = inputs["trailing_text_hidden"]
    tts_pad = inputs["tts_pad_embed"]
    if tts_pad.dim() == 2:
        tts_pad = tts_pad.unsqueeze(1)

    cb0_seq = []
    codec_frames = []
    ended_eos = False

    for step in range(step_limit):
        cb0_val = int(cb0.item())
        if cb0_val == eos_id:
            ended_eos = True
            break
        seen_ids.add(cb0_val)
        cb0_seq.append(cb0_val)
        safe_cb0 = _safe_codebook(cb0, eos_id)
        cb0_embed = embedding(safe_cb0)
        sum_c = codec_weights[0][safe_cb0[0, 0]].unsqueeze(0).float()

        if depth_k == 15:
            prefix_cp = torch.cat((past_hidden, cb0_embed), dim=1)
            res_codes, res_sum, _, _ = code_runner.forward_k_steps(prefix_cp, k_steps=15, return_z_steps=0)
            talker_total = (cb0_embed + res_sum)[0].float()
            safe_res = _safe_codebook(res_codes, eos_id)
            for q_idx in range(1, 16):
                sum_c = sum_c + codec_weights[q_idx][safe_res[0, q_idx - 1]].unsqueeze(0).float()
            codec_frame = (sum_c / 16.0).to(torch.bfloat16)[0]
        elif depth_k == 0:
            sum_t = cb0_embed[0].float()
            feat = torch.cat([past_hidden[0].float(), sum_t, sum_c], dim=-1)
            if talker_bridge is not None:
                delta_t = talker_bridge.forward_step(feat, talker_buf) if talker_buf is not None else talker_bridge(feat)
            else:
                delta_t = 0.0
            delta_c = codec_bridge(feat) if codec_bridge is not None else 0.0
            talker_total = sum_t + mu_t + delta_t
            codec_frame = ((sum_c + mu_c + delta_c) / 16.0).to(torch.bfloat16)[0]
        else:
            prefix_cp = torch.cat((past_hidden, cb0_embed), dim=1)
            res_codes, res_sum, z_last, last_embed = code_runner.forward_k_steps(
                prefix_cp, k_steps=depth_k, return_z_steps=0
            )
            sum_t = (cb0_embed + res_sum)[0].float()
            safe_res = _safe_codebook(res_codes, eos_id)
            for q_idx in range(1, depth_k + 1):
                sum_c = sum_c + codec_weights[q_idx][safe_res[0, q_idx - 1]].unsqueeze(0).float()
            feat = torch.cat(
                [past_hidden[0].float(), z_last[0].float(), last_embed[0].float(), sum_t, sum_c],
                dim=-1,
            )
            if talker_bridge is not None:
                delta_t = talker_bridge.forward_step(feat, talker_buf) if talker_buf is not None else talker_bridge(feat)
            else:
                delta_t = 0.0
            delta_c = codec_bridge(feat) if codec_bridge is not None else 0.0
            talker_total = sum_t + mu_t + delta_t
            codec_frame = ((sum_c + mu_c + delta_c) / 16.0).to(torch.bfloat16)[0]

        codec_frames.append(codec_frame)
        next_tok = trailing[:, step : step + 1, :] if step < trailing.shape[1] else tts_pad[:, :1, :]
        cur_pos = int(prefix_len) + step
        runner.static_embed.copy_(talker_total.to(torch.bfloat16).unsqueeze(0) + next_tok)
        runner.static_kv_pos.fill_(cur_pos)
        runner.static_rope_pos.copy_(rope_deltas + cur_pos)
        runner.static_attn_mask[:, :, :, cur_pos].zero_()
        step_graph.replay()
        past_hidden = step_out[1].clone()
        if do_sample:
            cb0 = sample_talker_codebook_zero(
                step_out[2][0],
                runner.suppress_mask,
                seen_ids,
                temperature,
                top_k,
                repetition_penalty,
                rng_gen,
            )
        else:
            masked = step_out[2][0].float().masked_fill(runner.suppress_mask, -float("inf"))
            cb0 = torch.argmax(masked, dim=-1).view(1, 1)

    if codec_frames:
        hidden_seq = torch.stack(codec_frames, dim=0).unsqueeze(0)
        wav = decode_code2wav_chunked(code2wav, hidden_seq)
    else:
        wav = np.zeros(2400, dtype=np.float32)

    del step_graph, step_out, code_runner, runner
    torch.cuda.empty_cache()
    return {
        "wav": wav,
        "sample_rate": 24000,
        "num_frames": len(cb0_seq),
        "duration_sec": round(len(wav) / 24000.0, 3),
        "ended_eos": ended_eos,
        "cb0_tokens": cb0_seq,
    }
