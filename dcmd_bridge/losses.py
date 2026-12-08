"""Distillation losses for frozen talker and waveform-decoder consumers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mel_fb(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 40.0,
    f_max: float = 12000.0,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Build a Slaney-style triangular mel filter bank."""

    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        up = (fft_freqs - left) / max(center - left, 1e-6)
        down = (right - fft_freqs) / max(right - center, 1e-6)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    enorm = 2.0 / np.maximum(hz_points[2 : n_mels + 2] - hz_points[:n_mels], 1e-6)
    fb *= enorm[:, None]
    return torch.from_numpy(fb).to(device=device, dtype=torch.float32)


class MultiScaleMelLoss(nn.Module):
    """Multi-resolution log-mel distance with a high-frequency energy term."""

    def __init__(
        self,
        sample_rate: int = 24000,
        configs: tuple[tuple[int, int], ...] = ((256, 40), (512, 64), (1024, 80), (2048, 128)),
        device: str | torch.device = "cuda",
    ):
        super().__init__()
        self.configs = configs
        for n_fft, n_mels in configs:
            self.register_buffer(
                f"_fb_{n_fft}",
                build_mel_fb(sample_rate, n_fft, n_mels, device=device),
                persistent=False,
            )
            self.register_buffer(
                f"_win_{n_fft}",
                torch.hann_window(n_fft, device=device, dtype=torch.float32),
                persistent=False,
            )
        freqs = np.linspace(0.0, sample_rate / 2.0, 1024 // 2 + 1)
        self.register_buffer(
            "_hf_mask",
            torch.from_numpy((freqs >= 4000.0).astype(np.float32)).to(device=device),
            persistent=False,
        )

    def forward(self, pred_wav: torch.Tensor, ref_wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = min(pred_wav.shape[-1], ref_wav.shape[-1])
        pred = pred_wav[..., :length].float().reshape(-1, length)
        ref = ref_wav[..., :length].float().reshape(-1, length)
        max_fft = max(n_fft for n_fft, _ in self.configs)
        if length < max_fft:
            pred = F.pad(pred, (0, max_fft - length))
            ref = F.pad(ref, (0, max_fft - length))

        mel_loss = pred.new_zeros(())
        hf_loss = pred.new_zeros(())
        for n_fft, _ in self.configs:
            hop = n_fft // 4
            window = getattr(self, f"_win_{n_fft}")
            pred_mag = torch.stft(pred, n_fft, hop_length=hop, window=window, return_complex=True).abs()
            ref_mag = torch.stft(ref, n_fft, hop_length=hop, window=window, return_complex=True).abs()
            pred_mel = torch.matmul(getattr(self, f"_fb_{n_fft}"), pred_mag)
            ref_mel = torch.matmul(getattr(self, f"_fb_{n_fft}"), ref_mag)
            spectral = torch.norm(ref_mel - pred_mel, p="fro") / (torch.norm(ref_mel, p="fro") + 1e-6)
            log_l1 = (torch.log(ref_mel.clamp_min(1e-5)) - torch.log(pred_mel.clamp_min(1e-5))).abs().mean()
            mel_loss = mel_loss + spectral + log_l1
            if n_fft == 1024:
                pred_energy = (pred_mag.pow(2) * self._hf_mask[None, :, None]).mean(dim=(1, 2)).clamp_min(1e-8)
                ref_energy = (ref_mag.pow(2) * self._hf_mask[None, :, None]).mean(dim=(1, 2)).clamp_min(1e-8)
                hf_loss = (torch.log(pred_energy) - torch.log(ref_energy)).abs().mean()
        return mel_loss / len(self.configs), hf_loss


def mr_stft_loss(
    pred_wav: torch.Tensor,
    ref_wav: torch.Tensor,
    fft_sizes: tuple[int, ...] = (256, 512, 1024, 2048),
) -> torch.Tensor:
    """Multi-resolution spectral convergence and log-magnitude L1 loss."""
    length = min(pred_wav.shape[-1], ref_wav.shape[-1])
    pred = pred_wav[..., :length].float().reshape(-1, length)
    ref = ref_wav[..., :length].float().reshape(-1, length)
    loss = pred.new_zeros(())
    for n_fft in fft_sizes:
        hop = n_fft // 4
        window = torch.hann_window(n_fft, device=pred.device)
        pred_mag = torch.stft(pred, n_fft, hop_length=hop, window=window, return_complex=True).abs()
        ref_mag = torch.stft(ref, n_fft, hop_length=hop, window=window, return_complex=True).abs()
        spectral = torch.norm(ref_mag - pred_mag, p="fro") / (torch.norm(ref_mag, p="fro") + 1e-6)
        log_l1 = (torch.log(ref_mag.clamp_min(1e-5)) - torch.log(pred_mag.clamp_min(1e-5))).abs().mean()
        loss = loss + spectral + log_l1
    return loss / len(fft_sizes)


def code2wav_forward_with_features(code2wav: nn.Module, hidden_seq: torch.Tensor):
    """Run the frozen waveform decoder and return intermediate feature maps."""
    pre = code2wav.pre_transformer(inputs_embeds=hidden_seq).last_hidden_state
    h = pre.permute(0, 2, 1)
    for blocks in code2wav.upsample:
        for block in blocks:
            h = block(h)
    upsampled = h
    features = []
    wav = h
    for index, block in enumerate(code2wav.decoder):
        wav = block(wav)
        if index in (1, 2, 3, 4):
            features.append(wav)
    return pre, upsampled, features, wav.clamp(min=-1.0, max=1.0)


def decoder_feature_matching(pred_features, ref_features) -> torch.Tensor:
    """Scale-normalized L1 distance between decoder feature pyramids."""
    loss = pred_features[0].new_zeros(())
    for pred, ref in zip(pred_features, ref_features):
        pred = pred.float()
        ref = ref.float().detach()
        loss = loss + F.l1_loss(pred, ref) / ref.abs().mean().clamp_min(1e-3)
    return loss / len(pred_features)


def code2wav_distillation_loss(
    pred_wav: torch.Tensor,
    ref_wav: torch.Tensor,
    pred_features,
    ref_features,
    mel_fn: MultiScaleMelLoss,
    w_stft: float = 0.5,
    w_feature: float = 0.45,
    w_hf: float = 0.15,
):
    """Combined waveform reconstruction objective for the codec bridge."""
    mel_loss, hf_loss = mel_fn(pred_wav, ref_wav)
    stft_loss = mr_stft_loss(pred_wav, ref_wav)
    feature_loss = decoder_feature_matching(pred_features, ref_features)
    total = mel_loss + w_stft * stft_loss + w_feature * feature_loss + w_hf * hf_loss
    parts = {
        "mel": float(mel_loss.detach()),
        "stft": float(stft_loss.detach()),
        "feature": float(feature_loss.detach()),
        "hf": float(hf_loss.detach()),
    }
    return total, parts


def talker_distillation_loss(
    pred_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    pred_hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    residual: torch.Tensor,
    y_scale: float,
    hidden_weight: float = 0.25,
    trust_weight: float = 0.02,
):
    """KL, normalized hidden-state MSE, and trust-region penalty for the talker bridge."""
    ref_logits = torch.where(torch.isinf(ref_logits), torch.full_like(ref_logits, -1e4), ref_logits)
    p_ref = F.softmax(ref_logits.float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
    log_p_pred = F.log_softmax(pred_logits.float(), dim=-1)
    kl_per_frame = (p_ref * (log_p_ref - log_p_pred)).sum(dim=-1)
    kl = kl_per_frame.mean()

    hidden_mse = F.mse_loss(pred_hidden.float(), ref_hidden.float())
    hidden_mse = hidden_mse / (ref_hidden.float().var().detach() + 1e-6)
    trust = residual.float().pow(2).mean() / (float(y_scale) ** 2 + 1e-8)
    total = kl + hidden_weight * hidden_mse + trust_weight * trust
    return total, {"kl": float(kl.detach()), "hidden_mse": float(hidden_mse.detach())}
