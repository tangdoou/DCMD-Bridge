"""Bridge heads for frozen-backbone codec residual prediction."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearBridgeHead(nn.Module):
    """Linear anchor with folded input standardization."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, x_mean: torch.Tensor, x_std: torch.Tensor):
        super().__init__()
        w_eff = weight / x_std.unsqueeze(1)
        b_eff = bias - (x_mean / x_std) @ weight
        self.linear = nn.Linear(weight.shape[0], weight.shape[1])
        with torch.no_grad():
            self.linear.weight.copy_(w_eff.t())
            self.linear.bias.copy_(b_eff)

    @classmethod
    def from_parameters(cls, weight: torch.Tensor, bias: torch.Tensor) -> "LinearBridgeHead":
        head = cls.__new__(cls)
        nn.Module.__init__(head)
        head.linear = nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            head.linear.weight.copy_(weight)
            head.linear.bias.copy_(bias)
        return head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def fit_ridge_head(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    device: str | torch.device | None = None,
    lambdas: tuple[float, ...] = (1e1, 3e1, 1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5),
):
    """Solve a closed-form ridge regression and select the penalty on held-out data."""
    if device is None:
        device = x_train.device
    x_train = x_train.to(device=device, dtype=torch.float32)
    y_train = y_train.to(device=device, dtype=torch.float32)
    x_val = x_val.to(device=device, dtype=torch.float32)
    y_val = y_val.to(device=device, dtype=torch.float32)

    x_mean = x_train.mean(dim=0)
    x_std = x_train.std(dim=0).clamp_min(1e-5)
    x_train_n = (x_train - x_mean) / x_std
    x_val_n = (x_val - x_mean) / x_std
    y_mean = y_train.mean(dim=0)
    y_centered = y_train - y_mean

    dim = x_train_n.shape[1]
    xtx = x_train_n.t() @ x_train_n
    xty = x_train_n.t() @ y_centered
    eye = torch.eye(dim, device=device, dtype=torch.float32)

    best_mse = float("inf")
    best_lambda = None
    for lam in lambdas:
        weight = torch.linalg.solve(xtx + lam * eye, xty)
        pred = x_val_n @ weight + y_mean
        mse = F.mse_loss(pred, y_val).item()
        if mse < best_mse:
            best_mse = mse
            best_lambda = lam

    x_all = torch.cat([x_train, x_val], dim=0)
    y_all = torch.cat([y_train, y_val], dim=0)
    x_mean = x_all.mean(dim=0)
    x_std = x_all.std(dim=0).clamp_min(1e-5)
    x_all_n = (x_all - x_mean) / x_std
    y_mean = y_all.mean(dim=0)
    weight = torch.linalg.solve(x_all_n.t() @ x_all_n + best_lambda * eye, x_all_n.t() @ (y_all - y_mean))
    head = LinearBridgeHead(weight, y_mean, x_mean, x_std).to(device)
    return head, best_lambda


class FrozenSkipBridge(nn.Module):
    """Frozen linear anchor plus a zero-initialized causal bottleneck residual."""

    def __init__(
        self,
        ridge_head: LinearBridgeHead,
        d_bottleneck: int = 256,
        y_scale: float = 1.0,
        causal_k: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        d_in = ridge_head.linear.in_features
        d_out = ridge_head.linear.out_features
        self.d_in = d_in
        self.d_out = d_out
        self.d_bottleneck = int(d_bottleneck)
        self.y_scale = float(y_scale)
        self.causal_k = int(causal_k)

        self.skip = copy.deepcopy(ridge_head.linear)
        for param in self.skip.parameters():
            param.requires_grad_(False)

        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, self.d_bottleneck)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        if self.causal_k > 1:
            self.conv = nn.Conv1d(
                self.d_bottleneck,
                self.d_bottleneck,
                kernel_size=self.causal_k,
                groups=self.d_bottleneck,
            )
            with torch.no_grad():
                self.conv.weight.zero_()
                self.conv.weight[:, 0, -1] = 1.0
                self.conv.bias.zero_()
        else:
            self.conv = None
        self.norm2 = nn.LayerNorm(self.d_bottleneck)
        self.fc2 = nn.Linear(self.d_bottleneck, self.d_bottleneck)
        self.fc_out = nn.Linear(self.d_bottleneck, d_out)
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def _trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm(x)))
        h = self.drop(h)
        if self.conv is not None:
            h = h.transpose(1, 2)
            h = F.pad(h, (self.causal_k - 1, 0))
            h = F.conv1d(h, self.conv.weight, self.conv.bias, groups=self.d_bottleneck)
            h = h.transpose(1, 2)
        h = h + self.act(self.fc2(self.norm2(h)))
        return h

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            return self.residual(x.unsqueeze(0))[0]
        return self.fc_out(self._trunk(x)) * self.y_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            return self.forward(x.unsqueeze(0))[0]
        return self.skip(x) + self.residual(x)

    def init_stream_buf(self, batch_size: int, device: str | torch.device, dtype: torch.dtype):
        if self.causal_k <= 1:
            return None
        return torch.zeros((batch_size, self.d_bottleneck, self.causal_k), device=device, dtype=dtype)

    def forward_step(self, x_t: torch.Tensor, conv_buf: torch.Tensor | None = None) -> torch.Tensor:
        if x_t.dim() == 3:
            x_t = x_t[:, 0, :]
        h = self.act(self.fc1(self.norm(x_t)))
        if self.conv is not None:
            assert conv_buf is not None
            for j in range(self.causal_k - 1):
                conv_buf[:, :, j].copy_(conv_buf[:, :, j + 1])
            conv_buf[:, :, -1].copy_(h)
            weight = self.conv.weight[:, 0, :].unsqueeze(0)
            h = (conv_buf * weight).sum(dim=-1) + self.conv.bias
        h = h + self.act(self.fc2(self.norm2(h)))
        return self.skip(x_t) + self.fc_out(h) * self.y_scale


class StatelessFrontierBridge(nn.Module):
    """Stateless residual bridge for single-step waveform decoding."""

    def __init__(self, ridge_head: LinearBridgeHead, d_bottleneck: int = 512, y_scale: float = 1.0, dropout: float = 0.0):
        super().__init__()
        linear = ridge_head.linear if hasattr(ridge_head, "linear") else ridge_head
        d_in = linear.in_features
        d_out = linear.out_features

        self.skip = nn.Linear(d_in, d_out)
        with torch.no_grad():
            self.skip.weight.copy_(linear.weight.float())
            self.skip.bias.copy_(linear.bias.float())
        for param in self.skip.parameters():
            param.requires_grad_(False)

        self.in_norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_bottleneck)
        self.norm1 = nn.LayerNorm(d_bottleneck)
        self.fc2 = nn.Linear(d_bottleneck, d_bottleneck)
        self.norm2 = nn.LayerNorm(d_bottleneck)
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_bottleneck, d_out)
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)
        self.res_scale = nn.Parameter(torch.tensor(float(y_scale), dtype=torch.float32))

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.fc1(self.in_norm(x))))
        h = h + self.drop(F.silu(self.norm2(self.fc2(h))))
        return self.res_scale * self.fc_out(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.residual(x)


@torch.no_grad()
def wrap_bridge_for_cudagraph(
    bridge: nn.Module,
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 1,
    device: str | torch.device | None = None,
) -> nn.Module:
    """Clone a bridge into a pure-dtype module with static streaming state."""
    if device is None:
        device = next(bridge.parameters()).device

    class _GraphBridge(nn.Module):
        def __init__(self, source: nn.Module):
            super().__init__()
            self.inner = copy.deepcopy(source).to(device=device, dtype=dtype).eval()
            for param in self.inner.parameters():
                param.requires_grad_(False)
            self._buf = None
            if hasattr(self.inner, "init_stream_buf"):
                self._buf = self.inner.init_stream_buf(batch_size, device, dtype)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self._buf is not None:
                return self.inner.forward_step(x, self._buf)
            return self.inner(x)

    return _GraphBridge(bridge)
