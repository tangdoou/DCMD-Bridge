"""Spectral diagnostics for consumer Jacobians and feature subspaces."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def effective_rank(matrix: torch.Tensor, center: bool = False) -> float:
    """Roy-Vetterli effective rank from the spectral entropy of a Jacobian sample."""
    mat = matrix.detach().float()
    if mat.dim() == 1:
        mat = mat.unsqueeze(0)
    if center:
        mat = mat - mat.mean(dim=0, keepdim=True)
    gram = (mat.t() @ mat) / max(mat.shape[0], 1)
    gram = 0.5 * (gram + gram.t())
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    trace = eigenvalues.sum()
    if float(trace) <= 0.0:
        return 0.0
    probs = eigenvalues / trace
    entropy = -(probs.clamp_min(1e-12) * torch.log(probs.clamp_min(1e-12))).sum()
    return float(torch.exp(entropy))


def grassmann_overlap(basis_a: torch.Tensor, basis_b: torch.Tensor, rank: int) -> float:
    """Mean squared cosine overlap between the leading rank-r subspaces."""
    rank = int(min(rank, basis_a.shape[0], basis_b.shape[0]))
    if rank <= 0:
        return 0.0
    qa = torch.linalg.qr(basis_a[:rank].float().t()).Q.t()
    qb = torch.linalg.qr(basis_b[:rank].float().t()).Q.t()
    return float((qa @ qb.t()).pow(2).sum() / rank)


def categorical_fisher_probe(
    logits_fn,
    inputs: torch.Tensor,
    n_probes: int = 16,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Estimate the Fisher information matrix with exact Rademacher vector-Jacobian products.

    Each probe draws ``r ~ Rademacher`` and forms ``g = J^T (r * sqrt(p))`` for the
    categorical log-likelihood. The second moment of ``g`` equals the Fisher matrix.
    """
    grads = []
    for _ in range(int(n_probes)):
        probe_input = inputs.detach().clone().requires_grad_(True)
        logits = logits_fn(probe_input).float()
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp().detach()
        sign = torch.randint(
            0,
            2,
            log_probs.shape,
            device=log_probs.device,
            generator=generator,
        ).float() * 2.0 - 1.0
        direction = sign * torch.sqrt(probs + 1e-12)
        (grad,) = torch.autograd.grad((log_probs * direction).sum(), probe_input)
        grads.append(grad.detach())
    return torch.stack(grads, dim=0)
