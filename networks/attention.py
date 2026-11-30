"""Indexed attention kernels."""

import torch
from torch import nn
from torch.nn import functional as F


def streaming_attention(
    q,
    k,
    v,
    coords_q,
    coords_k,
    q_chunk,
    k_chunk,
    dropout_p=0.0,
    training=False,
    bias_fn=None,
):
    """Exact online softmax with FP32 accumulators and genuine attention dropout.

    Q already includes its learned per-head cosine temperature. No extra sqrt(d).
    Empty keys produce zero; partially filled query tiles never introduce zeros
    into the running maximum of negative logits.
    """
    if k.shape[1] == 0:
        return q.new_zeros(q.shape[0], q.shape[1], v.shape[-1]).to(v.dtype)
    outputs = []
    for qs in range(0, q.shape[1], q_chunk):
        qe = min(qs + q_chunk, q.shape[1])
        qt = q[:, qs:qe].float()
        maximum = torch.full(qt.shape[:2], -float("inf"), device=q.device)
        denominator = torch.zeros_like(maximum)
        accumulator = torch.zeros(
            *qt.shape[:2], v.shape[-1], device=v.device, dtype=torch.float32
        )
        for ks in range(0, k.shape[1], k_chunk):
            ke = min(ks + k_chunk, k.shape[1])
            scores = qt @ k[:, ks:ke].float().transpose(1, 2)
            if bias_fn is not None:
                scores = (
                    scores
                    + bias_fn(coords_q[qs:qe], coords_k[ks:ke]).permute(2, 0, 1).float()
                )
            updated = torch.maximum(maximum, scores.amax(-1))
            rescale = torch.exp(maximum - updated)
            weights = torch.exp(scores - updated.unsqueeze(-1))
            denominator = denominator * rescale + weights.sum(-1)
            dropped = F.dropout(weights, p=dropout_p, training=training)
            accumulator = (
                accumulator * rescale.unsqueeze(-1) + dropped @ v[:, ks:ke].float()
            )
            maximum = updated
        outputs.append(
            (
                accumulator
                / denominator.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)
            ).to(v.dtype)
        )
    return (
        torch.cat(outputs, dim=1)
        if outputs
        else v.new_zeros(v.shape[0], 0, v.shape[-1])
    )


def tiled_sdpa(q, k, v, q_chunk, dropout_p=0.0, training=False):
    """Four-dimensional SDPA dispatches the memory-efficient CUDA backward.

    Query tiling limits math-backend workspace; each tile sees every context key.
    Keep head and batch axes distinct (3D SDPA silently uses the math backend).
    """
    if not k.shape[1]:
        return v.new_zeros(q.shape[0], q.shape[1], v.shape[-1])
    output = []
    for offset in range(0, q.shape[1], q_chunk):
        qt = q[:, offset : offset + q_chunk].unsqueeze(0).float()
        result = F.scaled_dot_product_attention(
            qt,
            k.unsqueeze(0).float(),
            v.unsqueeze(0).float(),
            dropout_p=dropout_p if training else 0.0,
            is_causal=False,
            scale=1.0,
        )
        output.append(result.squeeze(0).to(v.dtype))
    return torch.cat(output, 1) if output else v.new_zeros(q.shape[0], 0, v.shape[-1])
