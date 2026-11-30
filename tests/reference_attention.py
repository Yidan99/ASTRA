"""Independent dense attention and spatial matching equations."""

import math

import torch

import torch.nn.functional as F


def positional(coords, dim):
    pieces = []
    for axis, width in [(0, dim // 2), (1, dim - dim // 2)]:
        n = width // 2
        angles = [
            coords[:, axis] * math.pi * math.exp(-j * math.log(10000.0) / max(n, 1))
            for j in range(n)
        ]
        values = [a.sin() for a in angles] + [a.cos() for a in angles]
        if len(values) < width:
            values.append(coords.new_zeros(len(coords)))
        pieces.append(torch.stack(values, 1))
    return torch.cat(pieces, 1)


def dense_reference(m, x, context, target_mask, source_mask):
    qmap, kmap, vmap = m.q_proj(x), m.k_proj(context), m.v_proj(context)
    batch, channels, height, width = x.shape
    result = []
    for b in range(batch):
        ti = torch.where(target_mask[b, 0].flatten() > 0.5)[0]
        si = torch.where(source_mask[b, 0].flatten() > 0.5)[0]
        update = torch.zeros_like(x[b].flatten(1))
        if len(ti) and len(si):
            coords = []
            for indices in [ti, si]:
                yy, xx = (
                    indices.div(width, rounding_mode="floor").float(),
                    (indices % width).float(),
                )
                yy = yy / (height - 1) * 2 - 1 if height > 1 else yy
                xx = xx / (width - 1) * 2 - 1 if width > 1 else xx
                coords.append(torch.stack([yy, xx], 1))
            q = qmap[b].flatten(1)[:, ti].T
            k = kmap[b].flatten(1)[:, si].T
            v = vmap[b].flatten(1)[:, si].T
            if m.pos_mode == "abs":
                q = q + positional(coords[0], channels)
                k = k + positional(coords[1], channels)
            heads = []
            for h in range(m.num_heads):
                sl = slice(h * m.head_dim, (h + 1) * m.head_dim)
                qh = q[:, sl] / q[:, sl].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                kh = k[:, sl] / k[:, sl].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                scores = (qh @ kh.T) * torch.exp(
                    torch.minimum(m.logit_scale[h], m._logit_scale_max)
                )
                if m.pos_mode == "cpb":
                    delta = coords[0][:, None, :] - coords[1][None, :, :]
                    features = torch.cat(
                        [delta, delta.sign() * delta.abs().log1p()], -1
                    )
                    scores = scores + m.cpb_mlp(features)[..., h] * m._cpb_scale
                heads.append(scores.softmax(-1) @ v[:, sl])
            update[:, ti] = torch.cat(heads, -1).T
        result.append((x[b].flatten(1) + update).reshape_as(x[b]))
    return m.proj_out(torch.stack(result))


def matching_reference(mask, f1, f3):
    # A spatial correspondence must choose a source pixel inside the image.
    batch, regions, height, width = mask.shape
    kh = max(1, height // 3)
    kw = max(1, width // 3)
    kh -= int(kh % 2 == 0)
    kw -= int(kw % 2 == 0)
    a, b = F.normalize(f1, dim=1), F.normalize(f3, dim=1)
    out = torch.zeros_like(mask)
    for n in range(batch):
        for y in range(height):
            for x in range(width):
                positions = [
                    (yy, xx)
                    for yy in range(max(0, y - kh // 2), min(height, y + kh // 2 + 1))
                    for xx in range(max(0, x - kw // 2), min(width, x + kw // 2 + 1))
                ]
                score = torch.stack(
                    [(a[n, :, yy, xx] * b[n, :, y, x]).sum() for yy, xx in positions]
                )
                yy, xx = positions[int(score.argmax())]
                out[n, :, y, x] = mask[n, :, yy, xx]
    return out
