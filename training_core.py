"""Small shared training primitives with explicit update and output semantics."""

import torch
from torch import nn
from experiment_utils import segmentation_outputs


class TensorOutputs(nn.Module):
    """Keep non-tensor timing dictionaries out of DataParallel.gather."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, contour):
        final, initial = segmentation_outputs(self.model(images, contour))
        # The region model exposes its initial logits at quarter resolution.
        # Resize logits before argmax so auxiliary metrics share target coordinates.
        if initial is not None and initial.shape[-2:] != final.shape[-2:]:
            initial = torch.nn.functional.interpolate(
                initial, size=final.shape[-2:], mode="bilinear", align_corners=False
            )
        return (final, initial) if initial is not None else (final,)


def finish_update(model, optimizer, valid_pixels, clip_norm=12.0):
    """Normalize the complete accumulation window, including its final tail."""
    if valid_pixels <= 0:
        raise ValueError("Optimizer window has no supervised pixels")
    for param in model.parameters():
        if param.grad is not None:
            param.grad.div_(valid_pixels)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), clip_norm, error_if_nonfinite=True
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(norm)
