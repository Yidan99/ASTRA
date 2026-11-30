import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .DeepLabV3 import DeepLabV3
from .CBAM import CBAM
import cupy as cp
import cupyx.scipy.ndimage as ndi
from torch.utils import dlpack
import time


##################################### mask decomponent #####################################
def visualize_submasks(submasks, title_prefix="Submask"):
    """Display detached region masks for optional interactive debugging."""
    import matplotlib.pyplot as plt

    num_submasks = len(submasks)
    plt.figure(figsize=(15, 3))
    for i, submask in enumerate(submasks):
        plt.subplot(1, num_submasks, i + 1)
        submask_np = submask.detach().cpu().numpy()
        plt.imshow(submask_np, cmap="gray")
        plt.title(f"{title_prefix} {i + 1}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def gpu_connected_components_cupy(mask, threshold=0.5):
    """Label connected foreground components using CuPy and DLPack."""

    binary_mask = ((mask > threshold).float()).detach() + mask - mask.detach()

    cp_mask = cp.fromDlpack(dlpack.to_dlpack(binary_mask))
    cp_labels, num_features = ndi.label(cp_mask)

    labels = torch.utils.dlpack.from_dlpack(cp_labels.toDlpack())
    return labels


def connected_components_decompose(mask, num_submasks=5, threshold=0.5):
    """Keep the largest connected regions and zero-pad to the requested budget."""
    H, W = mask.shape
    labels = gpu_connected_components_cupy(mask, threshold)
    all_labels, counts = torch.unique(labels, return_counts=True)

    valid_mask = all_labels != 0
    valid_labels = all_labels[valid_mask]
    valid_counts = counts[valid_mask]

    sorted_indices = torch.argsort(valid_counts, descending=True)
    valid_labels = valid_labels[sorted_indices]

    submasks = []
    for i in range(num_submasks):
        if i < valid_labels.numel():
            label_val = valid_labels[i]
            submask = torch.where(labels == label_val, mask, torch.zeros_like(mask))
        else:
            submask = torch.zeros_like(mask)

        submasks.append(submask)
    return submasks


def split_large_submask(submask, felzenswalb_img, threshold=0.5):
    """Bisect a candidate using whole contour segments; preserve mask values.

    Segment area determines greedy balancing. Equal-area segments use their
    first raster position, so arbitrary contour label IDs cannot change groups.
    """
    active = submask > threshold
    labels, inverse, counts = torch.unique(
        felzenswalb_img[active], return_inverse=True, return_counts=True
    )
    if labels.numel() < 2:
        return [submask]
    first = torch.full_like(counts, inverse.numel())
    first.scatter_reduce_(
        0, inverse, torch.arange(inverse.numel(), device=inverse.device), reduce="amin"
    )
    sizes, positions = counts.tolist(), first.tolist()
    order = sorted(range(len(sizes)), key=lambda i: (-sizes[i], positions[i]))
    groups, areas = [[], []], [0, 0]
    for i in order:
        group = 0 if areas[0] <= areas[1] else 1
        groups[group].append(i)
        areas[group] += sizes[i]
    assignment = torch.zeros_like(counts)
    assignment[groups[1]] = 1
    result = []
    for group in range(2):
        membership = torch.zeros_like(active)
        membership[active] = assignment[inverse] == group
        result.append(torch.where(membership, submask, torch.zeros_like(submask)))
    return result


def merge_small_masks(submasks, image_area, threshold=0.5):
    """Merge nonempty regions smaller than image_area / 200 into nearby regions."""
    device = submasks[0].device
    min_area_threshold = image_area / 200.0

    def compute_centroid(mask):
        coords = torch.nonzero(mask > threshold)
        if coords.numel() == 0:
            return None
        return coords.float().mean(dim=0)  # (y, x)

    nonempty = []
    small_idxs = []
    large_idxs = []
    centroids = []

    for i, m in enumerate(submasks):
        area = (m > threshold).sum().item()
        if area == 0:
            continue
        if area < min_area_threshold:
            small_idxs.append(i)
        else:
            large_idxs.append(i)
        centroids.append((i, compute_centroid(m)))
        nonempty.append(i)

    idx2centroid = {i: c for i, c in centroids}

    merged_indices = set()
    base_masks = {i: submasks[i].clone() for i in nonempty}

    for i in small_idxs:
        if i in merged_indices:
            continue
        ci = idx2centroid.get(i, None)
        if ci is None:
            continue

        candidates = [j for j in nonempty if j != i and j not in merged_indices]
        if not candidates:
            continue

        dists = []
        for j in candidates:
            cj = idx2centroid.get(j, None)
            if cj is None:
                continue
            d = torch.norm(ci - cj).item()
            dists.append((d, j))
        if not dists:
            continue
        dists.sort(key=lambda x: x[0])
        j = dists[0][1]

        base_masks[j] = torch.maximum(base_masks[j], base_masks[i])
        merged_indices.add(i)

    kept_indices = [i for i in nonempty if i not in merged_indices]
    merged_submasks = [base_masks[i] for i in kept_indices]

    return merged_submasks


def refined_decomposition(
    input_mask, felzenswalb_img, num_submasks=4, threshold=0.5, debug=False
):
    """Refine connected regions using contour labels.

    Split candidates above H*W/5 for up to two rounds, merge small regions,
    retain the largest num_submasks regions, and pad with zero masks.
    Feature fusion uses the union of the retained regions.
    """
    if input_mask.ndim != 4 or input_mask.shape[1] != 1 or num_submasks < 1:
        raise ValueError(
            "Expected input_mask [B, 1, H, W] and a positive region budget"
        )
    if felzenswalb_img.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Contour must contain integer region IDs")
    batch, _, height, width = input_mask.shape
    if felzenswalb_img.ndim == 2:
        felzenswalb_img = felzenswalb_img.unsqueeze(0).expand(batch, -1, -1)
    if tuple(felzenswalb_img.shape) != (batch, height, width):
        raise ValueError("Contour and feature-mask coordinates must match exactly")
    felzenswalb_img = felzenswalb_img.to(device=input_mask.device)
    final_submasks, zero_counts = [], []
    for b in range(batch):
        mask = input_mask[b, 0]
        parts = connected_components_decompose(mask, num_submasks, threshold)
        for _ in range(2):
            updated, changed = [], False
            for part in parts:
                if int((part > threshold).sum()) > height * width / 5.0:
                    split = split_large_submask(part, felzenswalb_img[b], threshold)
                    updated.extend(split)
                    changed = changed or len(split) > 1
                else:
                    updated.append(part)
            parts = updated
            if not changed:
                break
        merged = merge_small_masks(parts, height * width, threshold)
        if len(merged) > num_submasks:
            sizes = [int((part > threshold).sum()) for part in merged]
            order = sorted(range(len(sizes)), key=lambda i: -sizes[i])[:num_submasks]
            merged = [merged[i] for i in order]
        zero_counts.append(num_submasks - len(merged))
        padded = merged + [
            torch.zeros_like(mask) for _ in range(num_submasks - len(merged))
        ]
        final_submasks.append(torch.stack(padded))
        if debug:
            visualize_submasks(
                [part.detach().cpu() for part in padded], "Contour regions"
            )
    return torch.stack(final_submasks), torch.tensor(
        zero_counts, device=input_mask.device
    )


def related_mask_generator_no_pose(
    low_masks1,  # [B, R, H, W]
    low_feature1,  # [B, 256, H, W]
    low_feature3,  # [B, 256, H, W]
    scale=0.5,
    median_kernel_size=3,
):
    """
    Args:
        low_masks1: [B, R, H, W]
        low_feature1: [B, 256, H, W]
        low_feature3: [B, 256, H, W]
        scale: downscale factor for computing correspondences (default 0.5)
        median_kernel_size: unused argument
    Returns:
        final_mask: [B, R, H, W]
            compute correspondences at scale=0.5, then upsample back.
    """

    B, C_mask, H, W = low_masks1.shape

    # 1) Downsample masks and features to the working scale
    scaled_masks1 = F.interpolate(
        low_masks1, scale_factor=scale, mode="bilinear", align_corners=False
    )
    scaled_feature1 = F.interpolate(
        low_feature1, scale_factor=scale, mode="bilinear", align_corners=False
    )
    scaled_feature3 = F.interpolate(
        low_feature3, scale_factor=scale, mode="bilinear", align_corners=False
    )

    _, C_feat, Hs, Ws = scaled_feature1.shape

    # 2) L2-normalize features per spatial location (channel-wise)
    f1 = F.normalize(scaled_feature1, dim=1)  # [B, C, Hs, Ws]
    f3 = F.normalize(scaled_feature3, dim=1)  # [B, C, Hs, Ws]

    # 3) Define the local window size: 1/3 of height and width (≈ area 1/9 of the image)
    #    Make them odd so the window is centered on each location.
    win_h = max(1, Hs // 3)
    win_w = max(1, Ws // 3)
    if win_h % 2 == 0:
        win_h -= 1
    if win_w % 2 == 0:
        win_w -= 1
    rad_h = win_h // 2
    rad_w = win_w // 2
    K = win_h * win_w  # number of positions in the local window

    # 4) Extract local windows from feature1 using unfold (padding to keep windows centered)
    #    patches_f1: [B, C*win_h*win_w, Hs*Ws] -> reshape to [B, C, K, N]
    N = Hs * Ws
    patches_f1 = F.unfold(
        f1, kernel_size=(win_h, win_w), padding=(rad_h, rad_w), stride=1
    )
    patches_f1 = patches_f1.view(B, C_feat, K, N)  # [B, C, K, N]

    # 5) Flatten feature3 to match positions: [B, C, N]
    f3_flat = f3.view(B, C_feat, N)

    # 6) Compute local similarity for each position n between f3[:, :, n] and window from f1 at n
    #    similarity_local: [B, K, N]
    similarity_local = (f3_flat.unsqueeze(2) * patches_f1).sum(dim=1)

    # 7) Argmax within the local window (for each position n)
    # Restrict matching to image coordinates.
    valid_source = F.unfold(
        torch.ones(B, 1, Hs, Ws, device=f1.device),
        kernel_size=(win_h, win_w),
        padding=(rad_h, rad_w),
    ).bool()
    similarity_local = similarity_local.masked_fill(~valid_source, -float("inf"))
    idx_in_window = similarity_local.argmax(dim=1)  # [B, N], index in [0, K)

    # 8) Unfold masks in the same way, then pick per-position the argmax location
    #    masks_patches: [B, C_mask*win_h*win_w, N] -> [B, C_mask, K, N]
    masks_patches = F.unfold(
        scaled_masks1, kernel_size=(win_h, win_w), padding=(rad_h, rad_w), stride=1
    )
    masks_patches = masks_patches.view(B, C_mask, K, N)  # [B, R, K, N]

    # Gather the chosen mask value from each local window
    gather_index = idx_in_window.view(B, 1, 1, N).expand(
        B, C_mask, 1, N
    )  # [B, R, 1, N]
    transferred_flat = torch.gather(masks_patches, dim=2, index=gather_index).squeeze(
        2
    )  # [B, R, N]

    # 9) Reshape back to [B, R, Hs, Ws]
    scaled_transferred_masks = transferred_flat.view(B, C_mask, Hs, Ws)

    # 11) Upsample back to the original resolution
    final_mask = F.interpolate(
        scaled_transferred_masks, size=(H, W), mode="bilinear", align_corners=False
    )
    return final_mask


################################## Cross Attention #######################################


######################################### Gating ##########################################
class MathGating(nn.Module):
    def __init__(self, threshold=0.5, eps=1e-12):
        super(MathGating, self).__init__()
        self.threshold = threshold
        self.eps = eps

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape

        x_ = x - x.amax(dim=1, keepdim=True)
        prob = torch.softmax(x_, dim=1) + self.eps  # (B, C, H, W)
        uniform = torch.full_like(prob, 1.0 / C)

        kl = (prob * (prob / uniform).log()).sum(dim=1)  # (B, H, W)

        kl_min = kl.amin(dim=(1, 2), keepdim=True)
        kl_max = kl.amax(dim=(1, 2), keepdim=True)
        kl_norm = (kl - kl_min) / (kl_max - kl_min + 1e-6)  # (B, H, W)

        mask = (kl_norm > self.threshold).float()  # (B, H, W)

        return 1 - mask.unsqueeze(1)


######################################### Main Network #########################################


class MVT_Network(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        num_classes=19,
        backbone1="pretrained-ResNeXt",
        pretrained=True,
    ):
        super(MVT_Network, self).__init__()
        self.embed_dim = embed_dim
        if backbone1 == "pretrained-ResNeXt":
            self.backbone = DeepLabV3(pretrained=pretrained)

        self.gate = MathGating()

        self.image_cross_attn_low = Relation_Attention(256, 256)
        self.image_cross_attn_high = Relation_Attention(256, 256)

        self.segmentation_head = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

        self.upsample1 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.upsample2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.upsample3 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1, stride=1), nn.BatchNorm2d(256), nn.ReLU()
        )

        self.upsample4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1, stride=1), nn.BatchNorm2d(256), nn.ReLU()
        )

        self.cbam = CBAM(gate_channels=256, no_spatial=True)

    def forward(self, images, contour):
        """Return final logits, quarter-resolution initial logits, empty-region counts, and timings."""

        def _now():
            # Make CUDA timing accurate
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            return time.perf_counter()

        timings = {}

        if images.ndim != 5 or tuple(images.shape[1:3]) != (3, 3):
            raise ValueError("Expected images [B, 3 frames, 3 channels, H, W]")
        if min(images.shape[-2:]) < 16 or any(v % 16 for v in images.shape[-2:]):
            raise ValueError("MVT_network requires height and width divisible by 16")
        num_submasks = 2
        B, N, C_img, H, W = images.size()
        assert images.size(1) == 3
        image1 = images[:, 0, :, :, :].squeeze(1)
        image3 = images[:, 2, :, :, :].squeeze(1)

        # === Traiin/Test/Infer using mask ===
        high_feature, low_feature = self.backbone(
            image1
        )  # [B, 256, H/16, W/16], [B, 256, H/4, W/4]
        t_start = _now()

        H_high = high_feature.size(-2)
        W_high = high_feature.size(-1)
        H_low = low_feature.size(-2)
        W_low = low_feature.size(-1)

        weighted_initial_low_feature = self.cbam(low_feature)
        weighted_initial_high_feature = self.cbam(high_feature)

        up_high_feature = F.interpolate(
            weighted_initial_high_feature, scale_factor=2, mode="bilinear"
        )  # [B, 256, H/8, W/8]
        up_high_feature = self.upsample1(up_high_feature)
        up_high_feature = F.interpolate(
            up_high_feature, scale_factor=2, mode="bilinear"
        )  # [B, 256, H/4, W/4]
        up_high_feature = self.upsample2(up_high_feature)

        first_final_feature = weighted_initial_low_feature + up_high_feature

        first_final_feature = F.interpolate(
            first_final_feature, scale_factor=2, mode="bilinear"
        )  # [B, 256, H/2, W/2]
        first_final_feature = self.upsample3(first_final_feature)
        first_final_feature = F.interpolate(
            first_final_feature, size=(H, W), mode="bilinear"
        )  # [B, 256, H, W]
        first_final_feature = self.upsample4(first_final_feature)

        first_final_feature = F.interpolate(
            first_final_feature, scale_factor=0.25, mode="bilinear"
        )  # [B, 256, H/4, W/4]

        initial_out = self.segmentation_head(first_final_feature)  # (B, C, H, W)

        # image1 mask from the first_seg_out/first_final_feature
        mask = self.gate(initial_out)
        low_mask = mask
        high_mask = F.interpolate(
            mask, size=(H_high, W_high), mode="bilinear"
        )  # [B, 256, H/16, W/16]

        low_submasks, zero_mask_count = refined_decomposition(
            low_mask, contour, num_submasks=num_submasks, threshold=0.4, debug=False
        )  # [B,R,104,104]

        # Replace only regions that were actually processed. The uncertainty
        # gate may contain additional connected components excluded by top-k.
        low_mask = low_submasks.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        high_mask = F.interpolate(low_mask, size=(H_high, W_high), mode="bilinear")

        high_submasks = F.interpolate(
            low_submasks, size=(H_high, W_high), mode="bilinear"
        )  # [B, 256, H/16, W/16]mask = F.interpolate(mask, size=(H_high, W_high), mode='bilinear')  # [B, 256, H/16, W/16]

        # image information learning from image3
        # --- Measure backbone(image3) only ---

        high_feature3, low_feature3 = self.backbone(image3)

        low_submask3 = related_mask_generator_no_pose(
            low_submasks, low_feature, low_feature3
        )

        high_submask3 = F.interpolate(
            low_submask3, size=(H_high, W_high), mode="bilinear"
        )

        low_learn_image = low_feature
        low_feature3 = low_feature3
        high_learn_image = high_feature
        high_feature3 = high_feature3

        ########################### masked cross-attn ###########################

        low_learn_image_expanded = low_learn_image.unsqueeze(1).repeat(
            1, num_submasks, 1, 1, 1
        )  # [B, R, 256, H, W]
        low_feature3_expanded = low_feature3.unsqueeze(1).repeat(
            1, num_submasks, 1, 1, 1
        )  # [B, R, 256, H, W]

        low_submasks_expanded = low_submasks.unsqueeze(2)
        low_submask3_expanded = low_submask3.unsqueeze(2)

        C = low_learn_image.size(1)

        low_learn_image_flat = low_learn_image_expanded.view(
            B * num_submasks, C, H_low, W_low
        )
        low_feature3_flat = low_feature3_expanded.view(
            B * num_submasks, C, H_low, W_low
        )

        low_submasks_flat = low_submasks_expanded.view(
            B * num_submasks, 1, H_low, W_low
        )
        low_submask3_flat = low_submask3_expanded.view(
            B * num_submasks, 1, H_low, W_low
        )

        eps = 1e-6
        low_learn_feature_flat = self.image_cross_attn_low(
            low_learn_image_flat,
            low_feature3_flat,
            low_submasks_flat,
            low_submask3_flat,
        )

        low_learn_feature = low_learn_feature_flat.view(
            B, num_submasks, C, H_low, W_low
        )

        mask_expanded = low_submasks.unsqueeze(2)

        weighted_feature = low_learn_feature * mask_expanded  # [B, R, C, H_low, W_low]

        fused_feature = weighted_feature.sum(dim=1)  # [B, C, H_low, W_low]
        mask_sum = mask_expanded.sum(dim=1)  # [B, 1, H_low, W]_low
        low_learned_feature = fused_feature / (mask_sum + eps)

        high_learn_image_expanded = high_learn_image.unsqueeze(1).repeat(
            1, num_submasks, 1, 1, 1
        )  # [B, R, 256, H, W]
        high_feature3_expanded = high_feature3.unsqueeze(1).repeat(
            1, num_submasks, 1, 1, 1
        )  # [B, R, 256, H, W]

        high_submasks_expanded = high_submasks.unsqueeze(2)
        high_submasks3_expanded = high_submask3.unsqueeze(2)

        high_learn_image_flat = high_learn_image_expanded.view(
            B * num_submasks, C, H_high, W_high
        )
        high_feature3_flat = high_feature3_expanded.view(
            B * num_submasks, C, H_high, W_high
        )

        high_submasks_flat = high_submasks_expanded.view(
            B * num_submasks, 1, H_high, W_high
        )
        high_submasks3_flat = high_submasks3_expanded.view(
            B * num_submasks, 1, H_high, W_high
        )

        high_learn_feature_flat = self.image_cross_attn_high(
            high_learn_image_flat,
            high_feature3_flat,
            high_submasks_flat,
            high_submasks3_flat,
        )

        high_learn_feature = high_learn_feature_flat.view(
            B, num_submasks, C, H_high, W_high
        )

        high_mask_expanded = high_submasks.unsqueeze(2)

        high_weighted_feature = (
            high_learn_feature * high_mask_expanded
        )  # [B, R, C, H_high, W_high]

        high_fused_feature = high_weighted_feature.sum(dim=1)  # [B, C, H, W]
        high_mask_sum = high_mask_expanded.sum(dim=1)  # [B, 1, H, W]
        high_learned_feature = high_fused_feature / (high_mask_sum + eps)

        final_low_feature = (
            low_feature * (torch.ones_like(low_feature) - low_mask)
            + low_learned_feature * low_mask
        )
        final_high_feature = (
            high_feature * (torch.ones_like(high_feature) - high_mask)
            + high_learned_feature * high_mask
        )

        weighted_final_low_feature = self.cbam(
            final_low_feature
        )  # [B, C, H', W']  # todo try diff positions
        weighted_final_high_feature = self.cbam(final_high_feature)  # [B, C, H', W']

        up_final_high_feature = F.interpolate(
            weighted_final_high_feature, scale_factor=2, mode="bilinear"
        )  # [B, 256, H/8, W/8]
        up_final_high_feature = self.upsample1(up_final_high_feature)
        up_final_high_feature = F.interpolate(
            up_final_high_feature, scale_factor=2, mode="bilinear"
        )  # [B, 256, H/4, W/4]
        up_final_high_feature = self.upsample2(up_final_high_feature)

        second_final_feature = (
            weighted_final_low_feature + up_final_high_feature
        )  # [B, 256, H/4, W/4]
        second_final_feature = F.interpolate(
            second_final_feature, scale_factor=2, mode="bilinear"
        )  # [B, 256, H/2, W/2]
        second_final_feature = self.upsample3(second_final_feature)
        second_final_feature = F.interpolate(
            second_final_feature, size=(H, W), mode="bilinear"
        )  # [B, 256, H, W]
        second_final_feature = self.upsample4(second_final_feature)

        second_seg_out = self.segmentation_head(
            second_final_feature
        )  # [B, num_classes, H, W]

        # (2) total time till second_seg_out
        t_after_second = _now()
        timings["time_second_seg_out_total"] = t_after_second - t_start

        # # (3) time till second_seg_out but exclude backbone(image3)

        #     'time_backbone_image3']

        return second_seg_out, initial_out, zero_mask_count, timings


class Relation_Attention(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Relation_Attention, self).__init__()
        inter_channels = in_channels // 4
        self.conv_examplar = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=False),
        )
        self.conv_query = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=False),
        )
        self.ra = RAttention(
            dim=inter_channels,
            num_heads=4,
            pad_to_multiple=16,
            cpb_hidden=128,
            cpb_init_scale=1.0,
            logit_scale_init=10.0,
            logit_scale_max=100.0,
            proj_out=True,
            attn_drop_p=0.0,
        )

        self.conv_examplar_tail = nn.Sequential(
            nn.Conv2d(inter_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
        )
        # Parameter branch outside the forward path.
        self.conv_query_tail = nn.Sequential(
            nn.Conv2d(inter_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
        )

    def forward(
        self, x_exmplar, x_query, mask_exemplar=None, mask_query=None, recurrence=2
    ):
        """Apply the module to target and context features with their region masks."""

        x_exmplar = self.conv_examplar(x_exmplar)
        x_query = self.conv_query(x_query)

        if mask_exemplar is not None:
            x_exmplar = x_exmplar * mask_exemplar
            x_query = x_query * mask_query

        for i in range(recurrence):
            x_exmplar = self.ra(x_exmplar, x_query, mask_exemplar, mask_query)
        x_exmplar_out = self.conv_examplar_tail(x_exmplar)
        return x_exmplar_out


class RAttention(nn.Module):
    """Masked cross-attention: target queries read future-frame keys and values.

    Supports cosine attention with absolute or continuous relative positions."""

    def __init__(
        self,
        dim,
        num_heads=4,
        qkv_bias=True,
        pos_mode="abs",  # "cpb" | "abs" | "none"
        cpb_hidden=128,
        cpb_init_scale=1.0,
        logit_scale_init=10.0,
        logit_scale_max=100.0,
        pad_to_multiple=16,
        proj_out=True,
        q_chunk_size=512,
        k_chunk_size=1024,
        sdpa_eager_threshold=1_000_000,
        attn_drop_p=0.0,
        cpb_pair_chunk=200_000,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.pos_mode = pos_mode  # <----

        self.q_proj = nn.Conv2d(dim, dim, 1, bias=qkv_bias)
        self.k_proj = nn.Conv2d(dim, dim, 1, bias=qkv_bias)
        self.v_proj = nn.Conv2d(dim, dim, 1, bias=qkv_bias)

        init = math.log(logit_scale_init)
        maxv = math.log(logit_scale_max)
        self.logit_scale = nn.Parameter(torch.full([num_heads], init))
        self.register_buffer("_logit_scale_max", torch.tensor(maxv), persistent=False)

        if self.pos_mode == "cpb":
            self.cpb_mlp = nn.Sequential(
                nn.Linear(4, cpb_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(cpb_hidden, num_heads),
            )
            self.register_buffer(
                "_cpb_scale", torch.tensor(float(cpb_init_scale)), persistent=False
            )
        else:
            self.cpb_mlp = None
            self.register_buffer("_cpb_scale", torch.tensor(1.0), persistent=False)

        self.pad_to_multiple = int(pad_to_multiple) if pad_to_multiple else 1
        self.q_chunk_size = int(q_chunk_size)
        self.k_chunk_size = int(k_chunk_size)
        self.sdpa_eager_threshold = int(sdpa_eager_threshold)
        self.attn_drop_p = float(attn_drop_p)
        self.cpb_pair_chunk = int(cpb_pair_chunk)

        self.proj_out = nn.Conv2d(dim, dim, 1) if proj_out else nn.Identity()

        self.k_inner = 256
        self.q_inner = 128

    @staticmethod
    def _build_abs_pos_emb(coords, dim):
        """Build sinusoidal position features from normalized y/x coordinates."""
        import math, torch

        L = coords.size(0)
        device = coords.device

        d_y = dim // 2
        d_x = dim - d_y

        def _axis_pe(pos, d_axis):

            if d_axis == 0:
                return torch.zeros(L, 0, device=device, dtype=torch.float32)
            half = d_axis // 2

            inv_freq = torch.exp(
                -torch.arange(0, half, dtype=torch.float32, device=device)
                * (math.log(10000.0) / max(1, half))
            )  # [half]
            ang = pos * math.pi * inv_freq.view(1, -1)  # [L, half]
            pe = torch.cat(
                [torch.sin(ang), torch.cos(ang)], dim=-1
            )  # [L, 2*half] <= d_axis

            if pe.size(1) < d_axis:
                pad = torch.zeros(
                    L, d_axis - pe.size(1), device=device, dtype=torch.float32
                )
                pe = torch.cat([pe, pad], dim=-1)
            return pe  # [L, d_axis]

        y = coords[:, 0:1]
        x = coords[:, 1:2]
        pe_y = _axis_pe(y, d_y)
        pe_x = _axis_pe(x, d_x)
        return torch.cat([pe_y, pe_x], dim=-1)  # [L, dim]

    @staticmethod
    def _flat_indices(mask):  # [B,1,H,W] -> list[LongTensor], H, W
        B, _, H, W = mask.shape
        flat = (mask > 0.5).view(B, -1)
        return (
            [torch.nonzero(flat[b], as_tuple=False).squeeze(1) for b in range(B)],
            H,
            W,
        )

    def _pack_batch(self, q_map, k_map, v_map, idx_e_list, idx_q_list, H, W):
        B, C, _, _ = q_map.shape
        device, dtype = q_map.device, q_map.dtype
        valid = [
            b
            for b in range(B)
            if (idx_e_list[b].numel() > 0 and idx_q_list[b].numel() > 0)
        ]
        if not valid:
            return None

        Me_max = max(int(idx_e_list[b].numel()) for b in valid)
        Mq_max = max(int(idx_q_list[b].numel()) for b in valid)
        if self.pad_to_multiple > 1:
            if Me_max % self.pad_to_multiple != 0:
                Me_max = (
                    (Me_max + self.pad_to_multiple - 1) // self.pad_to_multiple
                ) * self.pad_to_multiple
            if Mq_max % self.pad_to_multiple != 0:
                Mq_max = (
                    (Mq_max + self.pad_to_multiple - 1) // self.pad_to_multiple
                ) * self.pad_to_multiple

        Bb = len(valid)
        Qp = torch.zeros(Bb, Me_max, C, device=device, dtype=dtype)
        Kp = torch.zeros(Bb, Mq_max, C, device=device, dtype=dtype)
        Vp = torch.zeros(Bb, Mq_max, C, device=device, dtype=dtype)
        row_pad = torch.ones(Bb, Me_max, device=device, dtype=torch.bool)
        col_pad = torch.ones(Bb, Mq_max, device=device, dtype=torch.bool)

        coords_e = torch.zeros(Bb, Me_max, 2, device=device, dtype=torch.float32)
        coords_q = torch.zeros(Bb, Mq_max, 2, device=device, dtype=torch.float32)

        for i, b in enumerate(valid):
            idx_e = idx_e_list[b]
            idx_q = idx_q_list[b]
            Me_b = int(idx_e.numel())
            Mq_b = int(idx_q.numel())
            Qp[i, :Me_b] = q_map[b].view(C, -1).t()[idx_e]
            Kp[i, :Mq_b] = k_map[b].view(C, -1).t()[idx_q]
            Vp[i, :Mq_b] = v_map[b].view(C, -1).t()[idx_q]
            row_pad[i, :Me_b] = False
            col_pad[i, :Mq_b] = False

            ye = (idx_e // W).float()
            xe = (idx_e % W).float()
            yq = (idx_q // W).float()
            xq = (idx_q % W).float()
            if H > 1:
                ye = ye / (H - 1) * 2 - 1
                yq = yq / (H - 1) * 2 - 1
            if W > 1:
                xe = xe / (W - 1) * 2 - 1
                xq = xq / (W - 1) * 2 - 1
            coords_e[i, :Me_b, 0] = ye
            coords_e[i, :Me_b, 1] = xe
            coords_q[i, :Mq_b, 0] = yq
            coords_q[i, :Mq_b, 1] = xq

        return dict(
            Qp=Qp,
            Kp=Kp,
            Vp=Vp,
            row_pad=row_pad,
            col_pad=col_pad,
            coords_e=coords_e,
            coords_q=coords_q,
            valid=valid,
            Me_max=Me_max,
            Mq_max=Mq_max,
        )

    def _cpb_bias_tile(self, coords_e_chunk, coords_q_tile):
        """Compute per-head relative position bias for a query/key tile."""
        if self.pos_mode != "cpb":
            raise RuntimeError("CPB bias requested but pos_mode != 'cpb'")

        device = coords_e_chunk.device
        Hh = self.num_heads
        tq = coords_e_chunk.size(0)
        tk = coords_q_tile.size(0)

        ye = coords_e_chunk[:, 0:1]  # [tq,1]
        xe = coords_e_chunk[:, 1:2]
        yq = coords_q_tile[:, 0].unsqueeze(0)  # [1,tk]
        xq = coords_q_tile[:, 1].unsqueeze(0)

        out = torch.empty(tq, tk, Hh, device=device, dtype=torch.float32)

        q_micro = max(1, self.cpb_pair_chunk // max(1, tk))

        for q0 in range(0, tq, q_micro):
            q1 = min(tq, q0 + q_micro)

            dy = ye[q0:q1] - yq
            dx = xe[q0:q1] - xq
            dy_log = torch.sign(dy) * torch.log1p(torch.abs(dy))
            dx_log = torch.sign(dx) * torch.log1p(torch.abs(dx))

            feat = torch.stack([dy, dx, dy_log, dx_log], dim=-1).reshape(-1, 4)

            bias_flat = self.cpb_mlp(feat) * self._cpb_scale  # [q_micro*tk, Hh]
            out[q0:q1] = bias_flat.view(q1 - q0, tk, Hh)

        return out

    def _attend_chunked_one(
        self,
        Qh,
        Kh,
        Vh,
        coords_e,
        coords_q,
        q_chunk,
        k_chunk,
        dropout_p,
        training,
        use_cpb,
    ):
        from .attention import streaming_attention, tiled_sdpa

        if not use_cpb:
            return tiled_sdpa(Qh, Kh, Vh, q_chunk, dropout_p, training)
        # CPB builds differentiable pair biases. Recompute each query tile on
        # backward so its attention/bias intermediates do not grow quadratically.
        from torch.utils.checkpoint import checkpoint

        def attend(q, k, v, ce, cq):
            return streaming_attention(
                q,
                k,
                v,
                ce,
                cq,
                min(q_chunk, self.q_inner),
                min(k_chunk, self.k_inner),
                dropout_p,
                training,
                self._cpb_bias_tile,
            )

        outputs = []
        for offset in range(0, Qh.shape[1], self.q_inner):
            inputs = (
                Qh[:, offset : offset + self.q_inner],
                Kh,
                Vh,
                coords_e[offset : offset + self.q_inner],
                coords_q,
            )
            outputs.append(
                checkpoint(attend, *inputs, use_reentrant=False)
                if torch.is_grad_enabled()
                else attend(*inputs)
            )
        return torch.cat(outputs, 1)

    def forward(self, x_exemplar, x_query, mask_exemplar=None, mask_query=None):
        B, C, H, W = x_exemplar.shape

        q_map = self.q_proj(x_exemplar)
        k_map = self.k_proj(x_query)
        v_map = self.v_proj(x_query)

        base = x_exemplar
        add = torch.zeros_like(base)
        out_final = base

        if (mask_exemplar is None) or (mask_query is None):
            return self.proj_out(base)

        if mask_exemplar.dtype != base.dtype:
            mask_exemplar = mask_exemplar.to(dtype=base.dtype)
        if mask_query.dtype != base.dtype:
            mask_query = mask_query.to(dtype=base.dtype)

        idx_e_list, _, _ = self._flat_indices(mask_exemplar)
        idx_q_list, _, _ = self._flat_indices(mask_query)
        packed = self._pack_batch(q_map, k_map, v_map, idx_e_list, idx_q_list, H, W)

        if packed is None:
            return self.proj_out(base)

        Qp, Kp, Vp = packed["Qp"], packed["Kp"], packed["Vp"]
        row_pad, col_pad = packed["row_pad"], packed["col_pad"]
        coords_e, coords_q = packed["coords_e"], packed["coords_q"]
        valid = packed["valid"]
        Me_max, Mq_max = packed["Me_max"], packed["Mq_max"]

        Bb = len(valid)
        Hh = self.num_heads
        Dh = self.head_dim

        if self.pos_mode == "abs":
            for i in range(Bb):
                Me_b = int((~row_pad[i]).sum().item())
                Mq_b = int((~col_pad[i]).sum().item())
                if Me_b > 0:
                    pe_e = self._build_abs_pos_emb(coords_e[i, :Me_b, :], self.dim).to(
                        Qp.dtype
                    )
                    Qp[i, :Me_b, :] = Qp[i, :Me_b, :] + pe_e
                if Mq_b > 0:
                    pe_q = self._build_abs_pos_emb(coords_q[i, :Mq_b, :], self.dim).to(
                        Kp.dtype
                    )
                    Kp[i, :Mq_b, :] = Kp[i, :Mq_b, :] + pe_q

        Qh = Qp.view(Bb, Me_max, Hh, Dh).transpose(1, 2).contiguous()
        Kh = Kp.view(Bb, Mq_max, Hh, Dh).transpose(1, 2).contiguous()
        Vh = Vp.view(Bb, Mq_max, Hh, Dh).transpose(1, 2).contiguous()
        Qh = F.normalize(Qh, p=2, dim=-1, eps=1e-6)
        Kh = F.normalize(Kh, p=2, dim=-1, eps=1e-6)
        head_scales = self.logit_scale.clamp(max=self._logit_scale_max).exp()
        Qh = Qh * head_scales.to(Qh.dtype).view(1, Hh, 1, 1)

        for i, b in enumerate(valid):
            Me_b = int((~row_pad[i]).sum().item())
            Mq_b = int((~col_pad[i]).sum().item())
            if Me_b == 0 or Mq_b == 0:
                continue

            Qi = Qh[i, :, :Me_b, :]
            Ki = Kh[i, :, :Mq_b, :]
            Vi = Vh[i, :, :Mq_b, :]
            ce = coords_e[i, :Me_b, :]
            cq = coords_q[i, :Mq_b, :]

            total_pairs = Me_b * Mq_b
            use_sdpa = total_pairs <= self.sdpa_eager_threshold

            if use_sdpa:
                Qs_ = Qi.unsqueeze(0)
                Ks_ = Ki.unsqueeze(0)
                Vs_ = Vi.unsqueeze(0)
                if self.pos_mode == "cpb":
                    bias = (
                        self._cpb_bias_tile(ce, cq).permute(2, 0, 1).contiguous()
                    )  # [Hh,Me,Mq]
                    bias_ = bias.unsqueeze(0)
                else:
                    bias_ = None
                Yi = torch.nn.functional.scaled_dot_product_attention(
                    Qs_.float(),
                    Ks_.float(),
                    Vs_,
                    attn_mask=(bias_.float() if bias_ is not None else None),
                    dropout_p=self.attn_drop_p if self.training else 0.0,
                    is_causal=False,
                    scale=1.0,
                ).reshape(Hh, Me_b, Dh)
            else:
                Yi = self._attend_chunked_one(
                    Qi,
                    Ki,
                    Vi,
                    ce,
                    cq,
                    q_chunk=self.q_chunk_size,
                    k_chunk=self.k_chunk_size,
                    dropout_p=self.attn_drop_p,
                    training=self.training,
                    use_cpb=(self.pos_mode == "cpb"),
                )

            add_b = add[b].view(self.dim, -1).contiguous()
            src = (
                Yi.transpose(0, 1).reshape(Me_b, self.dim).transpose(0, 1).contiguous()
            )
            acc = torch.zeros_like(add_b)
            acc.index_add_(dim=1, index=idx_e_list[b][:Me_b], source=src)
            add_b = add_b + acc
            add[b] = add_b.view(self.dim, H, W)

        out_final = base + add
        return self.proj_out(out_final)
