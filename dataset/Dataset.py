"""Deterministic Cityscapes sequence loading with canonical train-ID targets."""

import os
import warnings
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2
from torchvision import transforms
from skimage import segmentation

CITYSCAPES_COLORMAP = dict(
    zip(
        [
            (128, 64, 128),
            (244, 35, 232),
            (70, 70, 70),
            (102, 102, 156),
            (190, 153, 153),
            (153, 153, 153),
            (250, 170, 30),
            (220, 220, 0),
            (107, 142, 35),
            (152, 251, 152),
            (70, 130, 180),
            (220, 20, 60),
            (255, 0, 0),
            (0, 0, 142),
            (0, 0, 70),
            (0, 60, 100),
            (0, 80, 100),
            (0, 0, 230),
            (119, 11, 32),
        ],
        range(19),
    )
)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RAW_CLASS_IDS = [
    7,
    8,
    11,
    12,
    13,
    17,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    31,
    32,
    33,
]
LABEL_LUT = np.full(256, 255, dtype=np.uint8)
LABEL_LUT[RAW_CLASS_IDS] = np.arange(19, dtype=np.uint8)


def convert_cityscapes_label(semantic_img, colormap=CITYSCAPES_COLORMAP):
    """Decode RGB label colors into train IDs."""
    array = np.asarray(semantic_img, dtype=np.uint8)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("RGB labels must have shape H,W,3")
    target = np.full(array.shape[:2], 255, dtype=np.int64)
    for color, label in colormap.items():
        target[np.all(array == color, axis=-1)] = label
    return target


def label_ids_to_train_ids(label):
    array = np.asarray(label)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("labelIds must be a two-dimensional integer image")
    if np.any((array < 0) | ((array > 33) & (array != 255))):
        raise ValueError("Unexpected Cityscapes raw label ID")
    return LABEL_LUT[array.astype(np.uint8)].astype(np.int64)


def method3_region_based_segmentation(image, scale=100, sigma=0.5, min_size=150):
    return segmentation.felzenszwalb(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        scale=scale,
        sigma=sigma,
        min_size=min_size,
    ).astype(np.int64)


class CityscapesSeqDataLoad(Dataset):
    def __init__(
        self,
        root_dir,
        split="train",
        img_num=3,
        inpair_skip=2,
        transform=None,
        target_transform=None,
        resize=(416, 416),
        normalize=True,
        label_encoding="labelIds",
        strict_files=True,
        joint_transform=None,
    ):
        if transform is not None or target_transform is not None:
            raise ValueError(
                "Independent transforms can misalign images and targets. "
                "Use joint_transform(images, target) with shared spatial parameters."
            )
        if img_num < 1 or inpair_skip < 1 or min(resize) < 4:
            raise ValueError("Invalid sequence length, frame spacing, or resize")
        if label_encoding not in ("labelIds", "legacy_color"):
            raise ValueError("label_encoding must be labelIds or legacy_color")
        self.root_dir = str(Path(root_dir).resolve())
        self.split = split
        self.resize = tuple(resize)
        self.img_num = img_num
        self.inpair_skip = inpair_skip
        self.normalize = bool(normalize)
        self.label_encoding = label_encoding
        self.strict_files = strict_files
        self.joint_transform = joint_transform
        self.gtFine_dir = os.path.join(self.root_dir, "gtFine", split)
        self.leftImg_seq_dir = os.path.join(
            self.root_dir, "leftImg8bit_sequence", split
        )
        gt_cities = {p.name for p in Path(self.gtFine_dir).iterdir() if p.is_dir()}
        image_cities = {
            p.name for p in Path(self.leftImg_seq_dir).iterdir() if p.is_dir()
        }
        if not gt_cities or gt_cities - image_cities:
            raise ValueError(
                "Missing image cities or empty GT split: "
                + str(sorted(gt_cities - image_cities))
            )
        self.subfolders = sorted(gt_cities)
        self.image_transform = transforms.Compose(
            [transforms.ToTensor()]
            + (
                [transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
                if self.normalize
                else []
            )
        )
        self.data_list = self.generate_data_list()
        if not self.data_list:
            raise ValueError(
                "No complete sequence samples after filtering: "
                + str(self.filter_summary)
            )
        ids = [sample["sample_id"] for sample in self.data_list]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate sample IDs")

    def generate_data_list(self):
        suffix = (
            "_gtFine_labelIds.png"
            if self.label_encoding == "labelIds"
            else "_gtFine_color.png"
        )
        samples, rejected = [], []
        candidate_count = 0
        for city in self.subfolders:
            for gt in sorted((Path(self.gtFine_dir) / city).glob("*" + suffix)):
                candidate_count += 1
                sample_id = gt.name[: -len(suffix)]
                prefix, sequence, frame = sample_id.rsplit("_", 2)
                if prefix != city or not (
                    len(sequence) == len(frame) == 6
                    and sequence.isdigit()
                    and frame.isdigit()
                ):
                    raise ValueError("Invalid sample ID: " + sample_id)
                paths = [
                    Path(self.leftImg_seq_dir)
                    / city
                    / f"{prefix}_{sequence}_{int(frame) + i*self.inpair_skip:06d}_leftImg8bit.png"
                    for i in range(self.img_num)
                ]
                missing = [str(p) for p in paths if not p.is_file()]
                if missing:
                    rejected.append({"sample_id": sample_id, "missing": missing})
                    continue
                samples.append(
                    {
                        "sample_id": sample_id,
                        "subfolder": city,
                        "img_paths": [str(p) for p in paths],
                        "gt_paths": [str(gt)] + [None] * (self.img_num - 1),
                    }
                )
        self.filter_summary = {
            "candidates": candidate_count,
            "accepted": len(samples),
            "rejected": rejected,
        }
        if rejected:
            message = f"{len(rejected)}/{candidate_count} incomplete sequences; examples: {rejected[:3]}"
            if self.strict_files:
                raise ValueError(message)
            warnings.warn(message)
        return samples

    def __getitem__(self, index):
        item = self.data_list[index]
        width, height = self.resize
        images = []
        raw_sizes = []
        for path in item["img_paths"]:
            with Image.open(path) as raw:
                raw_sizes.append(raw.size)
                images.append(
                    raw.convert("RGB").resize((width, height), Image.BILINEAR)
                )
        with Image.open(item["gt_paths"][0]) as raw_gt:
            if raw_gt.size != raw_sizes[0] or len(set(raw_sizes)) != 1:
                raise ValueError(
                    "Image/target source sizes disagree: " + item["sample_id"]
                )
            target = raw_gt.copy().resize((width, height), Image.NEAREST)
        if self.joint_transform is not None:
            images, target = self.joint_transform(images, target)
            if (
                len(images) != self.img_num
                or any(im.size != (width, height) for im in images)
                or target.size != (width, height)
            ):
                raise ValueError(
                    "joint_transform must preserve frame count and configured output size"
                )
        labels = (
            label_ids_to_train_ids(target)
            if self.label_encoding == "labelIds"
            else convert_cityscapes_label(target.convert("RGB"))
        )
        if not np.any(labels != 255):
            raise ValueError(
                "Target contains no supervised pixels: " + item["sample_id"]
            )
        tensors = torch.stack([self.image_transform(im) for im in images])
        targets = torch.full((self.img_num, 1, height, width), 255, dtype=torch.long)
        targets[0, 0] = torch.from_numpy(labels)
        if self.joint_transform is None:
            contour_image = cv2.imread(item["img_paths"][0])
            if contour_image is None:
                raise ValueError("Cannot decode " + item["img_paths"][0])
        else:
            contour_image = cv2.cvtColor(np.asarray(images[0]), cv2.COLOR_RGB2BGR)
        contour_image = cv2.resize(
            contour_image, (width // 4, height // 4), interpolation=cv2.INTER_LINEAR
        )
        contour = method3_region_based_segmentation(contour_image)
        return {
            "images": tensors,
            "semantics": targets,
            "contour": torch.from_numpy(contour),
            "sample_id": item["sample_id"],
            "image_paths": item["img_paths"],
            "target_path": item["gt_paths"][0],
            "split": self.split,
        }

    def __len__(self):
        return len(self.data_list)
