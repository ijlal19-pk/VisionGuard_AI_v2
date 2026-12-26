import os
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PairedTransform:
    def __init__(self, image_size=224, train=True):
        self.image_size = image_size
        self.train = train
        self.jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02)

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        # Apply identical geometric transforms to fundus image and mask to preserve pixel alignment.
        if self.train:
            i, j, h, w = transforms.RandomResizedCrop.get_params(
                image, scale=(0.85, 1.0), ratio=(0.95, 1.05)
            )
            image = TF.resized_crop(
                image, i, j, h, w, (self.image_size, self.image_size), TF.InterpolationMode.BILINEAR
            )
            if mask is not None:
                mask = TF.resized_crop(
                    mask, i, j, h, w, (self.image_size, self.image_size), TF.InterpolationMode.NEAREST
                )
            if random.random() < 0.5:
                image = TF.hflip(image)
                if mask is not None:
                    mask = TF.hflip(mask)
            if random.random() < 0.5:
                image = TF.vflip(image)
                if mask is not None:
                    mask = TF.vflip(mask)
            angle = random.uniform(-15.0, 15.0)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
            if mask is not None:
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=255)
            image = self.jitter(image)
        else:
            image = TF.resize(image, (self.image_size, self.image_size), TF.InterpolationMode.BILINEAR)
            if mask is not None:
                mask = TF.resize(mask, (self.image_size, self.image_size), TF.InterpolationMode.NEAREST)

        img_tensor = TF.to_tensor(image)
        img_tensor = TF.normalize(img_tensor, IMAGENET_MEAN, IMAGENET_STD)

        # Decode standardized mask PNG into two binary channels: [0] = optic disc, [1] = optic cup.
        if mask is not None:
            mask_arr = np.array(mask, dtype=np.uint8)
            disc = (mask_arr < 255).astype(np.float32)
            cup = (mask_arr == 0).astype(np.float32)
            mask_tensor = torch.from_numpy(np.stack([disc, cup], axis=0))
            has_mask = torch.tensor(True)
        else:
            mask_tensor = torch.zeros(2, self.image_size, self.image_size, dtype=torch.float32)
            has_mask = torch.tensor(False)

        return img_tensor, mask_tensor, has_mask


class GlaucomaMultiDataset(Dataset):
    def __init__(self, image_dir, mask_dir=None, image_size=224, train=True):
        self.pair_tf = PairedTransform(image_size=image_size, train=train)
        self.samples = []
        image_root = Path(image_dir)
        mask_root = Path(mask_dir) if mask_dir else None

        for class_name, label in (("normal", 0), ("glaucoma", 1)):
            cls_dir = image_root / class_name
            if not cls_dir.is_dir():
                continue
            for p in sorted(cls_dir.iterdir()):
                if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                    continue
                mask_path = None
                if mask_root is not None and mask_root.is_dir():
                    cand = mask_root / f"{p.stem}.png"
                    if cand.is_file():
                        mask_path = str(cand)
                self.samples.append((str(p), label, mask_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, mask_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L") if mask_path is not None else None
        img_tensor, mask_tensor, has_mask = self.pair_tf(image, mask)
        return img_tensor, label, mask_tensor, has_mask, os.path.basename(img_path)
