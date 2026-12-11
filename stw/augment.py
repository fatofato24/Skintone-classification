"""Augmentation pipeline matching the paper's list (Section 4.2, 'Data augmentation').

Paper: spatial transforms (flips, translations, rotations, rescaling), brightness/contrast jitter,
Gaussian noise, blurring, hue/saturation perturbations, grid shuffling, coarse dropout.
The paper gives NO magnitudes or probabilities, so every number below is our assumption and is
configurable from the YAML (`augment:` block). Written for albumentations==2.0.8 (pinned).
"""
from __future__ import annotations

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

DEFAULT_AUG = dict(
    hflip=0.5, vflip=0.0,
    affine=0.7, rotate=15, translate=0.1, scale=(0.9, 1.1),
    brightness_contrast=0.5, brightness=0.2, contrast=0.2,
    hue_sat=0.3, hue_shift=5, sat_shift=10,
    noise=0.2, blur=0.2, grid_shuffle=0.0, coarse_dropout=0.3,
)


def build_train_transform(size: int, mean, std, aug: dict | None = None) -> A.Compose:
    a = {**DEFAULT_AUG, **(aug or {})}
    ops = [A.Resize(size, size, interpolation=cv2.INTER_AREA)]
    if a["hflip"] > 0:
        ops.append(A.HorizontalFlip(p=a["hflip"]))
    if a["vflip"] > 0:
        ops.append(A.VerticalFlip(p=a["vflip"]))
    if a["affine"] > 0:
        ops.append(A.Affine(scale=tuple(a["scale"]), translate_percent=(-a["translate"], a["translate"]),
                            rotate=(-a["rotate"], a["rotate"]), p=a["affine"]))
    if a["brightness_contrast"] > 0:
        ops.append(A.RandomBrightnessContrast(brightness_limit=a["brightness"], contrast_limit=a["contrast"],
                                              p=a["brightness_contrast"]))
    if a["hue_sat"] > 0:
        ops.append(A.HueSaturationValue(hue_shift_limit=a["hue_shift"], sat_shift_limit=a["sat_shift"],
                                        val_shift_limit=0, p=a["hue_sat"]))
    if a["noise"] > 0:
        ops.append(A.GaussNoise(std_range=(0.02, 0.1), p=a["noise"]))
    if a["blur"] > 0:
        ops.append(A.GaussianBlur(blur_limit=(3, 7), p=a["blur"]))
    if a["grid_shuffle"] > 0:
        ops.append(A.RandomGridShuffle(grid=(3, 3), p=a["grid_shuffle"]))
    if a["coarse_dropout"] > 0:
        ops.append(A.CoarseDropout(num_holes_range=(1, 6), hole_height_range=(0.05, 0.15),
                                   hole_width_range=(0.05, 0.15), p=a["coarse_dropout"]))
    ops += [A.Normalize(mean=mean, std=std), ToTensorV2()]
    return A.Compose(ops)


def build_eval_transform(size: int, mean, std) -> A.Compose:
    return A.Compose([A.Resize(size, size, interpolation=cv2.INTER_AREA),
                      A.Normalize(mean=mean, std=std), ToTensorV2()])
