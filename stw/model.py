"""SkinToneNet baseline: ViT-S/16 fine-tuned on full face images, 10 MST outputs."""
from __future__ import annotations

import timm
import torch.nn as nn


def build_model(arch: str = "vit_small_patch16_224", pretrained: bool = True, num_classes: int = 10,
                finetune: str = "full", unfreeze_last_blocks: int = 2, drop_path: float = 0.0) -> nn.Module:
    """finetune: 'full' (paper's best) | 'partial' (last N blocks + head) | 'linear' (head only).

    `pretrained=True` downloads timm's default ImageNet weights for the arch. The paper only says
    'standard ViT-S/16'; the exact checkpoint is an assumption (timm default = augreg in21k->in1k).
    """
    kw = {"drop_path_rate": drop_path} if drop_path > 0 else {}
    model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, **kw)
    if finetune == "full":
        return model
    for p in model.parameters():
        p.requires_grad = False
    head = model.get_classifier()
    for p in head.parameters():
        p.requires_grad = True
    if finetune == "partial":
        for blk in list(model.blocks)[-unfreeze_last_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in model.norm.parameters():
            p.requires_grad = True
    elif finetune != "linear":
        raise ValueError(f"unknown finetune mode '{finetune}'")
    return model
