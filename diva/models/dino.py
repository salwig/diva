# Copyright (C) 2026 Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

import os
import torch
from torch import Tensor
from tqdm import tqdm
from pathlib import Path

import numpy.typing as npt
import torch.nn.functional as F

from torch.utils.data import DataLoader, Dataset
from ..utils.utils import DatasetWrapper, get_device
from ..utils.transforms import make_classification_eval_transform, make_dinov3_transform

DIVAPATH = Path(__file__).resolve().parent.parent


DINOv3_WEIGHTS = {
    "dinov3_vits16": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "dinov3_vits16plus": "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
    "dinov3_vitb16": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "dinov3_vitl16": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    "dinov3_vith16plus": "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth",
    "dinov3_vit7b16": "dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth",
    "dinov3_convnext_tiny": "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth",
    "dinov3_convnext_small": "dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth",
    "dinov3_convnext_base": "dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth",
    "dinov3_convnext_large": "dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth",
}


class Embedding:
    def __init__(self):
        pass

    def embed(
        self,
        dataset: Dataset | npt.NDArray,
        batch_size: int = 256,
        num_workers: int = 4,
        verbose: bool = False,
    ):
        dataset = DatasetWrapper(dataset, transform=self.get_default_transform())
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )
        return torch.cat(
            [self.forward(x) for x in tqdm(loader, disable=not verbose)], dim=0
        )

    def get_default_transform(self):
        pass

    def forward(self, x: Tensor):
        x = x.to(self.device)
        with torch.no_grad():
            cls_token = self.model(x)
            return F.normalize(cls_token, dim=1).cpu()


class DINOv2(Embedding):
    def __init__(self, backbone: str = "dinov2_vitl14", device: str | None = None):
        assert backbone in [
            "dinov2_vits14",
            "dinov2_vitb14",
            "dinov2_vitl14",
            "dinov2_vitg14",
        ]
        self.backbone = backbone
        self.model = torch.hub.load("facebookresearch/dinov2", backbone)

        self.device = device or get_device()
        self.model.to(self.device)
        self.model.eval()

    def get_default_transform(self):
        return make_classification_eval_transform()

    def get_dim(self):
        return {
            "dinov2_vits14": 384,
            "dinov2_vitb14": 768,
            "dinov2_vitl14": 1024,
            "dinov2_vitg14": 1536,
        }[self.backbone]


class DINOv3(Embedding):
    def __init__(
        self,
        backbone: str = "dinov3_vits16",
        path: str = f"{DIVAPATH}/extern/dinov3",
        weights_path: str = f"{DIVAPATH}/extern/weights",
        device: str | None = None,
    ):
        assert backbone in DINOv3_WEIGHTS.keys()
        weights_path += f"/{DINOv3_WEIGHTS[backbone]}"
        assert os.path.isfile(weights_path)

        self.backbone = backbone
        self.model = torch.hub.load(
            path, backbone, source="local", weights=weights_path
        )
        self.device = device or get_device()
        self.model.to(self.device)
        self.model.eval()

    def get_default_transform(self):
        return make_dinov3_transform()

    def get_dim(self):
        return {
            "dinov3_vits16": 384,
            "dinov3_vits16plus": 384,
            "dinov3_vitb16": 768,
            "dinov3_vitl16": 1024,
            "dinov3_vith16plus": 1280,
            "dinov3_vit7b16": 4096,
            "dinov3_convnext_tiny": 768,
            "dinov3_convnext_small": 768,
            "dinov3_convnext_base": 1024,
            "dinov3_convnext_large": 1536,
        }[self.backbone]
