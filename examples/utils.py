# Copyright (C) 2026 Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

import os
import numpy as np
import torchvision

from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset
from datasets import load_dataset


class STL10Dataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
        self.targets = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


class ImageNetValidationDataset(Dataset):

    def __init__(self, root):
        self.root = os.path.join(root, "val")
        devkit = os.path.join(root, "ILSVRC2012_devkit_t12", "data")

        # Train classes (WNIDs)
        train_dir = os.path.join(root, "train")
        train_classes = sorted(
            d
            for d in os.listdir(train_dir)
            if os.path.isdir(os.path.join(train_dir, d))
        )
        wnid_to_idx = {wnid: i for i, wnid in enumerate(train_classes)}

        # Validation images
        self.images = sorted(
            f
            for f in os.listdir(self.root)
            if f.lower().endswith((".jpeg", ".jpg", ".png"))
        )

        # Ground-truth labels
        with open(os.path.join(devkit, "ILSVRC2012_validation_ground_truth.txt")) as f:
            annotations = [int(line) for line in f]

        # ImageNet ID -> WNID
        synsets = loadmat(os.path.join(devkit, "meta.mat"))["synsets"]
        id_to_wnid = {
            int(s["ILSVRC2012_ID"][0, 0]): str(s["WNID"][0])
            for s in synsets[:, 0]
            if int(s["ILSVRC2012_ID"][0, 0]) > 0
        }

        # Map validation labels to train indices
        self.targets = np.array(
            [wnid_to_idx[id_to_wnid[label]] for label in annotations]
        )
        self.labels = self.targets

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = os.path.join(self.root, self.images[idx])

        image = Image.open(image_path).convert("RGB")
        label = self.labels[idx]

        return image, label


def get_cifar10():
    return {
        "train": torchvision.datasets.CIFAR10(root="./data", train=True, download=True),
        "test": torchvision.datasets.CIFAR10(root="./data", train=False, download=True),
    }


def get_cifar100():
    return {
        "train": torchvision.datasets.CIFAR100(
            root="./data", train=True, download=True
        ),
        "test": torchvision.datasets.CIFAR100(
            root="./data", train=False, download=True
        ),
    }


def get_stl10():
    # Login using e.g. `huggingface-cli login` to access this dataset
    ds = load_dataset("Shu1L0n9/CleanSTL-10")
    return {
        "train": STL10Dataset(
            np.concatenate(
                [
                    np.array(ds["train_labeled"]["png"]),
                    np.array(ds["train_unlabeled"]["png"]),
                ],
                axis=0,
            ),
            np.concatenate(
                [
                    np.array(ds["train_labeled"]["cls"]),
                    np.array(ds["train_unlabeled"]["cls"]),
                ],
                axis=0,
            ),
        ),
        "test": STL10Dataset(np.array(ds["test"]["png"]), np.array(ds["test"]["cls"])),
    }


def get_imagenet(root: str):
    return {
        "train": torchvision.datasets.ImageNet(root=root, split="train"),
        "test": ImageNetValidationDataset(
            root=root,
        ),
    }


def draw_labels(
    labels, label_names, label_size, even_labels=False, use_labels_until=None, rng=None
):
    rng = np.random.default_rng(rng)
    N = len(labels)
    if not (
        (0 <= label_size <= 1)
        or (
            isinstance(label_size, (int, float))
            and label_size == int(label_size)
            and 0 <= label_size <= N
        )
    ):
        raise ValueError(
            f"Value must be in the range [0, 1] or be a non-negative integer <= {N}."
        )
    label_size = int(label_size * N) if label_size < 1 else label_size

    use_labels_until = N if use_labels_until is None else use_labels_until
    assert use_labels_until <= N

    train_labels = np.zeros(N, dtype=np.int64) - 1
    if even_labels:
        number_label_names = len(label_names)

        labels_per_class = np.repeat(
            int(label_size / number_label_names), number_label_names
        )
        random_labels = int(label_size % number_label_names)

        labels_per_class[
            rng.choice(label_names, size=random_labels, replace=False)
        ] += 1
        assert labels_per_class.sum() == label_size

        sorted_ind = {
            l: np.where(labels[:use_labels_until] == l)[0] for l in label_names
        }

        for (label, indices), label_per_class in zip(
            sorted_ind.items(), labels_per_class
        ):
            train_labels[rng.choice(indices, size=label_per_class, replace=False)] = (
                label
            )
        assert len(np.nonzero(train_labels + 1)[0]) == label_size
    else:
        indices = rng.choice(np.arange(N), size=label_size, replace=False)
        train_labels[indices] = labels[indices]

    return train_labels


def compute_topk_accuracy(soft_labels, gt_labels, k=5):
    topk = np.argpartition(soft_labels, -k, axis=1)[:, -k:]
    return (topk == gt_labels[:, None]).any(axis=1).mean()
