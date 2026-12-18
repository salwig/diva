# Copyright (C) 2026 Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

import numpy as np

import torch
from torch.utils.data import Dataset


class DatasetWrapper(Dataset):
    def __init__(self, dataset: np.ndarray | Dataset, transform=None):
        if not isinstance(dataset, (np.ndarray, Dataset)):
            raise TypeError("dataset must be a numpy array or torch Dataset")
        self.dataset = dataset
        self.transform = getattr(dataset, "transform", None) or transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        X = self.dataset[idx]

        if isinstance(X, (tuple, list)):
            X = X[0]

        if self.transform is not None:
            X = self.transform(X)

        return X


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
