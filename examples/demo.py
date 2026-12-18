# Copyright (C) 2026 Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

import numpy as np

from utils import (
    draw_labels,
    compute_topk_accuracy,
    get_cifar10,
    get_cifar100,
    get_stl10,
    get_imagenet,
)
from diva import DIVA

datasets = {
    "cifar10": get_cifar10,
    "cifar100": get_cifar100,
    "stl10": get_stl10,
    "imagenet": get_imagenet,
}
min_label_sizes = {
    "cifar10": 10,
    "cifar100": 100,
    "stl10": 10,
    "imagenet": 1000,
}


if __name__ == "__main__":

    ############# Settings ############

    dataset_name = "cifar10"
    C = 1000  # number of components
    Nl = 100  # total number of labeled data points
    backbone = "dinov2_vits14"  # DINO backbone

    imagenet_path = "/path/to/imagenet"  # path to ImageNet

    ###################################

    seed = 100  # for random number generation

    rng = np.random.default_rng(seed)

    assert (
        dataset_name in datasets.keys()
    ), f"Unknown dataset '{dataset_name}'. Available datasets: {', '.join(datasets.keys())}."
    assert (
        Nl >= min_label_sizes[dataset_name]
    ), f"Number of labeled data points must be at least {min_label_sizes[dataset_name]} for {dataset_name}."

    kwargs = {"root": imagenet_path} if dataset_name == "imagenet" else {}
    dataset = datasets[dataset_name](**kwargs)
    labels = {dset: np.array(dataset[dset].targets) for dset in dataset.keys()}

    label_names = np.unique(labels["train"])
    label_names = label_names[label_names != -1]

    label_train = draw_labels(
        labels["train"], label_names, Nl, even_labels=True, rng=rng
    )

    model = DIVA(C=C, backbone=backbone)
    model.embed_fit_predict(dataset["train"], label_train, rng=rng, return_soft=True)
    predicted_labels_test, soft_labels_test = model.embed_predict_inductive(
        dataset["test"], return_soft=True
    )

    acc_test = np.mean(predicted_labels_test == labels["test"])
    top5_acc_test = compute_topk_accuracy(soft_labels_test, labels["test"], k=5)

    print(
        f"DIVA ({dataset_name}): Top-1 Error Test {(1-acc_test)*100:.2f}%, Top-5 Error Test {(1-top5_acc_test)*100:.2f}%"
    )
