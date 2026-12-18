# Copyright (C) 2026 Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

# pip install .
# pip install -e .
import os
from setuptools import setup, find_packages

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
setup(
    name="diva",
    version="0.1",
    packages=find_packages(),
    zip_safe=False,
    install_requires=[
        "tqdm",
        "datasets",
        "torchmetrics",
        "torchvision",
        "termcolor",
        f"gssl @ file://{PKG_DIR}/diva/extern/gssl",
    ],
)
