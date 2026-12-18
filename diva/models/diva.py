# Copyright (C) 2026 Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import torch
import numpy as np
import numpy.typing as npt

from torch.utils.data import Dataset
from pathlib import Path

from .dino import DINOv2, DINOv3
from gssl import vMFAGLens

DIVAPATH = Path(__file__).resolve().parent.parent


class DIVA(vMFAGLens):
    def __init__(
        self,
        C: int,
        backbone: str = "dinov3_vits16",
        H: int = 5,
        ensemble_size: int = 8,
        init_prior: list[npt.NDArray] | str = "flat",
        init_means: list[npt.NDArray] | str = "random",
        init_A: list[npt.NDArray] | str = "uniform",
        init_variance: list[npt.NDArray] | str = "data_variance",
        reg_covar: float = 1e-6,
        path=f"{DIVAPATH}/extern/dinov3",
        weights_path=f"{DIVAPATH}/extern/weights",
        device: str | None = None,
    ):
        assert any(name in backbone for name in ("dinov2", "dinov3"))
        self.embedder = (
            DINOv2(backbone=backbone, device=device)
            if "dinov2" in backbone
            else DINOv3(
                backbone=backbone, path=path, weights_path=weights_path, device=device
            )
        )
        D = self.embedder.get_dim()
        super().__init__(
            C=C,
            D=D,
            H=H,
            ensemble_size=ensemble_size,
            init_prior=init_prior,
            init_means=init_means,
            init_A=init_A,
            init_variance=init_variance,
            reg_covar=reg_covar,
        )

    def embed(
        self,
        dataset: Dataset | npt.NDArray,
        batch_size: int = 256,
        num_workers: int = 4,
        scale: float = 100.0,
        verbose: bool = False,
    ):
        embeddings = self.embedder.embed(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            verbose=verbose,
        )
        return embeddings.to(torch.float64).numpy() * scale

    def embed_predict_inductive(
        self,
        dataset: Dataset | npt.NDArray,
        batch_size: int = 256,
        num_workers: int = 12,
        T: float | None = None,
        class_norm: bool = True,
        return_soft: bool = False,
        device: str = "cpu",
        verbose: bool = False,
    ):
        """
        Performs label prediction on unseen data.

        Parameters
        ----------
        X : npt.NDArray
            The input data.
        T : float, optional
            Temperature. Defaults to a temperature based in the data dimensionality.
        class_norm : bool, optional
            Whether to normalize imbalanced skewed class distributions. Defaults to True.
        batch_size : int, optional
            Number of samples processed per batch by the inference model. If None, the samples are processed using the default batch size.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.
        device : str, optional
            Device used by the inference model, e.g. 'cpu' or 'cuda'. Defaults to 'cpu'.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        soft_labels : npt.NDArray, optional
            Aggregated soft class labels for all input samples.
            Only returned if `return_soft` is True.

        Notes
        -----
        The `compute_soft_class_matrix` or `predict` method must be called before using `predict_inductive`.
        """
        embeddings = self.embed(
            dataset, batch_size=batch_size, num_workers=num_workers, verbose=verbose
        )
        return self.predict_inductive(
            X=embeddings,
            T=T,
            class_norm=class_norm,
            batch_size=batch_size,
            return_soft=return_soft,
            device=device,
        )

    def embed_fit_predict(
        self,
        dataset: Dataset | npt.NDArray,
        label_train: npt.NDArray,
        batch_size: int = 256,
        num_workers: int = 12,
        C_prime: int = 3,
        G: int = 15,
        E: int = 1,
        eps: list[float] | float = [1.0e-4, 1.0e-4],
        limit: list[int] | int | None = None,
        label_size: int | None = None,
        K: int | None = None,
        T: float | None = None,
        gamma: float = 1.0,
        cg_rtol: float = 1e-6,
        cg_maxiter: int = 20,
        class_norm: bool = True,
        min_edge_weight: float = 1e-4,
        return_soft: bool = False,
        indices: npt.NDArray | None = None,
        use_pretrainer: bool | None = None,
        rng: np.random.generator | int | None = None,
        verbose: bool = False,
    ):
        """
        Fits the model and predicts the labels for each sample.

        Convenience method; equivalent to calling `fit` followed by `predict`.

        Parameters
        ----------
        X : npt.NDArray
            The input data.
        label_train : npt.NDArray
            The array of training labels, with `-1` indicating unlabeled instances.
        C_prime : int, optional
            Number of non-zeros in truncated posterior for variational EM training. Defaults to 3.
        G : int, optional
            Component neighborhood size.. Defaults to 15.
        E : int, optional
           Number of randomly added components. Defaults to 1.
        eps : list[float] or float, optional
            Convergence threshold(s). If a single value is provided, it is applied to both warm-up
            and EM iterations. If a list of two values is provided, the first value is used for
            warm-up iterations and the second value for EM iterations. Defaults to [1.0e-4, 1.0e-4].
        limit : list[int], int, optional
            Limit for the number of iterations. If a single value is provided, it is applied to both warm-up
            and EM iterations. If a list of two values is provided, the first value is used for
            warm-up iterations and the second value for EM iterations. Defaults to None.
        label_size : int, optional
            Number of labeled samples. If None, it will be inferred from `label_train`.
        K : int, optional
            Number of unique labels or label classes. If None, it will be inferred from `label_train`.
        T : float, optional
            Temperature. Defaults to a temperature based in the data dimensionality.
        gamma : float, optional
            Regularization parameter for label propagation. Defaults to 1.0.
        cg_rtol : float, optional
            Relative tolerance for conjugate gradient. Defaults to 1e-6.
        cg_maxiter : int, optional
            Maximum number of iterations for conjugate gradient. Defaults to 20.
        class_norm : bool, optional
            Whether to normalize imbalanced skewed class distributions. Defaults to True.
        min_edge_weight : float, optional
            Minimum weight of an edge in the graph. Smaller weights get clamped to this value. Defaults to 1e-4.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.
        indices : npt.NDArray, optional
            Indices of data points uses as seeds. Used for initializing the K-sets and component
            neighborhood. Defaults to None.
        rng : np.random.generator or int, optional
            Random number generator or seed. Defaults to None.
        verbose : bool, optional
            Whether to print verbose output during the process. Defaults to False.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        soft_labels : npt.NDArray, optional
            Aggregated soft class labels for all input samples.
            Only returned if `return_soft` is True.
        """

        embeddings = self.embed(
            dataset, batch_size=batch_size, num_workers=num_workers, verbose=verbose
        )
        return self.fit_predict(
            X=embeddings,
            label_train=label_train,
            C_prime=C_prime,
            G=G,
            E=E,
            eps=eps,
            limit=limit,
            label_size=label_size,
            K=K,
            T=T,
            gamma=gamma,
            cg_rtol=cg_rtol,
            cg_maxiter=cg_maxiter,
            class_norm=class_norm,
            min_edge_weight=min_edge_weight,
            return_soft=return_soft,
            indices=indices,
            use_pretrainer=use_pretrainer,
            rng=rng,
            verbose=verbose,
        )
