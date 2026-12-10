from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split

from .binary_logistic import BinaryLogistic
from .multiclass import SoftmaxRegression
from .preprocessing import augment_bias, fit_standardizer, standardize

TASKS = ("digits_binary", "digits_multiclass", "breast_cancer", "wine")


@dataclass(frozen=True)
class TaskData:
    name: str
    X_train: np.ndarray
    X_validation: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    classes: np.ndarray

    @property
    def n_classes(self):
        return len(self.classes)

    def objective(self, lam):
        if self.n_classes == 2:
            return BinaryLogistic(self.X_train, self.y_train, lam)
        return SoftmaxRegression(self.X_train, self.y_train, lam)

    def metadata(self):
        return {
            "task": self.name,
            "features": self.X_train.shape[1] - 1,
            "augmented_features": self.X_train.shape[1],
            "classes": self.classes.tolist(),
            "sizes": {
                name: len(getattr(self, "y_" + name))
                for name in ("train", "validation", "test")
            },
            "class_counts": {
                name: np.bincount(
                    getattr(self, "y_" + name), minlength=self.n_classes
                ).tolist()
                for name in ("train", "validation", "test")
            },
            "train_indices": self.train_indices.tolist(),
            "validation_indices": self.validation_indices.tolist(),
            "test_indices": self.test_indices.tolist(),
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
        }


def prepare_task(name, *, seed=42, test_fraction=0.2, validation_fraction=0.2):
    if name not in TASKS:
        raise ValueError(f"unknown task {name}; choose from {TASKS}")
    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1 - test_fraction:
        raise ValueError(
            "test/validation fractions must be positive and leave training data"
        )
    if name.startswith("digits"):
        dataset = load_digits()
    elif name == "wine":
        dataset = load_wine()
    else:
        dataset = load_breast_cancer()
    X, y = dataset.data, dataset.target
    indices = np.arange(len(y))
    if name == "digits_binary":
        indices = indices[y < 2]
        X, y = X[indices], y[indices]
    classes, y = np.unique(y, return_inverse=True)
    remaining, test = train_test_split(
        np.arange(len(y)), test_size=test_fraction, stratify=y, random_state=seed
    )
    train, validation = train_test_split(
        remaining,
        test_size=validation_fraction / (1 - test_fraction),
        stratify=y[remaining],
        random_state=seed,
    )
    means, stds = fit_standardizer(X[train].tolist())

    def transform(partition):
        return np.asarray(
            augment_bias(standardize(X[partition].tolist(), means, stds)), dtype=float
        )

    return TaskData(
        name,
        transform(train),
        transform(validation),
        transform(test),
        y[train],
        y[validation],
        y[test],
        indices[train],
        indices[validation],
        indices[test],
        np.asarray(means),
        np.asarray(stds),
        classes,
    )
