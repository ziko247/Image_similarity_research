"""Découpage de référence des expériences sur Caltech-101."""

import numpy as np


def split_indices(labels):
    """Conserve le découpage de référence avec la graine 42."""
    rng = np.random.default_rng(42)
    validation, test, gallery = [], [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) < 11:
            raise ValueError(f"La catégorie {label!r} doit contenir au moins 11 images.")
        validation.extend(indices[:5])
        test.extend(indices[5:10])
        gallery.extend(indices[10:])
    return np.array(validation), np.array(test), np.sort(gallery)
