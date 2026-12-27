"""Compare le classement HSV + LBP + HOG à un classement guidé par un SVM."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from image_search import SHAPE_WEIGHT, load_index
from retrieval_protocol import split_indices


def baseline_distances(colors, textures, contours, queries, gallery):
    def distance(features):
        overlap = features[queries] @ features[gallery].T
        return np.sqrt(np.clip(1 - overlap, 0, 1))

    histograms = (distance(colors) + distance(textures)) / 2
    return (1 - SHAPE_WEIGHT) * histograms + SHAPE_WEIGHT * distance(contours)


def class_penalty(margins, gallery_class_indices):
    """Ramène les marges à une pénalité relative entre 0 et 1 par requête."""
    high = margins.max(axis=1, keepdims=True)
    spread = high - margins.min(axis=1, keepdims=True)
    penalties = np.divide(high - margins, spread, out=np.zeros_like(margins), where=spread > 0)
    return penalties[:, gallery_class_indices]


def precision_at(distances, gallery_labels, query_labels, k):
    if not 1 <= k <= len(gallery_labels):
        raise ValueError("La galerie contient moins de k résultats.")
    ranks = np.argsort(distances, axis=1, kind="stable")[:, :k]
    return float((gallery_labels[ranks] == query_labels[:, None]).mean())


def benchmark(index_path):
    paths, categories, colors, textures, contours = load_index(index_path, include_shapes=True)
    if contours is None:
        raise ValueError("L’index ne contient pas HOG. Reconstruis-le avec python build_index.py.")
    if len(np.unique(paths)) != len(paths):
        raise ValueError("L’index contient des chemins dupliqués.")

    classes, labels = np.unique(categories, return_inverse=True)
    if len(classes) < 3:
        raise ValueError("Le benchmark requiert au moins trois catégories.")

    validation, test, gallery = split_indices(labels)
    gallery_labels = labels[gallery]
    print(f"{len(classes)} catégories, {len(gallery)} images d’entraînement et de galerie, "
          f"{len(validation)} requêtes de validation, {len(test)} requêtes de test.", flush=True)

    # La racine des histogrammes sert à la fois à Hellinger et aux entrées du SVM.
    colors = np.sqrt(colors)
    textures = np.sqrt(textures)
    features = np.concatenate((colors, textures, contours), axis=1)
    x_train, y_train = features[gallery], labels[gallery]
    val_baseline = baseline_distances(colors, textures, contours, validation, gallery)
    val_p3 = precision_at(val_baseline, gallery_labels, labels[validation], 3)
    print(f"Validation HSV + LBP + HOG : P@3 {val_p3:.2%}", flush=True)

    best_score = -1.0
    for regularization in (0.1, 1.0, 10.0):
        svm = LinearSVC(C=regularization, class_weight="balanced", max_iter=3000, random_state=42)
        svm.fit(x_train, y_train)
        val_margins = svm.decision_function(features[validation])
        # Les étiquettes sont des indices de classes. Chercher leur colonne dans le SVM.
        class_columns = np.searchsorted(svm.classes_, gallery_labels)
        penalties = class_penalty(val_margins, class_columns)

        for weight in (0.25, 0.50, 0.75, 0.90, 0.95):
            distances = (1 - weight) * val_baseline + weight * penalties
            score = precision_at(distances, gallery_labels, labels[validation], 3)
            if score > best_score:
                best_model, best_c, best_weight, best_score = svm, regularization, weight, score
        print(f"Validation C={regularization:g} terminée, meilleur P@3 {best_score:.2%}", flush=True)

    print(f"Réglage retenu sur validation : C={best_c:g}, poids SVM={best_weight:.0%}, "
          f"P@3 {best_score:.2%}.", flush=True)

    test_baseline = baseline_distances(colors, textures, contours, test, gallery)
    test_margins = best_model.decision_function(features[test])
    class_columns = np.searchsorted(best_model.classes_, gallery_labels)
    test_svm = (1 - best_weight) * test_baseline + best_weight * class_penalty(test_margins, class_columns)
    print(f"Classification SVM seule, exactitude top 1 sur le test : "
          f"{(best_model.predict(features[test]) == labels[test]).mean():.2%}.")
    for name, distances in (("HSV + LBP + HOG", test_baseline), ("HSV + LBP + HOG + SVM", test_svm)):
        results = [precision_at(distances, gallery_labels, labels[test], k) for k in (3, 5, 10)]
        print(f"{name:24} P@3 {results[0]:.2%}   P@5 {results[1]:.2%}   P@10 {results[2]:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index", type=Path,
        default=Path(__file__).resolve().parent / "data" / "index_caltech101.npz",
        help="Archive classique contenant les signatures HSV, LBP et HOG.",
    )
    args = parser.parse_args()
    if not args.index.is_file():
        parser.exit(1, f"Index introuvable : {args.index}. Lance python build_index.py.\n")

    print(f"SVM linéaire sur CPU, bibliothèques numériques limitées à un thread (scikit-learn {sklearn_version}).",
          flush=True)
    start = perf_counter()
    with threadpool_limits(limits=1):
        benchmark(args.index)
    print(f"Durée totale : {perf_counter() - start:.1f} s.")


if __name__ == "__main__":
    main()
