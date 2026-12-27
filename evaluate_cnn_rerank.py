"""Évalue le reclassement des signatures CNN par le score de catégorie."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cnn_search import blend_scores, category_scores
from compare_external import load_queries, measure
from retrieval_protocol import split_indices
from train_cnn import CUTOFFS, describe, load_checkpoint, load_images, load_reference, prepare_pixels


ROOT = Path(__file__).resolve().parent
WEIGHTS = (0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95)


def rerank(visual, categories, weight, k):
    scores = blend_scores(visual, categories, weight)
    return scores.topk(k, dim=1).indices


def precision(ranks, expected, gallery_labels, cutoffs):
    matches = gallery_labels[ranks] == expected[:, None]
    return {k: matches[:, :k].float().mean().item() for k in cutoffs}


@torch.inference_mode()
def evaluate(args, device):
    paths, classes, labels = load_reference(args.data_dir / "index_caltech101.npz")
    validation, test, gallery = split_indices(labels)
    queries = load_queries(args.manifest, args.photos)
    unknown = {item["category"] for item, _, _ in queries}.difference(classes)
    if unknown:
        raise ValueError(f"Catégories externes absentes de la galerie : {sorted(unknown)}")

    model = load_checkpoint(args.checkpoint, classes, device)
    print(f"{len(gallery)} images de galerie, {len(validation)} requêtes de validation, "
          f"{len(test)} requêtes de test et {len(queries) // 2} photos externes.", flush=True)
    images = load_images(paths, args.data_dir / "101_ObjectCategories", device)
    gallery_embeddings, _ = describe(model, images, torch.as_tensor(gallery, device=device), 64)
    gallery_labels = torch.as_tensor(labels[gallery], device=device)

    val_embeddings, val_logits = describe(model, images, torch.as_tensor(validation, device=device), 64)
    val_visual = (1 + val_embeddings @ gallery_embeddings.T) / 2
    val_categories = category_scores(val_logits, gallery_labels)
    val_expected = torch.as_tensor(labels[validation], device=device)
    validation_scores = {}
    for weight in WEIGHTS:
        ranks = rerank(val_visual, val_categories, weight, 3)
        validation_scores[weight] = precision(ranks, val_expected, gallery_labels, (3,))[3]
        print(f"Validation | poids catégorie {weight:>5.0%} | P@3 {validation_scores[weight]:.2%}", flush=True)

    weight = max(WEIGHTS, key=validation_scores.__getitem__)
    print(f"Poids retenu sur validation : {weight:.0%}.", flush=True)
    test_embeddings, test_logits = describe(model, images, torch.as_tensor(test, device=device), 64)
    test_visual = (1 + test_embeddings @ gallery_embeddings.T) / 2
    test_categories = category_scores(test_logits, gallery_labels)
    test_expected = torch.as_tensor(labels[test], device=device)

    methods = {"CNN": 0, "CNN + catégorie": weight}
    test_scores = {}
    for name, class_weight in methods.items():
        ranks = rerank(test_visual, test_categories, class_weight, max(CUTOFFS))
        metrics = precision(ranks, test_expected, gallery_labels, CUTOFFS)
        test_scores[name] = metrics
        print(f"Test | {name:<16} | " + " | ".join(f"P@{k} {score:.2%}" for k, score in metrics.items()), flush=True)

    del images
    query_images = torch.as_tensor(np.stack([prepare_pixels(image) for _, _, image in queries]), device=device)
    embeddings, logits = describe(model, query_images, torch.arange(len(queries), device=device), 64)
    external_visual = (1 + embeddings @ gallery_embeddings.T) / 2
    external_categories = category_scores(logits, gallery_labels)
    rankings = {
        name: rerank(external_visual, external_categories, class_weight, 3).cpu().numpy()
        for name, class_weight in methods.items()
    }
    external = measure(queries, rankings, paths[gallery], classes[labels[gallery]])
    for variant, scores in external["synthèse"].items():
        for name, metrics in scores.items():
            print(f"Externe | {variant:<9} | {name:<16} | P@3 {metrics['p3']:.2%}"
                  f" | au moins un {metrics['au_moins_un']}/{external['photos']}", flush=True)

    return {"poids_catégorie": weight, "validation_p3": validation_scores,
            "test": test_scores, "externe": external}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Index et galerie Caltech-101.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "data" / "cnn_caltech101.pt")
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks" / "requetes_externes_16.json")
    parser.add_argument("--photos", type=Path, default=ROOT / "data" / "requetes_externes")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "reclassement_cnn.json")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.exit(1, "Le benchmark CNN requiert CUDA et BF16.\n")
    torch.set_num_threads(1)
    device = torch.device("cuda")
    print(f"PyTorch {torch.__version__} | {torch.cuda.get_device_name(device)}", flush=True)
    start = perf_counter()
    report = evaluate(args, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Résultats enregistrés dans {args.output} après {perf_counter() - start:.1f} s.", flush=True)


if __name__ == "__main__":
    main()

