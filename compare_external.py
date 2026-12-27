"""Compare le SVM et le CNN sur les mêmes photos externes et leurs recadrages."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from image_search import SHAPE_WEIGHT, load_index, prepare_query, shape_signature, signatures
from retrieval_protocol import split_indices
from train_cnn import describe, load_checkpoint, load_images, prepare_pixels


ROOT = Path(__file__).resolve().parent
TOP_K = 3


def load_queries(manifest, photos):
    queries = []
    for item in json.loads(manifest.read_text(encoding="utf-8")):
        with Image.open(photos / item["file"]) as source:
            image = prepare_query(source)
        if image is None:
            raise ValueError(f"Image transparente dans le manifeste : {item['file']}")
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        x1, y1, x2, y2 = item["box"]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"Coordonnées relatives invalides : {item['file']}")
        box = tuple(round(coordinate * size) for coordinate, size in
                    zip((x1, y1, x2, y2), (*image.size, *image.size)))
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError(f"Le recadrage est vide : {item['file']}")
        queries.extend(((item, "entière", image), (item, "recadrée", image.crop(box))))
    if not queries:
        raise ValueError("Le manifeste ne contient aucune photo.")
    return queries


def svm_rankings(queries, categories, colors, textures, shapes):
    from sklearn.svm import LinearSVC

    from evaluate_svm import class_penalty

    # Le modèle et le poids proviennent de la validation Caltech-101.
    colors, textures = np.sqrt(colors), np.sqrt(textures)
    features = np.concatenate((colors, textures, shapes), axis=1)
    svm = LinearSVC(C=1, class_weight="balanced", max_iter=3000, random_state=42)
    svm.fit(features, categories)
    gallery_columns = np.searchsorted(svm.classes_, categories)
    rankings = []
    for _, _, image in queries:
        hsv, lbp = signatures(image)
        hog = shape_signature(image)
        # Même distance de référence que dans evaluate_svm.py.
        hsv_distance = np.sqrt(np.clip(1 - colors @ np.sqrt(hsv), 0, 1))
        lbp_distance = np.sqrt(np.clip(1 - textures @ np.sqrt(lbp), 0, 1))
        hog_distance = np.sqrt(np.clip(1 - shapes @ hog, 0, 1))
        baseline = (1 - SHAPE_WEIGHT) * (hsv_distance + lbp_distance) / 2 + SHAPE_WEIGHT * hog_distance
        query_features = np.concatenate((np.sqrt(hsv), np.sqrt(lbp), hog))[None, :]
        margins = svm.decision_function(query_features)
        distances = 0.25 * baseline + 0.75 * class_penalty(margins, gallery_columns)[0]
        rankings.append(np.argsort(distances, kind="stable")[:TOP_K])
    return np.stack(rankings)


@torch.inference_mode()
def cnn_rankings(queries, classes, paths, image_root, checkpoint_path):
    device = torch.device("cuda")
    model = load_checkpoint(checkpoint_path, classes, device)
    gallery_images = load_images(paths, image_root, device)
    gallery_embeddings, _ = describe(model, gallery_images, torch.arange(len(paths), device=device), 64)
    query_pixels = torch.tensor(np.stack([prepare_pixels(image) for _, _, image in queries]), device=device)
    query_embeddings, _ = describe(model, query_pixels, torch.arange(len(queries), device=device), 64)
    similarities = query_embeddings @ gallery_embeddings.T
    return similarities.topk(TOP_K, dim=1).indices.cpu().numpy()


def measure(queries, rankings, paths, categories):
    rows = []
    for i, (item, variant, _) in enumerate(queries):
        expected = item["category"]
        row = {"photo": item["file"], "version": variant, "attendu": expected}
        for name, indices in rankings.items():
            top = indices[i]
            row[name] = [{"catégorie": str(categories[j]), "chemin": str(paths[j])} for j in top]
        rows.append(row)
    summary = {}
    for variant in ("entière", "recadrée"):
        subset = [row for row in rows if row["version"] == variant]
        summary[variant] = {}
        for name in rankings:
            matches = [[result["catégorie"] == row["attendu"] for result in row[name]] for row in subset]
            summary[variant][name] = {
                "p3": sum(sum(match) for match in matches) / (TOP_K * len(subset)),
                "top1": sum(match[0] for match in matches),
                "au_moins_un": sum(any(match) for match in matches),
            }
    return {"photos": len(queries) // 2, "synthèse": summary, "résultats": rows}


def main():
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Index et galerie Caltech-101.")
    parser.add_argument("--photos", type=Path, default=ROOT / "data" / "requetes_externes")
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks" / "requetes_externes.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "data" / "cnn_caltech101.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "comparaison_externe.json")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.exit(1, "La comparaison du CNN requiert CUDA et BF16.\n")
    torch.set_num_threads(1)

    queries = load_queries(args.manifest, args.photos)
    paths, categories, colors, textures, shapes = load_index(
        args.data_dir / "index_caltech101.npz", include_shapes=True,
    )
    if shapes is None:
        parser.error("L’index Caltech-101 doit contenir HOG.")
    classes, labels = np.unique(categories, return_inverse=True)
    missing = {item["category"] for item, _, _ in queries}.difference(classes)
    if missing:
        parser.error(f"Catégories externes absentes de la galerie : {sorted(missing)}")
    _, _, gallery = split_indices(labels)
    print(f"{len(queries) // 2} photos, {len(gallery)} images de galerie. CNN sur {torch.cuda.get_device_name()}.",
          flush=True)
    with threadpool_limits(limits=1):
        svm = svm_rankings(queries, categories[gallery], colors[gallery], textures[gallery], shapes[gallery])
    cnn = cnn_rankings(queries, classes, paths[gallery], args.data_dir / "101_ObjectCategories", args.checkpoint)
    metrics = measure(queries, {"SVM": svm, "CNN": cnn}, paths[gallery], categories[gallery])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for version, methods in metrics["synthèse"].items():
        for name, scores in methods.items():
            print(f"{version:<9} {name}  P@3 {scores['p3']:.2%}"
                  f" | top 1 {scores['top1']}/{metrics['photos']}"
                  f" | au moins un {scores['au_moins_un']}/{metrics['photos']}")


if __name__ == "__main__":
    main()

