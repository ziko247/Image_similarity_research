from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from image_search import load_index, shape_signature, signatures

DATA_DIR = Path(__file__).resolve().parent / "data"


def gallery_images(data_dir):
    base = data_dir / "101_ObjectCategories"
    paths = sorted(p for p in base.glob("*/*.jpg") if p.parent.name != "BACKGROUND_Google")
    if not paths:
        raise SystemExit(f"Aucun JPEG trouvé dans {base}. Extrais Caltech-101 à cet emplacement.")
    return base, paths


def build_index(data_dir):
    base, paths = gallery_images(data_dir)

    start = perf_counter()
    paths_kept, categories, colors, textures, shapes = [], [], [], [], []
    for i, path in enumerate(paths, 1):
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source)
                hsv, lbp = signatures(image)
                contours = shape_signature(image)
        except (OSError, ValueError) as error:
            print(f"Image ignorée : {path} ({error})")
        else:
            paths_kept.append(path.relative_to(base).as_posix())
            categories.append(path.parent.name)
            colors.append(hsv)
            textures.append(lbp)
            shapes.append(contours)
        if i % 1000 == 0:
            print(f"{i}/{len(paths)} images examinées", flush=True)

    if not paths_kept:
        raise SystemExit("Aucune image lisible. L’index existant a été conservé.")

    output = data_dir / "index_caltech101.npz"
    temp = output.with_suffix(f".{uuid4().hex}.npz")
    arrays = {
        "chemins": np.asarray(paths_kept),
        "categories": np.asarray(categories),
        "couleurs": np.asarray(colors, dtype=np.float32),
        "textures": np.asarray(textures, dtype=np.float32),
        "formes": np.asarray(shapes, dtype=np.float32),
    }
    try:
        np.savez_compressed(temp, **arrays)
        saved_arrays = load_index(temp, include_shapes=True)
        if not all(np.array_equal(saved, expected) for saved, expected in zip(saved_arrays, arrays.values())):
            raise OSError("La vérification de l’index temporaire a échoué.")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)

    count = len(paths_kept)
    print(f"{count} images indexées, {len(paths) - count} ignorées, {perf_counter() - start:.1f} s sur CPU.")
    print(output)


if __name__ == "__main__":
    parser = ArgumentParser(description="Construit l’index Caltech-101.")
    parser.add_argument("--cnn", action="store_true", help="Indexe la galerie avec le CNN entraîné.")
    args = parser.parse_args()
    if args.cnn:
        from cnn_search import build_cnn_index

        try:
            build_cnn_index(DATA_DIR)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            parser.exit(1, f"Indexation CNN impossible : {error}\n")
    else:
        build_index(DATA_DIR)
