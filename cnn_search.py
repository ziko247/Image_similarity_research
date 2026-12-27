"""Index et moteur de recherche du CNN entraîné sur Caltech-101."""

from hashlib import file_digest
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from train_cnn import EMBEDDING_SIZE, describe, load_checkpoint, load_images, load_reference, prepare_pixels


CHECKPOINT_FILENAME = "cnn_caltech101.pt"
INDEX_FILENAME = "index_cnn_caltech101.npz"
CATEGORY_WEIGHT = 0.50


def checkpoint_digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read_index(index_path, expected_digest):
    with np.load(index_path, allow_pickle=False) as archive:
        paths = archive["chemins"]
        categories = archive["categories"]
        embeddings = archive["signatures"]
        digest = archive["poids_sha256"].item()

    if digest != expected_digest:
        raise ValueError("L’index CNN a été construit avec un autre fichier de poids.")
    n = paths.size
    if n < 3 or paths.shape != (n,) or categories.shape != (n,) or embeddings.shape != (n, EMBEDDING_SIZE):
        raise ValueError("Format d’index CNN invalide.")
    if paths.dtype.kind != "U" or categories.dtype.kind != "U" or len(np.unique(paths)) != n:
        raise ValueError("Chemins ou catégories invalides dans l’index CNN.")
    if embeddings.dtype != np.float32 or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-4):
        raise ValueError("Les signatures de l’index CNN doivent être des vecteurs unitaires float32.")
    return paths, categories, embeddings


@torch.inference_mode()
def build_cnn_index(data_dir):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("La construction de l’index CNN requiert CUDA et BF16.")
    torch.set_num_threads(1)

    started = perf_counter()
    device = torch.device("cuda")
    paths, classes, labels = load_reference(data_dir / "index_caltech101.npz")
    checkpoint_path = data_dir / CHECKPOINT_FILENAME
    digest = checkpoint_digest(checkpoint_path)
    model = load_checkpoint(checkpoint_path, classes, device)
    print(f"Indexation de {len(paths)} images sur {torch.cuda.get_device_name(device)}.", flush=True)
    images = load_images(paths, data_dir / "101_ObjectCategories", device)
    embeddings, _ = describe(model, images, torch.arange(len(paths), device=device), 64)

    output = data_dir / INDEX_FILENAME
    temporary = output.with_suffix(f".{uuid4().hex}.npz")
    try:
        np.savez_compressed(temporary, chemins=paths, categories=classes[labels],
                            signatures=embeddings.cpu().numpy(), poids_sha256=digest)
        read_index(temporary, checkpoint_digest(checkpoint_path))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{len(paths)} signatures enregistrées en {perf_counter() - started:.1f} s.")
    print(output)


def load_cnn_search(index_path, checkpoint_path):
    paths, categories, embeddings = read_index(index_path, checkpoint_digest(checkpoint_path))
    classes, labels = np.unique(categories, return_inverse=True)
    gpu = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    device = torch.device("cuda" if gpu else "cpu")
    if not gpu:
        torch.set_num_threads(1)

    model = load_checkpoint(checkpoint_path, classes, device)
    return paths, categories, model, torch.as_tensor(embeddings, device=device), torch.as_tensor(labels, device=device)


def category_scores(logits, gallery_labels):
    """Ramène les scores par catégorie à [0, 1] pour chaque requête."""
    relative = logits - logits.amin(dim=1, keepdim=True)
    spread = relative.amax(dim=1, keepdim=True)
    scaled = relative / torch.where(spread > 0, spread, 1)
    return scaled[:, gallery_labels]


def blend_scores(visual, categories, weight):
    return (1 - weight) * visual + weight * categories


@torch.inference_mode()
def search_cnn(image, model, gallery_embeddings, gallery_labels):
    device = gallery_embeddings.device
    pixels = torch.tensor(prepare_pixels(image), device=device).unsqueeze(0)
    signatures, logits = describe(model, pixels, torch.arange(1, device=device), 1)
    visual = (1 + signatures @ gallery_embeddings.T) / 2
    category = category_scores(logits, gallery_labels)
    scores = blend_scores(visual, category, CATEGORY_WEIGHT)[0]
    return scores.topk(3).indices.cpu().numpy(), (1 - scores).cpu().numpy()

