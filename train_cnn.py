"""Entraîne un CNN sur Caltech-101 et évalue la recherche par similarité cosinus."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from retrieval_protocol import split_indices


IMAGE_SIZE = 128
SEED = 42
EMBEDDING_SIZE = 192
CUTOFFS = (3, 5, 10)
ROOT = Path(__file__).resolve().parent


class SmallCNN(nn.Module):
    """Apprend une signature et une tête de classification à partir des images."""

    def __init__(self, num_classes):
        super().__init__()
        blocks = []
        in_channels = 3
        for channels in (32, 64, 96, 160):
            blocks.extend((
                nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            in_channels = channels
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
        self.embedding = nn.Sequential(
            nn.Linear(in_channels * 4, EMBEDDING_SIZE, bias=False),
            nn.BatchNorm1d(EMBEDDING_SIZE),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(EMBEDDING_SIZE, num_classes))

    def forward(self, images):
        embeddings = self.embedding(self.features(images))
        return embeddings, self.classifier(embeddings)


def load_checkpoint(checkpoint_path, classes, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != classes.tolist() or checkpoint["image_size"] != IMAGE_SIZE:
        raise ValueError("Les classes ou la taille d’image ne correspondent pas au CNN entraîné.")

    model = SmallCNN(len(classes)).to(device, memory_format=torch.channels_last).eval()
    model.load_state_dict(checkpoint["weights"])
    return model


def load_reference(index_path):
    # Le script reprend l'ordre et les catégories de l'index classique du projet.
    with np.load(index_path, allow_pickle=False) as index:
        paths = index["chemins"].astype(str)
        classes, labels = np.unique(index["categories"].astype(str), return_inverse=True)
    if len(paths) != len(labels) or len(np.unique(paths)) != len(paths):
        raise ValueError("L’index doit associer chaque chemin unique à une catégorie.")
    return paths, classes, labels


def prepare_pixels(image):
    padded = ImageOps.pad(
        image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR, color=(128, 128, 128),
    )
    return np.asarray(padded)


def prepare_image(image_path):
    with Image.open(image_path) as source:
        return prepare_pixels(ImageOps.exif_transpose(source))


def load_images(paths, image_root, device):
    # Lecture et préparation séquentielles. Le cache reste en uint8 sur le GPU.
    images = torch.empty((len(paths), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=torch.uint8, device=device)
    for start in range(0, len(paths), 256):
        chunk = np.stack([prepare_image(image_root / path) for path in paths[start:start + 256]])
        images[start:start + len(chunk)].copy_(torch.from_numpy(chunk))
    torch.cuda.synchronize(device)
    return images


def batch_input(images, augment=False):
    batch = images.permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
    if augment:
        batch_size = len(batch)
        device = batch.device
        # Retournement horizontal, zoom et translation limités, sur le GPU.
        transform = torch.zeros((batch_size, 2, 3), device=device)
        scale = torch.empty(batch_size, device=device).uniform_(0.90, 1.12)
        direction = torch.randint(0, 2, (batch_size,), device=device).mul_(2).sub_(1)
        transform[:, 0, 0] = scale * direction
        transform[:, 1, 1] = scale
        transform[:, :, 2].uniform_(-0.10, 0.10)
        grid = F.affine_grid(transform, batch.shape, align_corners=False)
        batch = F.grid_sample(batch, grid, align_corners=False)
        brightness = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-0.12, 0.12)
        batch.add_(brightness).clamp_(-1, 1)
    return batch.contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def describe(model, images, indices, batch_size):
    embeddings, class_scores = [], []
    for batch in indices.split(batch_size):
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            signatures, logits = model(batch_input(images[batch]))
        embeddings.append(F.normalize(signatures.float()))
        class_scores.append(logits.float())
    return torch.cat(embeddings), torch.cat(class_scores)


def retrieval_precision(query_embeddings, gallery_embeddings, query_labels, gallery_labels):
    # Les vecteurs sont de norme 1, donc le produit scalaire donne le cosinus.
    scores = query_embeddings @ gallery_embeddings.T
    ranking = scores.topk(max(CUTOFFS), dim=1).indices
    matches = gallery_labels[ranking] == query_labels[:, None]
    return {k: matches[:, :k].float().mean().item() for k in CUTOFFS}


def evaluate(model, images, labels, queries, gallery, batch_size):
    model.eval()
    gallery_embeddings, _ = describe(model, images, gallery, batch_size)
    query_embeddings, logits = describe(model, images, queries, batch_size)
    precision = retrieval_precision(query_embeddings, gallery_embeddings, labels[queries], labels[gallery])
    accuracy = (logits.argmax(dim=1) == labels[queries]).float().mean().item()
    return precision, accuracy


def train(args, device):
    started = perf_counter()
    paths, classes, labels = load_reference(args.index)
    validation, test, gallery = split_indices(labels)
    if args.smoke:
        # Une requête par catégorie et au plus deux images de galerie par catégorie.
        gallery = np.sort(np.concatenate([gallery[labels[gallery] == label][:2] for label in range(len(classes))]))
        validation = validation[::5]
        selected = np.union1d(gallery, validation)
        paths, labels = paths[selected], labels[selected]
        gallery, validation = np.searchsorted(selected, gallery), np.searchsorted(selected, validation)

    print(f"{len(classes)} catégories, {len(gallery)} images d’entraînement et de galerie, "
          f"{len(validation)} requêtes de validation.", flush=True)
    image_root = args.data_dir / "101_ObjectCategories"
    images = load_images(paths, image_root, device)
    labels = torch.from_numpy(labels).to(device)
    gallery = torch.as_tensor(gallery, device=device)
    validation = torch.as_tensor(validation, device=device)
    print(f"{len(images)} images préparées en {perf_counter() - started:.1f} s.", flush=True)

    model = SmallCNN(len(classes)).to(device, memory_format=torch.channels_last)
    print(f"{sum(parameter.numel() for parameter in model.parameters()):,} paramètres, "
          "initialisation aléatoire.", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00005)
    class_weights = torch.bincount(labels[gallery], minlength=len(classes)).float().rsqrt()
    class_weights /= class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_score = -1.0
    for epoch in range(1, args.epochs + 1):
        epoch_started = perf_counter()
        model.train()
        train_indices = gallery[torch.randperm(len(gallery), device=device)]
        batches = list(train_indices.split(args.batch_size))
        if len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        loss_sum = torch.zeros((), device=device)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, logits = model(batch_input(images[batch], augment=True))
                loss = criterion(logits, labels[batch])
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(batch)
        scheduler.step()
        val_precision, val_accuracy = evaluate(model, images, labels, validation, gallery, args.batch_size)
        if val_precision[3] > best_score:
            best_score = val_precision[3]
            best_epoch = epoch
            best_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
        print(f"Époque {epoch:02d}/{args.epochs} | perte {loss_sum.item() / len(gallery):.3f} | "
              f"validation P@3 {val_precision[3]:.2%} | exactitude {val_accuracy:.2%} | "
              f"{perf_counter() - epoch_started:.1f} s", flush=True)

    if not args.smoke:
        model.load_state_dict(best_weights)
        test = torch.as_tensor(test, device=device)
        test_precision, test_accuracy = evaluate(model, images, labels, test, gallery, args.batch_size)
        scores = " | ".join(f"P@{k} {test_precision[k]:.2%}" for k in CUTOFFS)
        print(f"Époque retenue {best_epoch}, P@3 validation {best_score:.2%}.", flush=True)
        print(f"Test sur {len(test)} requêtes | {scores} | exactitude {test_accuracy:.2%}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"weights": {name: value.cpu() for name, value in best_weights.items()},
             "classes": classes.tolist(), "image_size": IMAGE_SIZE, "epoch": best_epoch,
             "validation_p3": best_score, "test_precision": test_precision},
            args.output,
        )
        print(f"Poids enregistrés dans {args.output}", flush=True)

    memory_mib = torch.cuda.max_memory_allocated(device) / 2**20
    print(f"Durée totale {perf_counter() - started:.1f} s | pic PyTorch alloué {memory_mib:.0f} Mio.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="Dossier contenant 101_ObjectCategories et, par défaut, l’index.")
    parser.add_argument("--index", type=Path, help="Chemin de l’index Caltech-101 déjà construit.")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "cnn_caltech101.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--smoke", action="store_true", help="Vérifie CUDA et le pipeline sur un petit sous-ensemble.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Utilise au moins une époque et un lot d’au moins deux images.")
    if args.smoke:
        args.epochs = 1
    args.index = args.index or args.data_dir / "index_caltech101.npz"
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA indisponible. Installe une version PyTorch compatible avec la carte NVIDIA.\n")
    if not torch.cuda.is_bf16_supported():
        parser.exit(1, "Ce script requiert une carte CUDA compatible avec la précision BF16.\n")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | {torch.cuda.get_device_name(device)}", flush=True)
    if not args.index.is_file():
        parser.exit(1, f"Index introuvable : {args.index}. Lance python build_index.py.\n")
    if not (args.data_dir / "101_ObjectCategories").is_dir():
        parser.exit(1, f"Dossier 101_ObjectCategories introuvable sous {args.data_dir}.\n")
    train(args, device)


if __name__ == "__main__":
    main()

