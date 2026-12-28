"""Independent Old-only vs Mixed Round 02, matched update budget."""
from pathlib import Path
import csv
import json
import math
import os
import random
import re
import shutil

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoProcessor
from tqdm import tqdm
from prepare_round02 import images, sha256, old_index, OLD_CLASSES
from balanced_batches import BalancedBatchSampler

START_MODEL = Path("/app/start_model")
OLD_ROOT = Path("/app/old_data")
HARD_ROOT = Path("/app/hard_dataset")
OUTPUT = Path("/app/output")
CLASS_NAMES = ["non_smoke", "smoke"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
TEXT_PROMPTS = {
    "non_smoke": [
        "a photo without smoke",
        "a normal scene with no smoke",
        "a photo of clouds, steam, fog, sky, or background without actual smoke",
        "a photo with no visible smoke plume",
        "a non-smoke scene",
    ],
    "smoke": [
        "a photo of smoke",
        "a photo of a smoke plume",
        "a photo of industrial smoke from an emission source",
        "a photo of white, gray, or black smoke",
        "a scene containing visible smoke",
    ],
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SEED = int(os.getenv("SEED", "42"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))

# Identical optimizer and fixed number of updates in BOTH groups.
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "5e-6"))
EPOCHS = int(os.getenv("EPOCHS", "3"))
STEPS_PER_EPOCH = int(os.getenv("STEPS_PER_EPOCH", "0"))
if BATCH_SIZE < 2 or BATCH_SIZE % 2 or EPOCHS < 1 or STEPS_PER_EPOCH < 0 or LEARNING_RATE <= 0:
    raise ValueError("Invalid matched-budget hyperparameters.")
CHECK_ONLY = os.getenv("CHECK_ONLY", "0") == "1"
RUN_NAME = os.getenv("RUN_NAME", "round_02_parallel")
if not re.fullmatch(r"round_02(?:_[a-zA-Z0-9_-]+)?", RUN_NAME):
    raise ValueError("RUN_NAME must be round_02 or round_02_<suffix>.")

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def count_classes(samples):
    return {**{c: sum(s["label_name"] == c for s in samples) for c in CLASS_NAMES},
            "total": len(samples)}


def sample(path, label, key):
    return {"path": path, "label_name": label, "label": CLASS_TO_IDX[label], "key": key}


def collect_data():
    old_hashes, old_names, _ = old_index(OLD_ROOT)
    old = {}
    for split in ("train", "val", "test"):
        old[split] = [
            sample(p, label, f"old/{p.relative_to(OLD_ROOT).as_posix()}")
            for label in CLASS_NAMES
            for p in images(OLD_ROOT / split / OLD_CLASSES[label])
        ]
    manifest_path = HARD_ROOT / "hard_split_manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    hard = {"train": [], "val": []}
    seen = set()
    expected = set()
    for row in rows:
        split, label = row["split"], row["label"]
        if split not in hard or label != "smoke":
            raise ValueError(f"Invalid hard manifest entry: {row}")
        rel = Path(row["relative_path"])
        if rel.is_absolute() or ".." in rel.parts or rel.parts[:2] != (split, label):
            raise ValueError(f"Invalid manifest path: {rel}")
        p = HARD_ROOT / rel
        h = sha256(p)
        if h != row["sha256"]:
            raise ValueError(f"Image changed since split: {p}")
        if h in seen or h in old_hashes or p.name.casefold() in old_names:
            raise ValueError(f"Hard image duplicates another hard/old image: {p}")
        seen.add(h)
        expected.add(p.resolve())
        hard[split].append(sample(p, label, f"hard/{rel.as_posix()}"))
    actual = {p.resolve() for split in hard for label in CLASS_NAMES
              for p in images(HARD_ROOT / split / label)}
    if actual != expected:
        raise ValueError("Hard dataset does not match frozen manifest.")
    for split, samples in hard.items():
        if not samples or any(s["label_name"] != "smoke" for s in samples):
            raise ValueError(f"Hard {split}: must contain verified smoke images only.")
    return old, hard
class ImgDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        with Image.open(s["path"]) as opened:
            image = opened.convert("RGB")
        pixel_values = self.processor(
            images=image,
            return_tensors="pt",
        )["pixel_values"].squeeze(0)
        return pixel_values, s["label"], s["key"]

def make_loader(samples, processor, shuffle=False):
    return DataLoader(
        ImgDataset(samples, processor),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

def enable_partial_finetuning(model):
    for p in model.parameters():
        p.requires_grad = False

    if hasattr(model, "vision_model") and hasattr(model.vision_model, "encoder"):
        for layer in model.vision_model.encoder.layers[-2:]:
            for p in layer.parameters():
                p.requires_grad = True

    if hasattr(model, "vision_model") and hasattr(model.vision_model, "post_layernorm"):
        for p in model.vision_model.post_layernorm.parameters():
            p.requires_grad = True

    if hasattr(model, "visual_projection"):
        for p in model.visual_projection.parameters():
            p.requires_grad = True

def build_text_prototypes(model, processor, device):
    prototypes = []
    model.eval()

    with torch.no_grad():
        for cls in CLASS_NAMES:
            x = processor(
                text=TEXT_PROMPTS[cls],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            x = {k: v.to(device) for k, v in x.items()}
            features = model.get_text_features(**x)
            features = F.normalize(features, dim=-1)
            proto = F.normalize(features.mean(dim=0), dim=-1)
            prototypes.append(proto)

    return torch.stack(prototypes, dim=0)

def metrics_from_cm(cm):
    non_total = cm[0][0] + cm[0][1]
    smoke_total = cm[1][0] + cm[1][1]
    total = non_total + smoke_total
    correct = cm[0][0] + cm[1][1]
    both = bool(non_total and smoke_total)
    recall = cm[1][1] / smoke_total if smoke_total else None
    specificity = cm[0][0] / non_total if non_total else None
    precision = cm[1][1] / (cm[0][1] + cm[1][1]) if both and (cm[0][1] + cm[1][1]) else None
    denominator = 2 * cm[1][1] + cm[0][1] + cm[1][0]
    f1 = 2 * cm[1][1] / denominator if both and denominator else None
    return {
        "metric_scope": "binary" if both else ("smoke_only" if smoke_total else "non_smoke_only"),
        "accuracy": correct / total if total else None,
        "balanced_accuracy": (recall + specificity) / 2 if both else None,
        "smoke_precision": precision,
        "smoke_recall": recall,
        "smoke_f1": f1,
        "correct": correct, "total": total,
        "non_smoke_count": non_total, "smoke_count": smoke_total,
        "non_smoke_to_smoke_rate": cm[0][1] / non_total if non_total else None,
        "smoke_to_non_smoke_rate": cm[1][0] / smoke_total if smoke_total else None,
        "confusion_matrix": {"labels": CLASS_NAMES, "matrix": cm},
    }


def evaluate_model(model, loader, prototypes, device):
    model.eval()
    class_losses = [0.0, 0.0]
    cm = [[0, 0], [0, 0]]
    with torch.no_grad():
        for pixels, labels, _ in loader:
            pixels = pixels.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            feats = F.normalize(model.get_image_features(pixel_values=pixels), dim=-1)
            logits = feats @ prototypes.T
            losses = F.cross_entropy(logits, labels, reduction="none")
            for cls in range(2):
                class_losses[cls] += losses[labels == cls].sum().item()
            for y, pred in zip(labels.tolist(), logits.argmax(dim=1).tolist()):
                cm[y][pred] += 1
    out = metrics_from_cm(cm)
    out["loss"] = sum(class_losses) / out["total"] if out["total"] else None
    if out["non_smoke_count"] and out["smoke_count"]:
        out["balanced_loss"] = (class_losses[0] / out["non_smoke_count"] +
                                class_losses[1] / out["smoke_count"]) / 2
    else:
        out["balanced_loss"] = None
    return out


def evaluate_checkpoint(model_dir: Path, samples, output_file: Path, device):
    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir).to(device)
    prototypes = build_text_prototypes(model, processor, device)
    loader = make_loader(samples, processor, shuffle=False)
    metrics = evaluate_model(model, loader, prototypes, device)
    atomic_write_json(output_file, metrics)
    del model, processor, prototypes, loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics

def train_stage(
    stage_name,
    start_model_dir: Path,
    train_samples,
    val_samples,
    stage_dir: Path,
    learning_rate,
    max_epochs,
    steps_per_epoch,
    device,
    evaluation_sets,
):
    set_seed(SEED)
    stage_dir.mkdir(parents=True, exist_ok=False)
    best_model_dir = stage_dir / "best_model"

    print("\n" + "=" * 78)
    print(stage_name)
    print("=" * 78)
    print("Start model:", start_model_dir)
    print("Train:", count_classes(train_samples))
    print("Val  :", count_classes(val_samples))
    print("LR   :", learning_rate)

    processor = AutoProcessor.from_pretrained(start_model_dir)
    model = AutoModel.from_pretrained(start_model_dir).to(device)
    enable_partial_finetuning(model)

    prototypes = build_text_prototypes(model, processor, device).detach()

    sampler = BalancedBatchSampler([s["label"] for s in train_samples], BATCH_SIZE, steps_per_epoch, SEED)
    train_loader = DataLoader(ImgDataset(train_samples, processor), batch_sampler=sampler,
                              num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = make_loader(val_samples, processor, shuffle=False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable vision parameters detected.")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    history = []
    best_val_loss = float("inf")
    best_epoch = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum = 0.0
        total = 0
        correct = 0
        cm_train = [[0, 0], [0, 0]]

        bar = tqdm(train_loader, desc=f"{stage_name} Epoch {epoch}/{max_epochs}")

        for pixels, labels, _ in bar:
            pixels = pixels.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            features = model.get_image_features(pixel_values=pixels)
            features = F.normalize(features, dim=-1)
            logits = features @ prototypes.T
            per_image_loss = F.cross_entropy(logits, labels, reduction="none")
            loss = per_image_loss.mean()  # each batch already has equal class counts

            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            loss_sum += loss.item() * labels.size(0)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

            for y, p in zip(labels.tolist(), preds.tolist()):
                cm_train[y][p] += 1

            bar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = loss_sum / total
        train_acc = correct / total

        val_metrics = evaluate_model(model, val_loader, prototypes, device)

        criterion = val_metrics["balanced_loss"]
        row = {
            "epoch": epoch,
            "optimizer_steps": epoch * steps_per_epoch,
            "val_balanced_loss": val_metrics["balanced_loss"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_smoke_recall": val_metrics["smoke_recall"],
            "selection_loss": criterion,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_confusion_matrix": {
                "labels": CLASS_NAMES,
                "matrix": cm_train,
            },
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_confusion_matrix": val_metrics["confusion_matrix"],
        }
        history.append(row)
        atomic_write_json(stage_dir / "training_history.json", history)

        print(
            f"Train loss={train_loss:.4f}, acc={train_acc:.4f} | "
            f"Val loss={val_metrics['loss']:.4f}, acc={val_metrics['accuracy']:.4f}"
        )
        print("Val confusion:", val_metrics["confusion_matrix"]["matrix"])
        print("Selection loss:", criterion)

        if criterion is None or not math.isfinite(criterion):
            raise RuntimeError("Non-finite validation loss.")
        if criterion < best_val_loss:
            best_val_loss = criterion
            best_epoch = epoch
            if best_model_dir.exists():
                shutil.rmtree(best_model_dir)
            best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_model_dir)
            processor.save_pretrained(best_model_dir)
            print("Saved new best model (common Old Val criterion).")

    # Evaluate equal-budget final weights separately from best-validation checkpoints.
    # Test metrics are never used for selection or training.
    final_metrics = {}
    for name, samples in evaluation_sets.items():
        final_metrics[name] = evaluate_model(model, make_loader(samples, processor), prototypes, device)
        atomic_write_json(stage_dir / f"final_step_{name}_metrics.json", final_metrics[name])
        print_metrics(f"Final step / {name}", final_metrics[name])

    summary = {
        "stage": stage_name,
        "start_model": str(start_model_dir),
        "best_model": str(best_model_dir),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "selection_metric": "old_val_balanced_loss",
        "balanced_batch_sampling": True,
        "class_loss_weights": None,
        "train_counts": count_classes(train_samples),
        "val_counts": count_classes(val_samples),
        "learning_rate": learning_rate,
        "max_epochs": max_epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_optimizer_steps": max_epochs * steps_per_epoch,
        "best_optimizer_steps": best_epoch * steps_per_epoch,
        "batch_size": BATCH_SIZE,
        "weight_decay": WEIGHT_DECAY,
        "trainable_parameters": sum(p.numel() for p in trainable),
    }
    atomic_write_json(stage_dir / "training_summary.json", summary)

    del model, processor, prototypes, train_loader, val_loader, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_model_dir, summary, final_metrics

def print_metrics(title, metrics):
    print("\n" + title)
    title_metric = "smoke recall (positive-only)" if metrics["metric_scope"] == "smoke_only" else "accuracy"
    print(" ", title_metric + ":", None if metrics["accuracy"] is None else f"{metrics['accuracy']:.4%}")
    print("  correct :", f"{metrics['correct']}/{metrics['total']}")
    ns = metrics["non_smoke_to_smoke_rate"]
    sn = metrics["smoke_to_non_smoke_rate"]
    print("  non_smoke -> smoke:", None if ns is None else f"{ns:.4%}")
    print("  smoke -> non_smoke:", None if sn is None else f"{sn:.4%}")
    print("  confusion:", metrics["confusion_matrix"]["matrix"])



def check_model():
    if not (START_MODEL / "config.json").is_file():
        raise FileNotFoundError("Original first-round best_model/config.json not found.")
    if not any((START_MODEL / f).exists() for f in
               ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")):
        raise FileNotFoundError("Original first-round checkpoint weights not found.")


def evaluate_checkpoint_sets(model_dir, stage_dir, sets, device):
    stage_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device)
    prototypes = build_text_prototypes(model, processor, device)
    metrics_by_set = {}
    for name, samples in sets.items():
        metrics = evaluate_model(model, make_loader(samples, processor), prototypes, device)
        atomic_write_json(stage_dir / f"{name}_metrics.json", metrics)
        print_metrics(name, metrics)
        metrics_by_set[name] = metrics
    del model, processor, prototypes
    torch.cuda.empty_cache()
    return metrics_by_set


def write_comparison(output, results):
    fields = ["experiment", "dataset", "metric_scope", "accuracy", "balanced_accuracy", "loss", "balanced_loss", "smoke_precision",
              "smoke_recall", "smoke_f1", "non_smoke_to_smoke_rate",
              "smoke_to_non_smoke_rate", "correct", "total",
              "tn", "fp", "fn", "tp"]
    with (output / "metrics_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for experiment, groups in results.items():
            for name, metrics in groups.items():
                cm = metrics["confusion_matrix"]["matrix"]
                row = {k: metrics[k] for k in fields if k in metrics}
                row.update(experiment=experiment, dataset=name,
                           tn=cm[0][0], fp=cm[0][1], fn=cm[1][0], tp=cm[1][1])
                writer.writerow(row)


def main():
    set_seed(SEED)
    check_model()
    old, hard = collect_data()
    mixed_train = old["train"] + hard["train"]
    mixed_val = old["val"] + hard["val"]
    counts = {
        "old_train": count_classes(old["train"]),
        "old_val": count_classes(old["val"]),
        "fixed_test": count_classes(old["test"]),
        "hard_train": count_classes(hard["train"]),
        "hard_val": count_classes(hard["val"]),
        "hard_total": count_classes(hard["train"] + hard["val"]),
        "mixed_train": count_classes(mixed_train),
        "mixed_val": count_classes(mixed_val),
    }
    output = OUTPUT / RUN_NAME
    steps = STEPS_PER_EPOCH or math.ceil(max(counts["mixed_train"][c] for c in CLASS_NAMES) / (BATCH_SIZE // 2))
    print("Round 02: independent Old-only vs Mixed; same Round 1 starting checkpoint.")
    print("Starting model:", START_MODEL)
    print(json.dumps(counts, indent=2))
    print(f"Matched schedule: {EPOCHS} epochs x {steps} updates, {BATCH_SIZE // 2} images per class per batch.")
    print("CUDA available:", torch.cuda.is_available())
    if CHECK_ONLY:
        print("CHECK_ONLY: no training and no checkpoint changes.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check Docker GPU support before training.")
    if output.exists():
        raise FileExistsError(f"{output} exists. Existing experiment protected; use a fresh RUN_NAME.")
    output.mkdir(parents=True)
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    atomic_write_json(output / "dataset_counts.json", counts)
    shutil.copy2(HARD_ROOT / "hard_split_manifest.csv", output / "hard_split_manifest.csv")
    shutil.copy2(HARD_ROOT / "hard_split_summary.json", output / "hard_split_summary.json")
    atomic_write_json(output / "experiment_config.json", {
        "design": "parallel_old_only_vs_mixed", "start_model": str(START_MODEL),
        "class_map": CLASS_TO_IDX, "text_prompts": TEXT_PROMPTS,
        "seed": SEED, "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY,
        "learning_rate": LEARNING_RATE, "epochs": EPOCHS, "steps_per_epoch": steps,
        "total_optimizer_steps_per_group": steps * EPOCHS,
        "sampler": "equal class counts per batch; randomized cyclic sampling within each class",
        "selection": "same old_val balanced loss; no early stopping; fixed-budget final-step metrics also reported",
        "note": "Hard Val is held out of both training and checkpoint selection, smoke-only. Fixed test is report-only. Both are historical/within-candidate evaluations, not verified independent camera/event tests."
    })
    evaluation_sets = {"hard_val": hard["val"], "old_val": old["val"], "fixed_test": old["test"]}
    results = {"baseline": evaluate_checkpoint_sets(START_MODEL, output / "baseline", evaluation_sets, device)}
    write_comparison(output, results)
    summaries, paths = {}, {}
    for key, title, train in (("old_only", "A Old-only", old["train"]),
                              ("mixed", "B Mixed", mixed_train)):
        best, summary, final_metrics = train_stage(
            title, START_MODEL, train, old["val"], output / key,
            LEARNING_RATE, EPOCHS, steps, device, evaluation_sets
        )
        paths[key], summaries[key] = str(best), summary
        results[key + "_final_step"] = final_metrics
        results[key] = evaluate_checkpoint_sets(best, output / key, evaluation_sets, device)
        write_comparison(output, results)
    atomic_write_json(output / "ROUND_COMPLETE.json", {
        "round": 2, "status": "complete", "design": "parallel_old_only_vs_mixed",
        "old_only_model": paths["old_only"], "mixed_model": paths["mixed"],
        "counts": counts, "results": results, "old_only": summaries["old_only"], "mixed": summaries["mixed"],
        "note": "No model is automatically promoted. Final-step metrics match update budgets; best_model chosen by common old_val."
    })
    print("Old-only best_model:", paths["old_only"])
    print("Mixed best_model:", paths["mixed"])
    print("Original Round 01 model unchanged. Compare results before selecting a model.")


if __name__ == "__main__":
    main()
