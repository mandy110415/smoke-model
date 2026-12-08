from pathlib import Path
import json
import os
import random
import shutil
import time
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoProcessor
from tqdm import tqdm

# ============================================================
# Paths inside Docker
# ============================================================

LEGACY_OUTPUT_ROOT = Path("/app/legacy_output")
LEGACY_BEST_MODEL = LEGACY_OUTPUT_ROOT / "best_model"

OLD_TRAIN_ROOT = Path("/app/old_train")
OLD_VAL_ROOT = Path("/app/old_val")
OLD_TEST_ROOT = Path("/app/old_test")

HARD_ROOT = Path("/app/hard_data")

CONTINUOUS_ROOT = Path("/app/continuous_output")
STATE_DIR = CONTINUOUS_ROOT / "state"
HISTORY_FILE = STATE_DIR / "hard_history.json"
LATEST_MODEL_FILE = STATE_DIR / "latest_model.json"

BOOTSTRAP_FILE = Path("/app/bootstrap_previous_hard_history.json")
BOOTSTRAP_SPLIT_FILE = Path("/app/bootstrap_previous_hard_split.json")

# ============================================================
# Labels / prompts
# ============================================================

CLASS_NAMES = ["non_smoke", "smoke"]
CLASS_TO_IDX = {"non_smoke": 0, "smoke": 1}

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

# ============================================================
# Config (can be overridden with docker compose -e ...)
# ============================================================

SEED = int(os.getenv("SEED", "42"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))

# Stage A: previous final weight + ONLY newly-added hard samples
HARD_ONLY_LR = float(os.getenv("HARD_ONLY_LR", "3e-6"))
HARD_ONLY_MAX_EPOCHS = int(os.getenv("HARD_ONLY_MAX_EPOCHS", "8"))
HARD_ONLY_PATIENCE = int(os.getenv("HARD_ONLY_PATIENCE", "3"))

# Stage B: Stage-A weight + old train + ALL accumulated hard samples
MIXED_LR = float(os.getenv("MIXED_LR", "5e-6"))
MIXED_MAX_EPOCHS = int(os.getenv("MIXED_MAX_EPOCHS", "15"))
MIXED_PATIENCE = int(os.getenv("MIXED_PATIENCE", "4"))

HARD_TRAIN_RATIO = float(os.getenv("HARD_TRAIN_RATIO", "0.8"))
HARD_VAL_RATIO = 1.0 - HARD_TRAIN_RATIO

CHECK_ONLY = os.getenv("CHECK_ONLY", "0") == "1"

# ============================================================
# Helpers
# ============================================================

def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

def atomic_write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def image_files(folder: Path):
    if not folder.exists():
        raise FileNotFoundError(f"找不到資料夾：{folder}")
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

def make_sample(path: Path, label_name: str):
    # Use class + filename as stable identity so moving an image within a class folder
    # will not make an old image look new.
    return {
        "path": path,
        "label_name": label_name,
        "label": CLASS_TO_IDX[label_name],
        "filename": path.name,
        "key": f"{label_name}|{path.name}",
    }

def collect_old_split(root: Path):
    # Old cloud is intentionally mapped to broad non_smoke.
    samples = []
    for p in image_files(root / "cloud"):
        samples.append(make_sample(p, "non_smoke"))
    for p in image_files(root / "smoke"):
        samples.append(make_sample(p, "smoke"))
    return samples

def _normalize_folder_name(name: str):
    return name.lower().strip().replace("-", "_").replace(" ", "_")

def _label_from_round_path(path: Path, round_root: Path):
    """
    Round folders may use any of these class folder names:
      non_smoke / non smoke / non smoke-t / non_smoke-t
      smoke / smoke-t

    Example:
      hard rounds/round_02/non smoke-t/xxx.jpg
      hard rounds/round_02/smoke-t/xxx.jpg
    """
    non_aliases = {
        "non_smoke",
        "non_smoke_t",
        "nonsmoke",
        "no_smoke",
    }
    smoke_aliases = {
        "smoke",
        "smoke_t",
    }

    rel_parts = path.relative_to(round_root).parts[:-1]
    normalized = [_normalize_folder_name(x) for x in rel_parts]

    for part in normalized:
        if part in non_aliases:
            return "non_smoke"

    for part in normalized:
        if part in smoke_aliases:
            return "smoke"

    return None

def validate_unique_hard_samples(samples, context="hard samples"):
    seen = {}
    duplicates = []

    for s in samples:
        if s["key"] in seen:
            duplicates.append(
                (s["key"], str(seen[s["key"]]["path"]), str(s["path"]))
            )
        else:
            seen[s["key"]] = s

    if duplicates:
        msg = [f"{context} 發現同類別重複檔名："]
        for key, p1, p2 in duplicates[:20]:
            msg.append(f"  {key}\\n    {p1}\\n    {p2}")
        raise RuntimeError("\n".join(msg))

    by_filename = {}
    cross = []
    for s in samples:
        fn = s["filename"]
        if fn in by_filename and by_filename[fn]["label_name"] != s["label_name"]:
            cross.append(
                (fn, by_filename[fn]["label_name"], s["label_name"])
            )
        else:
            by_filename[fn] = s

    if cross:
        msg = [f"{context} 中同一檔名同時出現在 smoke 與 non_smoke："]
        for fn, a, b in cross[:20]:
            msg.append(f"  {fn}: {a} / {b}")
        raise RuntimeError("\n".join(msg))

def collect_baseline_hard():
    """
    The 76 hard samples that were already used in Round 01.
    They remain in:
      /app/hard_data/non smoke-t
      /app/hard_data/smoke-t
    """
    samples = []
    for p in image_files(HARD_ROOT / "non smoke-t"):
        samples.append(make_sample(p, "non_smoke"))
    for p in image_files(HARD_ROOT / "smoke-t"):
        samples.append(make_sample(p, "smoke"))

    validate_unique_hard_samples(samples, "baseline hard samples")
    return samples

def collect_hard_round(round_num: int):
    """
    Read ONLY the new samples for one explicit round.

    Windows:
      D:\\workspace\\different_random_1200\\hard rounds\\round_02
    Docker:
      /app/hard_data/hard rounds/round_02
    """
    round_root = HARD_ROOT / "hard rounds" / f"round_{round_num:02d}"

    if not round_root.exists():
        raise FileNotFoundError(
            "找不到本輪 hard sample 資料夾：\n"
            f"{round_root}\n"
            "Windows 應對應：\n"
            f"D:\\\\workspace\\\\different_random_1200\\\\hard rounds\\\\round_{round_num:02d}"
        )

    files = image_files(round_root)
    samples = []
    unlabeled = []

    for p in files:
        label = _label_from_round_path(p, round_root)
        if label is None:
            unlabeled.append(str(p))
        else:
            samples.append(make_sample(p, label))

    if unlabeled:
        msg = [
            "本輪有圖片無法判斷 smoke / non_smoke。",
            "請把圖片放在 round 資料夾內的類別子資料夾，例如：",
            f"  round_{round_num:02d}\\\\non smoke-t\\\\...",
            f"  round_{round_num:02d}\\\\smoke-t\\\\...",
            "",
            "無法辨識的前 20 張：",
        ]
        msg.extend(f"  {x}" for x in unlabeled[:20])
        raise RuntimeError("\n".join(msg))

    validate_unique_hard_samples(
        samples,
        f"round_{round_num:02d} hard samples",
    )
    return samples

def merge_unique_samples(*groups):
    """
    Merge by class+filename.
    If a Round folder contains an image already present in the baseline,
    it is kept only once.
    """
    merged = {}
    for group in groups:
        for s in group:
            merged.setdefault(s["key"], s)

    samples = list(merged.values())
    validate_unique_hard_samples(samples, "cumulative hard samples")
    return samples

def load_round01_hard_split():
    """
    Reuse the exact 64/12 split from the previous old+hard experiment:
      hard train: 31 non_smoke + 33 smoke = 64
      hard val  :  6 non_smoke +  6 smoke = 12

    This prevents the old hard validation images from leaking into future training.
    """
    baseline = collect_baseline_hard()
    by_key = {s["key"]: s for s in baseline}
    split = json.loads(BOOTSTRAP_SPLIT_FILE.read_text(encoding="utf-8"))

    train_keys = [r["key"] for r in split["train"]]
    val_keys = [r["key"] for r in split["validation"]]
    expected = set(train_keys) | set(val_keys)
    actual = set(by_key)

    missing = sorted(expected - actual)
    extra = sorted(actual - expected)

    if missing:
        raise RuntimeError(
            "Round 01 baseline hard samples are missing files. "
            "Do not delete the original 76 hard samples. Missing examples:\n  "
            + "\n  ".join(missing[:20])
        )
    if extra:
        raise RuntimeError(
            "Round 01 baseline folders contain images that were not part of the original 76. "
            "Put new images under hard rounds/round_XX instead. Extra examples:\n  "
            + "\n  ".join(extra[:20])
        )

    return [by_key[k] for k in train_keys], [by_key[k] for k in val_keys]


def stratified_hard_split(samples, round_num: int):
    """
    Split one round's NEW hard samples 80/20 within each class.
    The split is deterministic for a given round + filenames.
    """
    by_class = {"non_smoke": [], "smoke": []}
    for s in samples:
        by_class[s["label_name"]].append(s)

    train, val = [], []

    for class_index, class_name in enumerate(CLASS_NAMES):
        items = sorted(by_class[class_name], key=lambda x: x["key"])
        if len(items) < 2:
            raise RuntimeError(
                f"Round {round_num:02d} 的 {class_name} 至少需要 2 張，"
                "才能同時保留 Train 與 Val。"
            )

        rng = random.Random(SEED + round_num * 1009 + class_index * 97)
        rng.shuffle(items)

        n_val = int(round(len(items) * HARD_VAL_RATIO))
        n_val = max(1, min(n_val, len(items) - 1))

        val.extend(items[:n_val])
        train.extend(items[n_val:])

    random.Random(SEED + round_num * 7919).shuffle(train)
    random.Random(SEED + round_num * 7927).shuffle(val)
    return train, val


def split_manifest_path(round_num: int):
    return CONTINUOUS_ROOT / f"round_{round_num:02d}" / "hard_split_manifest.json"


def save_hard_split_manifest(path: Path, round_num: int, full_samples, train_samples, val_samples):
    atomic_write_json(
        path,
        {
            "round": round_num,
            "split_method": "stratified by class",
            "train_ratio_nominal": HARD_TRAIN_RATIO,
            "validation_ratio_nominal": HARD_VAL_RATIO,
            "full_counts": count_classes(full_samples),
            "train_counts": count_classes(train_samples),
            "validation_counts": count_classes(val_samples),
            "train": serializable_samples(train_samples),
            "validation": serializable_samples(val_samples),
        },
    )


def load_saved_round_split(round_num: int, round_samples):
    """Load the permanent split for a completed prior round."""
    path = split_manifest_path(round_num)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 Round {round_num:02d} 的 hard_split_manifest.json：{path}\n"
            "每一輪完成後都必須保留這個檔案，才能維持固定 Train/Val。"
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    by_key = {s["key"]: s for s in round_samples}
    train_keys = [r["key"] for r in data["train"]]
    val_keys = [r["key"] for r in data["validation"]]

    expected = set(train_keys) | set(val_keys)
    actual = set(by_key)
    if expected != actual:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(
            f"Round {round_num:02d} 圖片內容已和當時固定 split 不一致。\n"
            f"Missing: {missing[:10]}\nExtra: {extra[:10]}\n"
            "已完成的 round 請不要再增刪圖片；新圖片請建立下一個 round。"
        )

    return [by_key[k] for k in train_keys], [by_key[k] for k in val_keys]


def collect_cumulative_hard_splits(current_round: int, current_train, current_val):
    """
    Cumulative Hard Train = Round-01 hard train + each round's hard train.
    Cumulative Hard Val   = Round-01 hard val   + each round's hard val.

    Validation samples are never moved into training in later rounds.
    """
    train_groups = []
    val_groups = []

    r1_train, r1_val = load_round01_hard_split()
    train_groups.append(r1_train)
    val_groups.append(r1_val)

    for n in range(2, current_round + 1):
        if n == current_round:
            r_train, r_val = current_train, current_val
        else:
            round_samples = collect_hard_round(n)
            r_train, r_val = load_saved_round_split(n, round_samples)
        train_groups.append(r_train)
        val_groups.append(r_val)

    cumulative_train = merge_unique_samples(*train_groups)
    cumulative_val = merge_unique_samples(*val_groups)

    train_keys = {s["key"] for s in cumulative_train}
    val_keys = {s["key"] for s in cumulative_val}
    overlap = train_keys & val_keys
    if overlap:
        raise RuntimeError(
            "Hard Train / Val 發生資料洩漏，以下圖片同時出現在兩邊：\n  "
            + "\n  ".join(sorted(overlap)[:20])
        )

    return cumulative_train, cumulative_val

def count_classes(samples):
    return {
        "non_smoke": sum(s["label_name"] == "non_smoke" for s in samples),
        "smoke": sum(s["label_name"] == "smoke" for s in samples),
        "total": len(samples),
    }

def serializable_samples(samples):
    return [
        {
            "key": s["key"],
            "label": s["label_name"],
            "filename": s["filename"],
            "path": str(s["path"]),
        }
        for s in samples
    ]

def bootstrap_state_if_needed():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if HISTORY_FILE.exists():
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))

    bootstrap = json.loads(BOOTSTRAP_FILE.read_text(encoding="utf-8"))
    state = {
        "schema_version": 1,
        "created_at": now_iso(),
        "note": (
            "Bootstrapped from the 76 hard samples already used to create "
            "D:\\\\workspace\\\\siglip2_old_plus_hard_finetuned\\\\best_model"
        ),
        "records": {
            r["key"]: {
                "label": r["label"],
                "filename": r["filename"],
                "first_round": r.get("first_round", 1),
            }
            for r in bootstrap["records"]
        },
    }
    atomic_write_json(HISTORY_FILE, state)
    return state

def find_round_numbers():
    nums = []
    if not CONTINUOUS_ROOT.exists():
        return nums
    for p in CONTINUOUS_ROOT.glob("round_*"):
        if not p.is_dir():
            continue
        try:
            nums.append(int(p.name.split("_", 1)[1]))
        except Exception:
            pass
    return sorted(nums)

def latest_completed_round():
    completed = []
    for n in find_round_numbers():
        rd = CONTINUOUS_ROOT / f"round_{n:02d}"
        model = rd / "mixed" / "best_model"
        marker = rd / "ROUND_COMPLETE.json"
        if marker.exists() and (model / "config.json").exists():
            completed.append(n)
    return max(completed) if completed else None

def starting_model_and_next_round():
    completed = latest_completed_round()
    all_rounds = find_round_numbers()

    if completed is None:
        if not (LEGACY_BEST_MODEL / "config.json").exists():
            raise FileNotFoundError(
                "找不到上一輪正式模型："
                f"{LEGACY_BEST_MODEL}\n"
                "Windows 應對應：D:\\\\workspace\\\\siglip2_old_plus_hard_finetuned\\\\best_model"
            )
        start = LEGACY_BEST_MODEL
        # Previous mixed model is treated as completed round 01.
        next_round = max([1] + all_rounds) + 1
        return start, next_round, 1

    start = CONTINUOUS_ROOT / f"round_{completed:02d}" / "mixed" / "best_model"
    next_round = max([completed] + all_rounds) + 1
    return start, next_round, completed

class ImgDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = Image.open(s["path"]).convert("RGB")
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

    return {
        "accuracy": correct / total if total else None,
        "correct": correct,
        "total": total,
        "non_smoke_count": non_total,
        "smoke_count": smoke_total,
        "non_smoke_to_smoke_rate": cm[0][1] / non_total if non_total else None,
        "smoke_to_non_smoke_rate": cm[1][0] / smoke_total if smoke_total else None,
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "matrix": cm,
        },
    }

def evaluate_model(model, loader, prototypes, device):
    model.eval()
    loss_sum = 0.0
    total = 0
    cm = [[0, 0], [0, 0]]

    with torch.no_grad():
        for pixels, labels, _ in loader:
            pixels = pixels.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            features = model.get_image_features(pixel_values=pixels)
            features = F.normalize(features, dim=-1)
            logits = features @ prototypes.T

            loss = F.cross_entropy(logits, labels)
            preds = logits.argmax(dim=1)

            loss_sum += loss.item() * labels.size(0)
            total += labels.size(0)

            for y, p in zip(labels.tolist(), preds.tolist()):
                cm[y][p] += 1

    out = metrics_from_cm(cm)
    out["loss"] = loss_sum / total if total else None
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
    patience,
    device,
):
    stage_dir.mkdir(parents=True, exist_ok=True)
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

    train_loader = make_loader(train_samples, processor, shuffle=True)
    val_loader = make_loader(val_samples, processor, shuffle=False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    history = []
    best_val_loss = float("inf")
    best_epoch = None
    no_improve = 0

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
            loss = F.cross_entropy(logits, labels)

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

        row = {
            "epoch": epoch,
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

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            no_improve = 0

            if best_model_dir.exists():
                shutil.rmtree(best_model_dir)
            best_model_dir.mkdir(parents=True, exist_ok=True)

            model.save_pretrained(best_model_dir)
            processor.save_pretrained(best_model_dir)
            print("Saved new best model.")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping: {patience} epochs without val-loss improvement.")
                break

    summary = {
        "stage": stage_name,
        "start_model": str(start_model_dir),
        "best_model": str(best_model_dir),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "train_counts": count_classes(train_samples),
        "val_counts": count_classes(val_samples),
        "learning_rate": learning_rate,
        "max_epochs": max_epochs,
        "patience": patience,
        "batch_size": BATCH_SIZE,
        "weight_decay": WEIGHT_DECAY,
        "trainable_parameters": sum(p.numel() for p in trainable),
    }
    atomic_write_json(stage_dir / "training_summary.json", summary)

    del model, processor, prototypes, train_loader, val_loader, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_model_dir, summary

def print_metrics(title, metrics):
    print("\n" + title)
    print("  accuracy:", None if metrics["accuracy"] is None else f"{metrics['accuracy']:.4%}")
    print("  correct :", f"{metrics['correct']}/{metrics['total']}")
    ns = metrics["non_smoke_to_smoke_rate"]
    sn = metrics["smoke_to_non_smoke_rate"]
    print("  non_smoke -> smoke:", None if ns is None else f"{ns:.4%}")
    print("  smoke -> non_smoke:", None if sn is None else f"{sn:.4%}")
    print("  confusion:", metrics["confusion_matrix"]["matrix"])

# ============================================================
# Main pipeline
# ============================================================

def main():
    set_seed(SEED)
    CONTINUOUS_ROOT.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type != "cuda":
        print("WARNING: CUDA not available; training will be very slow.")

    state = bootstrap_state_if_needed()
    history_records = state.get("records", {})

    old_train = collect_old_split(OLD_TRAIN_ROOT)
    old_val = collect_old_split(OLD_VAL_ROOT)
    old_test = collect_old_split(OLD_TEST_ROOT)

    start_model, round_num, previous_round = starting_model_and_next_round()

    # NEW samples come explicitly from:
    # D:\\workspace\\different_random_1200\\hard rounds\\round_XX
    round_hard = collect_hard_round(round_num)

    # History is still checked so accidentally copied old images are not treated as new.
    new_hard = [
        s for s in round_hard
        if s["key"] not in history_records
    ]

    if not new_hard:
        raise RuntimeError(
            "沒有偵測到新增 hard sample。\n"
            "請把本輪新增圖片放在：\n"
            f"  D:\\workspace\\different_random_1200\\hard rounds\\round_{round_num:02d}\\non smoke-t\n"
            f"  D:\\workspace\\different_random_1200\\hard rounds\\round_{round_num:02d}\\smoke-t"
        )

    new_counts = count_classes(new_hard)
    if new_counts["non_smoke"] < 2 or new_counts["smoke"] < 2:
        raise RuntimeError(
            "每輪新增 hard sample 的 non_smoke 與 smoke 都至少需要 2 張，"
            "才能做分層 80/20 Train/Val。\n"
            f"目前：{new_counts}"
        )

    # Every round gets a deterministic stratified 80/20 split.
    current_hard_train, current_hard_val = stratified_hard_split(new_hard, round_num)

    # Stage B keeps cumulative Hard Train and Hard Val permanently separate.
    cumulative_hard_train, cumulative_hard_val = collect_cumulative_hard_splits(
        round_num, current_hard_train, current_hard_val
    )
    hard_all = merge_unique_samples(cumulative_hard_train, cumulative_hard_val)
    round_dir = CONTINUOUS_ROOT / f"round_{round_num:02d}"

    if round_dir.exists():
        raise RuntimeError(
            f"為避免覆蓋既有結果，round 資料夾已存在：{round_dir}"
        )

    print("\n" + "#" * 78)
    print("CONTINUOUS HARD-SAMPLE OPTIMIZATION")
    print("#" * 78)
    print(f"Previous completed round : {previous_round:02d}")
    print(f"This round               : {round_num:02d}")
    print("Starting weight          :", start_model)
    print("Old train                :", count_classes(old_train))
    print("Old val                  :", count_classes(old_val))
    print("Old fixed test           :", count_classes(old_test))
    print("Known hard history       :", {
        "non_smoke": sum(v["label"] == "non_smoke" for v in history_records.values()),
        "smoke": sum(v["label"] == "smoke" for v in history_records.values()),
        "total": len(history_records),
    })
    print(f"Round {round_num:02d} folder hard :", count_classes(round_hard))
    print("Current cumulative hard  :", count_classes(hard_all))
    print("NEW hard this round      :", count_classes(new_hard))
    print("  -> Hard Train 80%      :", count_classes(current_hard_train))
    print("  -> Hard Val 20%        :", count_classes(current_hard_val))
    print("Cumulative Hard Train    :", count_classes(cumulative_hard_train))
    print("Cumulative Hard Val      :", count_classes(cumulative_hard_val))

    candidate_report = {
        "round": round_num,
        "previous_round": previous_round,
        "starting_model": str(start_model),
        "detected_at": now_iso(),
        "known_history_count": len(history_records),
        "round_folder": str(HARD_ROOT / "hard rounds" / f"round_{round_num:02d}"),
        "round_folder_counts": count_classes(round_hard),
        "current_hard_counts": count_classes(hard_all),
        "new_hard_counts": count_classes(new_hard),
        "hard_train_counts": count_classes(current_hard_train),
        "hard_val_counts": count_classes(current_hard_val),
        "cumulative_hard_train_counts": count_classes(cumulative_hard_train),
        "cumulative_hard_val_counts": count_classes(cumulative_hard_val),
        "new_hard_samples": serializable_samples(new_hard),
    }

    if CHECK_ONLY:
        check_dir = CONTINUOUS_ROOT / "checks"
        check_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            check_dir / f"round_{round_num:02d}_new_hard_check.json",
            candidate_report,
        )
        print("\nCHECK_ONLY=1：只檢查，不訓練、不更新 history。")
        return

    round_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(round_dir / "new_hard_samples.json", candidate_report)
    save_hard_split_manifest(
        round_dir / "hard_split_manifest.json",
        round_num,
        new_hard,
        current_hard_train,
        current_hard_val,
    )

    # --------------------------------------------------------
    # Baseline evaluations before this round
    # --------------------------------------------------------
    print("\nEvaluating starting model...")
    start_new_metrics = evaluate_checkpoint(
        start_model,
        new_hard,
        round_dir / "starting_model_new_hard_full_metrics.json",
        device,
    )
    start_hard_val_metrics = evaluate_checkpoint(
        start_model,
        current_hard_val,
        round_dir / "starting_model_current_hard_val_metrics.json",
        device,
    )
    start_old_val_metrics = evaluate_checkpoint(
        start_model,
        old_val,
        round_dir / "starting_model_old_val_metrics.json",
        device,
    )
    start_test_metrics = evaluate_checkpoint(
        start_model,
        old_test,
        round_dir / "starting_model_fixed_test_metrics.json",
        device,
    )
    print_metrics("Starting model - NEW hard samples (full, descriptive)", start_new_metrics)
    print_metrics("Starting model - current Hard Val", start_hard_val_metrics)
    print_metrics("Starting model - old fixed Val", start_old_val_metrics)
    print_metrics("Starting model - fixed old Test", start_test_metrics)

    # --------------------------------------------------------
    # Stage A
    # Train ONLY on this round's 80% Hard Train.
    # Early stopping/checkpoint selection uses this round's 20% Hard Val.
    # Old Val is evaluated separately after training to monitor forgetting.
    # --------------------------------------------------------
    hard_only_dir = round_dir / "hard_only"
    atomic_write_json(
        hard_only_dir / "manifest.json",
        {
            "purpose": "previous final weight + this round hard_train only",
            "training_data": "this round Hard Train (80%) only",
            "validation_data": "this round Hard Val (20%) only",
            "hard_train_counts": count_classes(current_hard_train),
            "hard_val_counts": count_classes(current_hard_val),
            "old_val_monitor_counts": count_classes(old_val),
            "train_samples": serializable_samples(current_hard_train),
            "validation_samples": serializable_samples(current_hard_val),
        },
    )

    hard_only_best, hard_only_summary = train_stage(
        stage_name=f"ROUND {round_num:02d} / STAGE A / HARD ONLY",
        start_model_dir=start_model,
        train_samples=current_hard_train,
        val_samples=current_hard_val,
        stage_dir=hard_only_dir,
        learning_rate=HARD_ONLY_LR,
        max_epochs=HARD_ONLY_MAX_EPOCHS,
        patience=HARD_ONLY_PATIENCE,
        device=device,
    )

    hard_train_metrics = evaluate_checkpoint(
        hard_only_best,
        current_hard_train,
        hard_only_dir / "hard_train_metrics.json",
        device,
    )
    hard_val_metrics = evaluate_checkpoint(
        hard_only_best,
        current_hard_val,
        hard_only_dir / "hard_val_metrics.json",
        device,
    )
    hard_old_val_metrics = evaluate_checkpoint(
        hard_only_best,
        old_val,
        hard_only_dir / "old_val_metrics.json",
        device,
    )
    hard_test_metrics = evaluate_checkpoint(
        hard_only_best,
        old_test,
        hard_only_dir / "fixed_test_metrics.json",
        device,
    )
    print_metrics("Stage A best - current Hard Train", hard_train_metrics)
    print_metrics("Stage A best - current Hard Val", hard_val_metrics)
    print_metrics("Stage A best - old fixed Val", hard_old_val_metrics)
    print_metrics("Stage A best - fixed old Test", hard_test_metrics)

    # --------------------------------------------------------
    # Stage B
    # Train = old Train + ALL accumulated Hard Train.
    # Val   = fixed old Val + ALL accumulated Hard Val.
    # No Hard Val image ever moves into training in later rounds.
    # --------------------------------------------------------
    mixed_train = old_train + cumulative_hard_train
    mixed_val = old_val + cumulative_hard_val
    random.Random(SEED + round_num).shuffle(mixed_train)
    random.Random(SEED + round_num + 1).shuffle(mixed_val)

    mixed_dir = round_dir / "mixed"
    atomic_write_json(
        mixed_dir / "manifest.json",
        {
            "purpose": "hard-only adapted weight + old train + cumulative hard_train",
            "starting_model": str(hard_only_best),
            "old_train_counts": count_classes(old_train),
            "old_val_counts": count_classes(old_val),
            "cumulative_hard_train_counts": count_classes(cumulative_hard_train),
            "cumulative_hard_val_counts": count_classes(cumulative_hard_val),
            "final_train_counts": count_classes(mixed_train),
            "final_validation_counts": count_classes(mixed_val),
            "new_hard_train_counts_this_round": count_classes(current_hard_train),
            "new_hard_val_counts_this_round": count_classes(current_hard_val),
        },
    )

    mixed_best, mixed_summary = train_stage(
        stage_name=f"ROUND {round_num:02d} / STAGE B / MIXED CONSOLIDATION",
        start_model_dir=hard_only_best,
        train_samples=mixed_train,
        val_samples=mixed_val,
        stage_dir=mixed_dir,
        learning_rate=MIXED_LR,
        max_epochs=MIXED_MAX_EPOCHS,
        patience=MIXED_PATIENCE,
        device=device,
    )

    mixed_current_hard_val_metrics = evaluate_checkpoint(
        mixed_best,
        current_hard_val,
        mixed_dir / "current_hard_val_metrics.json",
        device,
    )
    mixed_cumulative_hard_val_metrics = evaluate_checkpoint(
        mixed_best,
        cumulative_hard_val,
        mixed_dir / "cumulative_hard_val_metrics.json",
        device,
    )
    mixed_old_val_metrics = evaluate_checkpoint(
        mixed_best,
        old_val,
        mixed_dir / "old_val_metrics.json",
        device,
    )
    mixed_all_hard_metrics = evaluate_checkpoint(
        mixed_best,
        hard_all,
        mixed_dir / "cumulative_hard_all_metrics.json",
        device,
    )
    mixed_test_metrics = evaluate_checkpoint(
        mixed_best,
        old_test,
        mixed_dir / "fixed_test_metrics.json",
        device,
    )

    print_metrics("Stage B final - current Hard Val", mixed_current_hard_val_metrics)
    print_metrics("Stage B final - cumulative Hard Val", mixed_cumulative_hard_val_metrics)
    print_metrics("Stage B final - old fixed Val", mixed_old_val_metrics)
    print_metrics("Stage B final - ALL accumulated hard (descriptive)", mixed_all_hard_metrics)
    print_metrics("Stage B final - fixed old Test", mixed_test_metrics)

    # --------------------------------------------------------
    # Mark round as completed, then update hard-sample history.
    # Only successful completion consumes the new hard samples.
    # --------------------------------------------------------
    complete = {
        "round": round_num,
        "previous_round": previous_round,
        "completed_at": now_iso(),
        "starting_model": str(start_model),
        "hard_only_best_model": str(hard_only_best),
        "final_mixed_best_model": str(mixed_best),
        "new_hard_counts": count_classes(new_hard),
        "new_hard_train_counts": count_classes(current_hard_train),
        "new_hard_val_counts": count_classes(current_hard_val),
        "cumulative_hard_train_counts": count_classes(cumulative_hard_train),
        "cumulative_hard_val_counts": count_classes(cumulative_hard_val),
        "cumulative_hard_counts": count_classes(hard_all),
        "hard_only_summary": hard_only_summary,
        "mixed_summary": mixed_summary,
        "comparison": {
            "starting_model_new_hard_full": start_new_metrics,
            "starting_model_current_hard_val": start_hard_val_metrics,
            "starting_model_old_val": start_old_val_metrics,
            "starting_model_fixed_test": start_test_metrics,
            "hard_only_hard_train": hard_train_metrics,
            "hard_only_hard_val": hard_val_metrics,
            "hard_only_old_val": hard_old_val_metrics,
            "hard_only_fixed_test": hard_test_metrics,
            "mixed_current_hard_val": mixed_current_hard_val_metrics,
            "mixed_cumulative_hard_val": mixed_cumulative_hard_val_metrics,
            "mixed_old_val": mixed_old_val_metrics,
            "mixed_cumulative_hard_all": mixed_all_hard_metrics,
            "mixed_fixed_test": mixed_test_metrics,
        },
    }
    atomic_write_json(round_dir / "ROUND_COMPLETE.json", complete)

    for s in new_hard:
        history_records[s["key"]] = {
            "label": s["label_name"],
            "filename": s["filename"],
            "first_round": round_num,
        }

    state["records"] = history_records
    state["updated_at"] = now_iso()
    state["latest_completed_round"] = round_num
    atomic_write_json(HISTORY_FILE, state)

    latest = {
        "round": round_num,
        "updated_at": now_iso(),
        "container_model_path": str(mixed_best),
        "windows_model_path": (
            f"D:\\\\workspace\\\\siglip2_continuous_hard\\\\"
            f"round_{round_num:02d}\\\\mixed\\\\best_model"
        ),
        "note": "Use this mixed/final model as the starting weight for the next round.",
    }
    atomic_write_json(LATEST_MODEL_FILE, latest)

    print("\n" + "#" * 78)
    print("ROUND COMPLETED")
    print("#" * 78)
    print("New hard consumed :", count_classes(new_hard))
    print("Final model        :", mixed_best)
    print("Next round will automatically start from this final mixed model.")
    print(
        "Windows model path:",
        latest["windows_model_path"],
    )

if __name__ == "__main__":
    main()
