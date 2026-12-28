"""Split an already verified smoke-only candidate directory. Does not alter source."""
import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = Path(r"D:\workspace\compare\different\prelabel\images")
DEFAULT_OLD = Path(r"D:\workspace\CLIP_2class_dataset")
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CLASSES = ("non_smoke", "smoke")
OLD_CLASSES = {"non_smoke": "cloud", "smoke": "smoke"}
EXPECTED_SOURCE_COUNT = 24538
SEED = 42
TRAIN_RATIO = 0.8


def images(path):
    if not path.is_dir():
        raise FileNotFoundError(f"Missing folder: {path}")
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in EXT)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def old_index(old_root):
    hashes, names, counts = {}, set(), {}
    for split in ("train", "val", "test"):
        counts[split] = {}
        for label, original in OLD_CLASSES.items():
            files = images(old_root / split / original)
            if not files:
                raise ValueError(f"Empty original class: {split}/{original}")
            counts[split][label] = len(files)
            for p in files:
                h = sha256(p)
                # Existing fixed splits are never moved; fail on known leakage.
                if h in hashes and hashes[h] != (split, label):
                    raise ValueError(
                        f"Duplicate old image across splits or classes: {p}; "
                        f"also in {hashes[h]}. Check old dataset before training."
                    )
                hashes[h] = (split, label)
                names.add(p.name.casefold())
    return hashes, names, counts


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def split_smoke(source, old, project):
    dest = project / "hard_dataset"
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Keep the original split fixed.")
    old_hashes, old_names, old_counts = old_index(old)
    source_files = images(source)
    if len(source_files) != EXPECTED_SOURCE_COUNT:
        print(f"WARNING: expected {EXPECTED_SOURCE_COUNT} source images, found {len(source_files)}; using actual count.")
    entries, excluded = [], []
    seen = set()
    for i, p in enumerate(source_files, 1):
        h = sha256(p)
        rel = p.relative_to(source).as_posix()
        reason = None
        if h in old_hashes:
            reason = "old_exact_duplicate"
        elif p.name.casefold() in old_names:
            reason = "old_filename_match"
        elif h in seen:
            reason = "hard_exact_duplicate"
        if reason:
            excluded.append({"source_relative_path": rel, "sha256": h, "reason": reason})
        else:
            entries.append((h, p, rel))
            seen.add(h)
        if i % 500 == 0:
            print(f"Scanned {i}/{len(source_files)}; eligible {len(entries)}")
    if len(entries) < 2:
        raise ValueError("At least 2 eligible smoke images required for Train/Val.")
    entries.sort(key=lambda x: (x[0], x[2]))
    random.Random(SEED).shuffle(entries)
    k = min(len(entries) - 1, max(1, int(len(entries) * TRAIN_RATIO + 0.5)))
    staging = project / "hard_dataset_preparing"
    if staging.exists():
        raise FileExistsError(f"Unfinished split exists: {staging}. Inspect before removing.")
    counts = {}
    manifest = []
    for subset, selected in (("train", entries[:k]), ("val", entries[k:])):
        # Keep empty non_smoke folders to explicitly represent zero hard negatives.
        (staging / subset / "smoke").mkdir(parents=True)
        (staging / subset / "non_smoke").mkdir()
        counts[subset] = {"smoke": len(selected), "non_smoke": 0, "total": len(selected)}
        used = set()
        for h, p, rel in selected:
            name = p.name
            if name.casefold() in used:
                name = f"{h[:12]}_{name}"
            if name.casefold() in used:
                raise ValueError(f"Destination collision: {name}")
            used.add(name.casefold())
            shutil.copy2(p, staging / subset / "smoke" / name)
            manifest.append({"split": subset, "label": "smoke",
                             "relative_path": f"{subset}/smoke/{name}",
                             "sha256": h, "source_relative_path": rel})
    write_csv(staging / "hard_split_manifest.csv", manifest,
              ["split", "label", "relative_path", "sha256", "source_relative_path"])
    write_csv(staging / "excluded.csv", excluded, ["source_relative_path", "sha256", "reason"])
    write_json(staging / "hard_split_summary.json", {
        "source": str(source), "source_images": len(source_files),
        "seed": SEED, "nominal_train_ratio": TRAIN_RATIO,
        "hard_counts": counts, "old_counts": old_counts,
        "eligible": len(entries), "excluded": dict(Counter(r["reason"] for r in excluded)),
        "label_assumption": "Operator confirmed source contains raw images of real smoke, without rendered boxes or text.",
        "method": "smoke-only random split, content and old-name duplicate exclusion"
    })
    staging.rename(dest)
    print(json.dumps({"source_images": len(source_files), "excluded": len(excluded),
                      "hard_counts": counts}, indent=2))
    print(f"Created fixed split: {dest}")


def main():
    parser = argparse.ArgumentParser(description="Split confirmed smoke-only Hard Samples")
    parser.add_argument("action", choices=["split"], nargs="?", default="split")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--old-data", type=Path, default=DEFAULT_OLD)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--confirm-smoke-only-raw", action="store_true", help="Confirm all input images contain real smoke and have no rendered bounding boxes or labels.")
    args = parser.parse_args()
    if not args.confirm_smoke_only_raw:
        parser.error("Verify labels and raw pixels before splitting; then use --confirm-smoke-only-raw. Do not train on rendered boxes or unverified predictions.")
    args.project.mkdir(parents=True, exist_ok=True)
    split_smoke(args.source, args.old_data, args.project)


if __name__ == "__main__":
    main()
