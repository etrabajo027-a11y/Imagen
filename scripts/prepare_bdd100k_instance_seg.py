#!/usr/bin/env python3
"""Validate BDD100K instance-segmentation bitmasks and COCO conversion outputs."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from collections import Counter
from PIL import Image

def find_split(root: Path, split: str) -> Path:
    candidates = [
        root / "bdd100k" / "labels" / "ins_seg" / "bitmasks" / split,
        root / "labels" / "ins_seg" / "bitmasks" / split,
    ]
    for path in candidates:
        if path.is_dir():
            return path
    matches = list(root.glob(f"**/ins_seg/bitmasks/{split}"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No se encontró bitmasks/{split} bajo {root}")

def inspect_masks(path: Path, sample_limit: int = 100):
    files = sorted(path.glob("*.png"))
    if not files:
        raise RuntimeError(f"No hay PNG en {path}")
    category_counts, instance_counts = Counter(), Counter()
    samples, bad_modes = 0, []
    for file in files[:sample_limit]:
        with Image.open(file) as im:
            if im.mode != "RGBA":
                bad_modes.append((file.name, im.mode))
                im = im.convert("RGBA")
            pixels = im
            channels = pixels.split()
            cats, attrs, ann_ids, alpha = [list(ch.getdata()) for ch in channels]
            seen = set()
            for cat, attr, ann in zip(cats, attrs, ann_ids):
                if cat:
                    category_counts[cat] += 1
                    if ann:
                        seen.add((cat, ann))
            instance_counts[file.name] = len(seen)
            samples += 1
    if bad_modes:
        raise RuntimeError(f"Se encontraron máscaras que no son RGBA: {bad_modes[:5]}")
    if not any(instance_counts.values()):
        raise RuntimeError("Las máscaras muestreadas no contienen IDs de instancia")
    return {
        "files": len(files), "sampled_files": samples,
        "category_ids_seen": sorted(category_counts),
        "instances_in_sample": sum(instance_counts.values()),
        "sample_instances_per_image": dict(instance_counts),
    }

def inspect_coco(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    images, anns, cats = data.get("images", []), data.get("annotations", []), data.get("categories", [])
    if not images or not anns or not cats:
        raise RuntimeError(f"COCO incompleto en {path}: images={len(images)}, annotations={len(anns)}, categories={len(cats)}")
    return {"images": len(images), "annotations": len(anns), "categories": cats}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="Raíz tras extraer el ZIP")
    p.add_argument("--coco-dir", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("instance-segmentation-report.json"))
    a = p.parse_args()
    result = {"dataset": "BDD100K 10K instance segmentation"}
    for split in ("train", "val"):
        result[split] = inspect_masks(find_split(a.root, split))
    if a.coco_dir:
        for split in ("train", "val"):
            result[f"coco_{split}"] = inspect_coco(a.coco_dir / f"ins_seg_{split}_coco.json")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
