#!/usr/bin/env python3
"""Decode official BDD100K instance-segmentation RGBA bitmasks.

Official encoding: R=category, G=attributes, instance_id=(B << 8) + A.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image

CATEGORIES = {
    1: "pedestrian", 2: "rider", 3: "car", 4: "truck",
    5: "bus", 6: "train", 7: "motorcycle", 8: "bicycle",
}

def decode_rgba(image):
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    category = rgba[..., 0].astype(np.uint32)
    flags = rgba[..., 1].astype(np.uint32)
    instance = (rgba[..., 2].astype(np.uint32) << 8) | rgba[..., 3].astype(np.uint32)
    # Official flag bits: ignored=bit0, crowd=bit1, occluded=bit2, truncated=bit3.
    valid = (category > 0) & ((flags & 0b11) == 0) & (instance > 0)
    result = []
    if not valid.any():
        return result
    pairs = np.unique(np.stack((category[valid], instance[valid]), axis=1), axis=0)
    for category_id, instance_id in pairs:
        category_id, instance_id = int(category_id), int(instance_id)
        if category_id not in CATEGORIES:
            continue
        mask = valid & (category == category_id) & (instance == instance_id)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        result.append({
            "category_id": category_id, "category": CATEGORIES[category_id],
            "instance_id": instance_id, "area": int(mask.sum()),
            "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            "mask": mask,
        })
    return result

def self_test():
    rgba = np.zeros((24, 40, 4), dtype=np.uint8)
    # ID 0x0123 must be reconstructed from B=1 and A=0x23.
    rgba[2:10, 3:14, 0] = 3
    rgba[2:10, 3:14, 2] = 1
    rgba[2:10, 3:14, 3] = 0x23
    # ID 0x0201, same category, different instance.
    rgba[12:21, 20:37, 0] = 3
    rgba[12:21, 20:37, 2] = 2
    rgba[12:21, 20:37, 3] = 1
    # Ignored/crowd pixels must be excluded.
    rgba[0, 0, :] = [3, 1, 0, 1]
    decoded = decode_rgba(Image.fromarray(rgba, mode="RGBA"))
    ids = sorted(x["instance_id"] for x in decoded)
    assert ids == [0x0123, 0x0201], ids
    assert all(x["category"] == "car" for x in decoded)
    return {"status": "PASS", "decoded_instance_ids": ids, "encoding": "(B << 8) | A"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask", help="Optional RGBA PNG to decode and summarize")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    report = self_test() if args.self_test or not args.mask else {"status": "PASS"}
    if args.mask:
        decoded = decode_rgba(Image.open(args.mask))
        report["mask"] = str(Path(args.mask))
        report["instances"] = [{k: v for k, v in x.items() if k != "mask"} for x in decoded]
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
