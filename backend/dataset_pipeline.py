"""
Dataset Integration, Validation, and Leakage Prevention Pipeline.
Validates YOLO-format segmentation datasets, checks image integrity,
computes class distributions, verifies polygon bounds, and checks split isolation.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np


class DatasetValidator:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.splits = ["train", "valid", "test"]

    @staticmethod
    def compute_file_hash(filepath: Path) -> str:
        hasher = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def validate_dataset(self) -> Dict[str, Any]:
        report = {
            "splits": {},
            "class_distribution": {},
            "split_leakage_detected": False,
            "corrupted_images": [],
            "invalid_labels": [],
            "summary": {},
        }

        split_hashes: Dict[str, Set[str]] = {s: set() for s in self.splits}
        total_valid_images = 0
        total_valid_annotations = 0

        for split in self.splits:
            img_dir = self.dataset_dir / split / "images"
            lbl_dir = self.dataset_dir / split / "labels"

            if not img_dir.is_dir():
                report["splits"][split] = {"error": f"Images directory {img_dir} does not exist"}
                continue

            images = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg")))
            split_info = {
                "image_count": len(images),
                "label_count": 0,
                "classes_found": {},
                "corrupt_count": 0,
            }

            for img_path in images:
                # 1. Image read integrity check
                try:
                    img = cv2.imread(str(img_path))
                    if img is None or img.size == 0:
                        report["corrupted_images"].append(str(img_path))
                        split_info["corrupt_count"] += 1
                        continue
                except Exception as e:
                    report["corrupted_images"].append(f"{img_path}: {e}")
                    split_info["corrupt_count"] += 1
                    continue

                # 2. Split hash to verify zero data leakage
                h = self.compute_file_hash(img_path)
                split_hashes[split].add(h)
                total_valid_images += 1

                # 3. Label verification
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if lbl_path.is_file():
                    split_info["label_count"] += 1
                    try:
                        with open(lbl_path, "r", encoding="utf-8") as lf:
                            for line_idx, line in enumerate(lf):
                                parts = line.strip().split()
                                if not parts:
                                    continue
                                class_id = int(parts[0])
                                coords = [float(p) for p in parts[1:]]

                                # Verify coords are pairs and bounded [0, 1]
                                if len(coords) < 6 or len(coords) % 2 != 0:
                                    report["invalid_labels"].append(
                                        f"{lbl_path.name}:{line_idx+1} - Polygon has odd or insufficient vertices"
                                    )
                                any_out_of_bounds = any(c < -0.05 or c > 1.05 for c in coords)
                                if any_out_of_bounds:
                                    report["invalid_labels"].append(
                                        f"{lbl_path.name}:{line_idx+1} - Coordinates out of [0, 1] range"
                                    )

                                split_info["classes_found"][class_id] = split_info["classes_found"].get(class_id, 0) + 1
                                report["class_distribution"][class_id] = report["class_distribution"].get(class_id, 0) + 1
                                total_valid_annotations += 1
                    except Exception as le:
                        report["invalid_labels"].append(f"{lbl_path.name}: {le}")

            report["splits"][split] = split_info

        # Check leakage across splits
        pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
        leakage = {}
        for s1, s2 in pairs:
            overlap = split_hashes[s1].intersection(split_hashes[s2])
            if overlap:
                report["split_leakage_detected"] = True
                leakage[f"{s1}_vs_{s2}"] = len(overlap)

        report["leakage_details"] = leakage
        report["summary"] = {
            "total_images": total_valid_images,
            "total_annotations": total_valid_annotations,
            "leakage_clean": not report["split_leakage_detected"],
            "corrupt_images_found": len(report["corrupted_images"]),
            "invalid_labels_found": len(report["invalid_labels"]),
        }
        return report


def convert_coco_to_yolo_seg(coco_json_path: Path, output_dir: Path, img_width: int, img_height: int):
    """Utility to convert COCO format polygon annotations to YOLO segmentation format."""
    with open(coco_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    output_dir.mkdir(parents=True, exist_ok=True)
    images = {img["id"]: img for img in data.get("images", [])}
    annotations = data.get("annotations", [])

    per_image_labels: Dict[int, List[str]] = {}
    for ann in annotations:
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        segmentation = ann.get("segmentation", [])
        if not segmentation or not isinstance(segmentation, list):
            continue

        for seg in segmentation:
            if len(seg) < 6:
                continue
            # Normalize points
            normalized = []
            for i in range(0, len(seg), 2):
                x = seg[i] / img_width
                y = seg[i + 1] / img_height
                normalized.extend([f"{x:.6f}", f"{y:.6f}"])
            line = f"{cat_id} " + " ".join(normalized)
            per_image_labels.setdefault(img_id, []).append(line)

    for img_id, lines in per_image_labels.items():
        if img_id in images:
            filename = Path(images[img_id]["file_name"]).stem + ".txt"
            with open(output_dir / filename, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent / "dataset"
    validator = DatasetValidator(base_dir)
    print("Running dataset validation...")
    results = validator.validate_dataset()
    print("Validation Results Summary:")
    print(json.dumps(results["summary"], indent=2))
    print("Class Distribution:", results["class_distribution"])
    print("Splits Breakdown:", json.dumps(results["splits"], indent=2))
    if results["leakage_details"]:
        print("Leakage detected:", results["leakage_details"])
    else:
        print("Zero data leakage confirmed across train, valid, and test splits!")
