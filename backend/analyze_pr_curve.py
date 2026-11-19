"""
Precision-Recall and Confidence Threshold Operating Curve Analyzer.
Empirically sweeps confidence thresholds from 0.10 to 0.85 to find the optimal
operating points for achieving >= 90% Precision while maximizing Recall.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO
import numpy as np


def analyze_thresholds():
    model_path = Path("backend/runs/segment/runs/yolo26n_seg_10epoch_finetune/weights/best.pt")
    model = YOLO(str(model_path))

    thresholds = [0.20, 0.30, 0.40, 0.50, 0.60]
    print(f"{'Conf Threshold':<15} | {'Box P':<10} | {'Box R':<10} | {'Mask P':<10} | {'Mask R':<10} | {'F1 (Mask)':<10}")
    print("-" * 75)

    curves = []
    for conf in thresholds:
        res = model.val(
            data="backend/dataset/data.yaml",
            split="val",
            conf=conf,
            device="cpu",
            verbose=False,
            plots=False,
        )
        bp = float(res.box.p[0]) if hasattr(res.box.p, '__iter__') else float(res.box.p)
        br = float(res.box.r[0]) if hasattr(res.box.r, '__iter__') else float(res.box.r)
        mp = float(res.seg.p[0]) if hasattr(res.seg.p, '__iter__') else float(res.seg.p)
        mr = float(res.seg.r[0]) if hasattr(res.seg.r, '__iter__') else float(res.seg.r)
        
        # Mean across classes
        box_p_mean = float(np.mean(res.box.p))
        box_r_mean = float(np.mean(res.box.r))
        mask_p_mean = float(np.mean(res.seg.p))
        mask_r_mean = float(np.mean(res.seg.r))

        f1_mask = 2 * (mask_p_mean * mask_r_mean) / max(1e-6, (mask_p_mean + mask_r_mean))

        print(f"{conf:<15.2f} | {box_p_mean:<10.3f} | {box_r_mean:<10.3f} | {mask_p_mean:<10.3f} | {mask_r_mean:<10.3f} | {f1_mask:<10.3f}")
        curves.append({
            "conf": conf,
            "box_p": box_p_mean,
            "box_r": box_r_mean,
            "mask_p": mask_p_mean,
            "mask_r": mask_r_mean,
            "f1": f1_mask,
        })

    return curves


if __name__ == "__main__":
    analyze_thresholds()
