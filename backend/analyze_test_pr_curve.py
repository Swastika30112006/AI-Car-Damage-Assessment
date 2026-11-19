"""
Evaluate Threshold Sweep on the HELD-OUT TEST SPLIT.
"""

from ultralytics import YOLO
import numpy as np

model = YOLO("backend/runs/segment/runs/yolo26n_seg_10epoch_finetune/weights/best.pt")
thresholds = [0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60]

print(f"{'Conf Threshold':<15} | {'Box P':<10} | {'Box R':<10} | {'Mask P':<10} | {'Mask R':<10} | {'F1 (Mask)':<10}")
print("-" * 75)

for conf in thresholds:
    res = model.val(
        data="backend/dataset/data.yaml",
        split="test",
        conf=conf,
        device="cpu",
        verbose=False,
        plots=False,
    )
    bp = float(np.mean(res.box.p))
    br = float(np.mean(res.box.r))
    mp = float(np.mean(res.seg.p))
    mr = float(np.mean(res.seg.r))
    f1 = 2 * (mp * mr) / max(1e-6, (mp + mr))
    print(f"{conf:<15.2f} | {bp:<10.3f} | {br:<10.3f} | {mp:<10.3f} | {mr:<10.3f} | {f1:<10.3f}")
