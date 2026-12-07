"""
Lightweight ONNX Runtime inference wrapper for YOLO26n-seg segmentation weights.
Eliminates PyTorch/Ultralytics runtime memory overhead on 512 MB cloud containers
while producing numerically identical boxes, confidences, classes, and masks.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except Exception:
    ORT_AVAILABLE = False


def _letterbox(image: np.ndarray, new_shape: int = 640) -> Tuple[np.ndarray, float, int, int, int, int]:
    h, w = image.shape[:2]
    ratio = min(float(new_shape) / float(h), float(new_shape) / float(w))
    nw = max(1, int(round(w * ratio)))
    nh = max(1, int(round(h * ratio)))
    dw = (new_shape - nw) / 2.0
    dh = (new_shape - nh) / 2.0
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (w, h) != (nw, nh) else image
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, ratio, left, right, top, bottom


class ONNXYOLOSegModel:
    """Lightweight CPU ONNXRuntime segmentation runner matching YOLO26n-seg."""

    def __init__(self, onnx_path: Path, class_names: Optional[Dict[int, str]] = None):
        if not ORT_AVAILABLE:
            raise RuntimeError("onnxruntime is not installed")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.names = class_names or {0: "dent", 1: "scratch"}

    def predict_candidates(
        self,
        image: np.ndarray,
        img_w: int,
        img_h: int,
        imgsz: int = 640,
        conf_thr: float = 0.22,
        iou_thr: float = 0.45,
        tile_rect: Optional[Tuple[int, int, int, int]] = None,
        per_class_min_conf: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Runs segmentation on an image (or tile crop) and maps boxes + binary masks
        directly into full-image (img_h, img_w) coordinates.
        """
        crop_h, crop_w = image.shape[:2]
        lb, ratio, left, right, top, bottom = _letterbox(image, imgsz)
        lb_h, lb_w = lb.shape[:2]

        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
        out0, out1 = self.session.run(None, {self.input_name: blob})

        # Handle both (1, 38, 8400) anchor layout and (1, N, 38) layout
        raw = out0[0]
        preds = raw.T if raw.shape[0] <= 64 and raw.shape[1] > raw.shape[0] else raw
        num_classes = len(self.names)
        scores = preds[:, 4 : 4 + num_classes]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(preds)), cls_ids]
        keep = confs >= conf_thr
        if not np.any(keep):
            return []

        preds = preds[keep]
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5

        # Class-aware NMS via coordinate offset (matches Ultralytics agnostic_nms=False)
        offsets = cls_ids.astype(np.float32) * float(imgsz * 2)
        nms_boxes = np.stack([x1 + offsets, y1 + offsets, bw, bh], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), conf_thr, iou_thr)
        if len(idxs) == 0:
            return []
        idxs = np.array(idxs).flatten()

        protos = out1[0]  # (32, mh, mw)
        ox, oy = (tile_rect[0], tile_rect[1]) if tile_rect is not None else (0, 0)
        tw = (tile_rect[2] - tile_rect[0]) if tile_rect is not None else img_w
        th = (tile_rect[3] - tile_rect[1]) if tile_rect is not None else img_h

        candidates: List[Dict[str, Any]] = []
        y_end = lb_h - bottom if (lb_h - bottom) > top else lb_h
        x_end = lb_w - right if (lb_w - right) > left else lb_w

        for i in idxs:
            cid = int(cls_ids[i])
            name = self.names.get(cid, "damage")
            conf = float(confs[i])
            if per_class_min_conf is not None:
                min_thr = per_class_min_conf.get(str(name).lower(), conf_thr)
                if conf < min_thr:
                    continue

            bx1 = float(x1[i])
            by1 = float(y1[i])
            bx2 = bx1 + float(bw[i])
            by2 = by1 + float(bh[i])

            box = (
                max(0, min(img_w - 1, int(round((bx1 - left) / ratio + ox)))),
                max(0, min(img_h - 1, int(round((by1 - top) / ratio + oy)))),
                max(1, min(img_w, int(round((bx2 - left) / ratio + ox)))),
                max(1, min(img_h, int(round((by2 - top) / ratio + oy)))),
            )
            if box[2] <= box[0] + 2 or box[3] <= box[1] + 2:
                continue

            # Decode segmentation mask from linear combination of prototypes
            coeff = preds[i, 4 + num_classes :]
            m_logit = np.tensordot(coeff, protos, axes=(0, 0))
            m_prob = 1.0 / (1.0 + np.exp(-np.clip(m_logit, -20.0, 20.0)))
            m_lb = cv2.resize(m_prob.astype(np.float32), (lb_w, lb_h), interpolation=cv2.INTER_LINEAR)

            mask_lb = np.zeros((lb_h, lb_w), dtype=np.uint8)
            mx1 = max(0, int(round(bx1)))
            my1 = max(0, int(round(by1)))
            mx2 = min(lb_w, int(round(bx2)))
            my2 = min(lb_h, int(round(by2)))
            if mx2 > mx1 and my2 > my1:
                mask_lb[my1:my2, mx1:mx2] = (m_lb[my1:my2, mx1:mx2] > 0.5).astype(np.uint8) * 255

            unpad = mask_lb[top:y_end, left:x_end]
            if unpad.size == 0:
                continue

            if tile_rect is None:
                coarse_mask = (
                    cv2.resize(unpad, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                    if unpad.shape[:2] != (img_h, img_w)
                    else unpad
                )
            else:
                tile_mask = (
                    cv2.resize(unpad, (max(1, tw), max(1, th)), interpolation=cv2.INTER_NEAREST)
                    if unpad.shape[:2] != (th, tw)
                    else unpad
                )
                coarse_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                tx1, ty1, tx2, ty2 = tile_rect
                coarse_mask[ty1:ty2, tx1:tx2] = tile_mask

            candidates.append({
                "class": name,
                "confidence": conf,
                "box": box,
                "coarse_mask": coarse_mask,
            })

        return candidates
