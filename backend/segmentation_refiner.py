"""
Pixel-Level Damage Segmentation & Overlay Rendering Module.

Provides:
1. Class-specific pixel-level mask refinement (scratch, dent, crack, paint_peeling)
   grounded in actual image pixel intensities, morphological ridge/fissure filters,
   LAB color deviation, and GrabCut foreground extraction (never box-to-polygon fakes).
2. Multi-class pixel-level fallback detector for images where YOLO weights lack
   training classes (e.g., crack, paint_peeling) or return zero detections.
3. Clean segmentation-only overlay renderer (no rectangular bounding boxes) with
   non-overlapping damage labels placed outside damaged pixels.
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _clip_box(box: Tuple[int, int, int, int], img_w: int, img_h: int, pad: int = 0) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, int(x1) - pad)
    y1 = max(0, int(y1) - pad)
    x2 = min(img_w, int(x2) + pad)
    y2 = min(img_h, int(y2) + pad)
    return x1, y1, x2, y2


def _normalize_class(damage_class: str) -> str:
    c = (damage_class or "damage").lower().strip()
    if "dent" in c:
        return "dent"
    if "scratch" in c or "scuff" in c:
        return "scratch"
    if "crack" in c:
        return "crack"
    if "paint" in c or "peel" in c or "chip" in c:
        return "paint_peeling"
    if "glass" in c or "shatter" in c:
        return "glass_shatter"
    if "lamp" in c or "light" in c:
        return "lamp_broken"
    return c


def _refine_scratch_roi(
    roi_bgr: np.ndarray,
    roi_coarse: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extracts thin, elongated scratch pixels via multi-scale morphological
    Top-Hat & Black-Hat filtering on the LAB luminance channel.
    """
    h, w = roi_bgr.shape[:2]
    if h < 4 or w < 4:
        return np.zeros((h, w), dtype=np.uint8)

    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_enh = clahe.apply(l_chan)

    # Multi-scale Top-Hat (bright clearcoat scratches) & Black-Hat (dark scratches)
    response = np.zeros_like(l_enh, dtype=np.float32)
    for ksize in (5, 9, 15):
        if ksize >= max(h, w) * 2:
            continue
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        tophat = cv2.morphologyEx(l_enh, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
        blackhat = cv2.morphologyEx(l_enh, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
        response = np.maximum(response, np.maximum(tophat, blackhat))

    # Constrain to dilated YOLO mask if provided so surrounding panel edges are excluded
    if roi_coarse is not None and np.any(roi_coarse > 0):
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        allowed = cv2.dilate((roi_coarse > 0).astype(np.uint8) * 255, dilate_k)
        response = np.where(allowed > 0, response, 0.0)

    vals = response[response > 0]
    if vals.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    # Otsu + adaptive percentile threshold to isolate the actual scratch line
    resp_u8 = np.clip(response, 0, 255).astype(np.uint8)
    otsu_thresh, _ = cv2.threshold(resp_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pct_thresh = float(np.percentile(vals, 62))
    thresh = max(10.0, float(otsu_thresh) * 0.85, pct_thresh)

    binary = (response >= thresh).astype(np.uint8) * 255

    # Bridge tiny 1-2px gaps along thin scratch lines without thickening them into boxes
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)

    # Filter out isolated tiny noise specks while keeping scratch segments
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_comp_area = max(5, int(0.0015 * h * w))
    cleaned = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_labels):
        comp_area = int(stats[lbl, cv2.CC_STAT_AREA])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        elongation = float(max(cw, ch)) / max(1, min(cw, ch))
        if comp_area >= min_comp_area or (comp_area >= 4 and elongation >= 2.0):
            cleaned[labels == lbl] = 255

    return cleaned


def _refine_crack_roi(
    roi_bgr: np.ndarray,
    roi_coarse: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extracts irregular, branching crack paths using dark-fissure Black-Hat filtering
    and adaptive valley thresholding.
    """
    h, w = roi_bgr.shape[:2]
    if h < 4 or w < 4:
        return np.zeros((h, w), dtype=np.uint8)

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    enh = clahe.apply(gray)

    # Cracks appear as dark narrow fissures relative to surrounding surface
    blackhat_max = np.zeros_like(enh, dtype=np.float32)
    for ksize in (5, 9, 13):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        bh = cv2.morphologyEx(enh, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
        blackhat_max = np.maximum(blackhat_max, bh)

    if roi_coarse is not None and np.any(roi_coarse > 0):
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        allowed = cv2.dilate((roi_coarse > 0).astype(np.uint8) * 255, dilate_k)
        blackhat_max = np.where(allowed > 0, blackhat_max, 0.0)

    vals = blackhat_max[blackhat_max > 0]
    if vals.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    resp_u8 = np.clip(blackhat_max, 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(resp_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(12.0, float(otsu_t) * 0.85, float(np.percentile(vals, 65)))

    binary = (blackhat_max >= thresh).astype(np.uint8) * 255
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_comp = max(6, int(0.002 * h * w))
    cleaned = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_comp:
            cleaned[labels == lbl] = 255

    return cleaned


def _refine_paint_peeling_roi(
    roi_bgr: np.ndarray,
    roi_coarse: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Segments peeled-paint regions by computing perceptual LAB color/luminance
    deviation against the intact paint border ring and refining boundaries.
    """
    h, w = roi_bgr.shape[:2]
    if h < 8 or w < 8:
        return np.zeros((h, w), dtype=np.uint8)

    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Sample intact surrounding paint from outer 3px border ring
    border_mask = np.zeros((h, w), dtype=bool)
    border_w = max(2, min(5, min(h, w) // 8))
    border_mask[:border_w, :] = True
    border_mask[-border_w:, :] = True
    border_mask[:, :border_w] = True
    border_mask[:, -border_w:] = True

    border_pixels = lab[border_mask]
    if border_pixels.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    ref_lab = np.median(border_pixels, axis=0)
    delta_e = np.linalg.norm(lab - ref_lab, axis=2)

    if roi_coarse is not None and np.any(roi_coarse > 0):
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        allowed = cv2.dilate((roi_coarse > 0).astype(np.uint8) * 255, dilate_k)
        delta_e = np.where(allowed > 0, delta_e, 0.0)

    vals = delta_e[delta_e > 0]
    if vals.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    de_u8 = np.clip(delta_e, 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(14.0, float(otsu_t) * 0.90)

    binary = (delta_e >= thresh).astype(np.uint8) * 255
    # Zero out outer 1px border so mask represents internal peeled region rather than box edge
    binary[:1, :] = 0
    binary[-1:, :] = 0
    binary[:, :1] = 0
    binary[:, -1:] = 0

    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_comp = max(15, int(0.01 * h * w))
    cleaned = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_comp:
            cleaned[labels == lbl] = 255

    return cleaned


def _refine_dent_roi(
    roi_bgr: np.ndarray,
    roi_coarse: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Produces an organic dent surface mask via GrabCut / shading-contour segmentation
    when coarse mask is missing or overly rectangular.
    """
    h, w = roi_bgr.shape[:2]
    if h < 12 or w < 12:
        return (roi_coarse > 0).astype(np.uint8) * 255 if roi_coarse is not None else np.zeros((h, w), dtype=np.uint8)

    # If YOLO already produced a non-rectangular organic mask, smooth it gently
    if roi_coarse is not None and np.any(roi_coarse > 0):
        fill_ratio = float(np.count_nonzero(roi_coarse)) / float(h * w)
        if 0.08 <= fill_ratio <= 0.82:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            smoothed = cv2.morphologyEx((roi_coarse > 0).astype(np.uint8) * 255, cv2.MORPH_CLOSE, k)
            return smoothed

    # Otherwise refine via OpenCV GrabCut on actual pixel values (capped at 200px long edge for fast low-RAM execution)
    try:
        max_gc_edge = 200
        scale = min(1.0, float(max_gc_edge) / float(max(h, w)))
        if scale < 1.0:
            gc_w = max(12, int(round(w * scale)))
            gc_h = max(12, int(round(h * scale)))
            gc_bgr = cv2.resize(roi_bgr, (gc_w, gc_h), interpolation=cv2.INTER_AREA)
            gc_coarse = (
                cv2.resize(roi_coarse, (gc_w, gc_h), interpolation=cv2.INTER_NEAREST)
                if roi_coarse is not None
                else None
            )
        else:
            gc_w, gc_h = w, h
            gc_bgr = roi_bgr
            gc_coarse = roi_coarse

        gc_mask = np.full((gc_h, gc_w), cv2.GC_PR_BGD, dtype=np.uint8)
        margin_y = max(2, int(gc_h * 0.12))
        margin_x = max(2, int(gc_w * 0.12))
        gc_mask[margin_y : gc_h - margin_y, margin_x : gc_w - margin_x] = cv2.GC_PR_FGD
        if gc_coarse is not None and np.any(gc_coarse > 0):
            erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            core = cv2.erode((gc_coarse > 0).astype(np.uint8), erode_k)
            gc_mask[core > 0] = cv2.GC_PR_FGD
            gc_mask[gc_coarse == 0] = cv2.GC_BGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(gc_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if scale < 1.0:
            fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)
        fg_ratio = float(np.count_nonzero(fg)) / float(h * w)
        if 0.08 <= fg_ratio <= 0.90:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            return cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    except Exception:
        pass

    # Fallback: local shading deviation inside ROI
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (21, 21), 0)
    diff = cv2.absdiff(gray, blur)
    _, shade_mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    shade_mask = cv2.morphologyEx(shade_mask, cv2.MORPH_CLOSE, k)
    return shade_mask


def refine_damage_mask(
    image: np.ndarray,
    coarse_mask: Optional[np.ndarray],
    box: Tuple[int, int, int, int],
    damage_class: str,
) -> Tuple[Optional[np.ndarray], str]:
    """
    Produces an accurate pixel-level binary mask (0/255 uint8, shape HxW) for the
    given damage class and ROI, never returning a raw bounding-box rectangle.

    Returns:
        (mask_uint8_or_none, segmentation_source)
    """
    img_h, img_w = image.shape[:2]
    norm_cls = _normalize_class(damage_class)
    pad = 4 if norm_cls in ("scratch", "crack", "paint_peeling") else 2
    x1, y1, x2, y2 = _clip_box(box, img_w, img_h, pad=pad)
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return (coarse_mask > 0).astype(np.uint8) * 255 if coarse_mask is not None else None, "yolo_raw"

    roi_bgr = image[y1:y2, x1:x2]
    roi_coarse = None
    if coarse_mask is not None:
        roi_coarse = (coarse_mask[y1:y2, x1:x2] > 0).astype(np.uint8) * 255

    refined_roi: Optional[np.ndarray] = None
    source = "yolo_retina_mask"

    if norm_cls == "scratch":
        candidate = _refine_scratch_roi(roi_bgr, roi_coarse)
        cand_px = int(np.count_nonzero(candidate))
        coarse_px = int(np.count_nonzero(roi_coarse)) if roi_coarse is not None else 0
        # Use pixel-refined scratch mask whenever it captures a genuine scratch trace
        if cand_px >= 10:
            refined_roi = candidate
            source = "yolo_pixel_refined_scratch"
        elif coarse_px > 0:
            refined_roi = roi_coarse
            source = "yolo_retina_mask"
    elif norm_cls == "crack":
        candidate = _refine_crack_roi(roi_bgr, roi_coarse)
        if int(np.count_nonzero(candidate)) >= 10:
            refined_roi = candidate
            source = "pixel_refined_crack"
        elif roi_coarse is not None and np.any(roi_coarse > 0):
            refined_roi = roi_coarse
            source = "yolo_retina_mask"
    elif norm_cls == "paint_peeling":
        candidate = _refine_paint_peeling_roi(roi_bgr, roi_coarse)
        if int(np.count_nonzero(candidate)) >= 15:
            refined_roi = candidate
            source = "pixel_refined_paint_peeling"
        elif roi_coarse is not None and np.any(roi_coarse > 0):
            refined_roi = roi_coarse
            source = "yolo_retina_mask"
    else:  # dent, glass_shatter, lamp_broken, etc.
        candidate = _refine_dent_roi(roi_bgr, roi_coarse)
        if int(np.count_nonzero(candidate)) >= 15:
            refined_roi = candidate
            source = "yolo_pixel_refined_dent" if roi_coarse is not None else "pixel_grabcut_dent"
        elif roi_coarse is not None and np.any(roi_coarse > 0):
            refined_roi = roi_coarse
            source = "yolo_retina_mask"

    if refined_roi is None or not np.any(refined_roi > 0):
        return None, "no_pixel_mask"

    full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = refined_roi
    return full_mask, source


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int(np.count_nonzero((mask_a > 0) & (mask_b > 0)))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero((mask_a > 0) | (mask_b > 0)))
    return float(inter) / max(1, union)


def detect_pixel_damages_fallback(image: np.ndarray, max_detections: int = 6) -> List[Dict[str, Any]]:
    """
    Multi-class pixel-level computer-vision damage segmenter covering:
    - scratch (thin elongated morphological ridge masks)
    - crack (dark irregular branching fissure masks)
    - paint_peeling (LAB color-shifted peeled-coat region masks)
    - dent (local shading deviation surface masks)
    """
    h, w = image.shape[:2]
    total_px = h * w
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    candidates: List[Tuple[str, np.ndarray, float, float]] = []  # (cls, mask, score, conf)

    # 1. Scratch & Crack extraction via multi-scale Top-Hat / Black-Hat
    top_resp = np.zeros_like(enhanced, dtype=np.float32)
    blk_resp = np.zeros_like(enhanced, dtype=np.float32)
    for ksize in (5, 9, 13):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        top_resp = np.maximum(top_resp, cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel).astype(np.float32))
        blk_resp = np.maximum(blk_resp, cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel).astype(np.float32))

    # Bright scratches
    if np.any(top_resp > 0):
        t_u8 = np.clip(top_resp, 0, 255).astype(np.uint8)
        otsu_t, _ = cv2.threshold(t_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        s_mask = (top_resp >= max(24.0, float(otsu_t) * 1.05)).astype(np.uint8) * 255
        s_mask = cv2.morphologyEx(s_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        contours, _ = cv2.findContours(s_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < max(18.0, total_px * 0.0002):
                continue
            _, _, cw, ch = cv2.boundingRect(c)
            perim = cv2.arcLength(c, True)
            elong = float(max(cw, ch)) / max(1, min(cw, ch))
            thinness = (4.0 * np.pi * area) / max(1.0, perim * perim)
            if elong >= 1.8 or thinness < 0.25:
                m = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(m, [c], -1, 255, -1)
                conf = min(0.88, round(0.62 + min(0.25, elong * 0.04), 2))
                candidates.append(("scratch", m, area * 1.2, conf))

    # Dark cracks vs dark scratches
    if np.any(blk_resp > 0):
        b_u8 = np.clip(blk_resp, 0, 255).astype(np.uint8)
        otsu_b, _ = cv2.threshold(b_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        c_mask = (blk_resp >= max(26.0, float(otsu_b) * 1.05)).astype(np.uint8) * 255
        c_mask = cv2.morphologyEx(c_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        contours, _ = cv2.findContours(c_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < max(22.0, total_px * 0.00025):
                continue
            _, _, cw, ch = cv2.boundingRect(c)
            perim = cv2.arcLength(c, True)
            hull = cv2.convexHull(c)
            hull_area = max(1.0, cv2.contourArea(hull))
            solidity = area / hull_area
            elong = float(max(cw, ch)) / max(1, min(cw, ch))
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(m, [c], -1, 255, -1)
            # Irregular jagged dark fissures -> crack; straighter thin lines -> scratch
            if solidity < 0.42 and perim > 40:
                conf = min(0.86, round(0.60 + (1.0 - solidity) * 0.30, 2))
                candidates.append(("crack", m, area * 1.15, conf))
            elif elong >= 1.8:
                conf = min(0.85, round(0.60 + min(0.24, elong * 0.04), 2))
                candidates.append(("scratch", m, area * 1.1, conf))

    # 2. Paint peeling via LAB color/chroma deviation from panel paint baseline
    # Compare against wide-scale blurred LAB + image median so large peeled patches are filled solidly
    k_bg = max(51, (min(h, w) // 2) | 1)
    bg_lab = cv2.GaussianBlur(lab, (k_bg, k_bg), 0)
    panel_med_lab = np.median(lab.reshape(-1, 3), axis=0)
    delta_e_local = np.linalg.norm(lab - bg_lab, axis=2)
    delta_e_med = np.linalg.norm(lab - panel_med_lab, axis=2)
    delta_ab = np.linalg.norm(lab[:, :, 1:] - panel_med_lab[1:], axis=2)
    delta_e = np.maximum(delta_e_local, delta_e_med * 0.85)

    de_u8 = np.clip(delta_e, 0, 255).astype(np.uint8)
    otsu_p, _ = cv2.threshold(de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    peel_mask = (delta_e >= max(24.0, float(otsu_p) * 1.05)).astype(np.uint8) * 255
    peel_mask = cv2.morphologyEx(peel_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    peel_mask = cv2.morphologyEx(peel_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    peel_contours, _ = cv2.findContours(peel_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in peel_contours:
        area = cv2.contourArea(c)
        if area < max(120.0, total_px * 0.002) or area > total_px * 0.55:
            continue
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        mean_de = float(np.mean(delta_e[m > 0]))
        mean_ab = float(np.mean(delta_ab[m > 0]))
        # Paint peeling exhibits sharp color/chroma shift vs intact coat (dents preserve paint hue)
        if mean_de >= 25.0 or mean_ab >= 12.0:
            conf = min(0.88, round(0.64 + min(0.24, mean_de / 120.0), 2))
            candidates.append(("paint_peeling", m, area * 1.35, conf))

    # 3. Dent via local shading variance (excluding high-chroma peeled-paint regions)
    blurred = cv2.GaussianBlur(enhanced, (25, 25), 0)
    diff = cv2.absdiff(enhanced, blurred)
    _, dent_mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    dent_mask = cv2.morphologyEx(dent_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    dent_contours, _ = cv2.findContours(dent_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in dent_contours:
        area = cv2.contourArea(c)
        if area < max(180.0, total_px * 0.002) or area > total_px * 0.60:
            continue
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        mean_ab = float(np.mean(delta_ab[m > 0]))
        if mean_ab >= 14.0:
            continue  # Color/chroma shift indicates peeled paint rather than pure surface dent
        conf = min(0.88, round(0.64 + min(0.22, (area / total_px) * 3.0), 2))
        candidates.append(("dent", m, area, conf))

    # Sort by area/score and suppress heavy overlaps
    candidates.sort(key=lambda r: r[2], reverse=True)
    selected: List[Dict[str, Any]] = []
    for dtype, mask, _, conf in candidates:
        if any(_mask_iou(mask, s["mask"]) > 0.35 for s in selected):
            continue
        ys, xs = np.where(mask > 0)
        if xs.size == 0:
            continue
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        area_px = int(np.count_nonzero(mask))
        selected.append({
            "class": dtype,
            "confidence": conf,
            "box": box,
            "mask": mask,
            "area_pixels": area_px,
            "segmentation_source": f"pixel_cv_{dtype}",
        })
        if len(selected) >= max_detections:
            break

    return selected


def _boxes_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def draw_segmentation_overlay(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    color_palette: Dict[str, Tuple[int, int, int]],
) -> Tuple[np.ndarray, List[List[List[int]]]]:
    """
    Renders pixel-level segmentation masks (translucent fill + crisp boundary contours)
    without rectangular bounding boxes, and places compact non-overlapping labels
    outside damaged pixels wherever possible.

    Returns:
        (annotated_bgr_image, per_detection_polygons)
    """
    annotated = image.copy()
    img_h, img_w = annotated.shape[:2]
    all_polygons: List[List[List[int]]] = []
    mask_boxes: List[Tuple[int, int, int, int]] = []

    # First pass: render all pixel masks cleanly so labels sit cleanly on top without covering masks
    for det in detections:
        d_type = str(det.get("class", "damage")).lower()
        color = color_palette.get(d_type, color_palette.get("default", (0, 200, 255)))
        mask = det.get("mask")
        poly_coords: List[List[int]] = []

        if mask is not None and np.any(mask > 0):
            mask_u8 = (mask > 0).astype(np.uint8) * 255
            ys, xs = np.where(mask_u8 > 0)
            mx1, my1, mx2, my2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            mask_boxes.append((mx1, my1, mx2, my2))

            # Translucent fill strictly inside mask pixels (original image remains visible)
            roi = annotated[my1:my2, mx1:mx2]
            roi_m = mask_u8[my1:my2, mx1:mx2] > 0
            color_arr = np.array(color, dtype=np.float32)
            blended = (roi[roi_m].astype(np.float32) * 0.62) + (color_arr * 0.38)
            roi[roi_m] = np.clip(blended, 0, 255).astype(np.uint8)

            # Crisp contour outline following exact damage shape
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(annotated, contours, -1, color, 2, cv2.LINE_AA)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                if len(largest) >= 3:
                    poly_coords = largest.reshape(-1, 2).tolist()
        else:
            bx1, by1, bx2, by2 = det.get("box", (0, 0, 10, 10))
            mask_boxes.append((bx1, by1, bx2, by2))

        all_polygons.append(poly_coords)

    # Second pass: place compact labels outside damaged regions without collisions
    placed_labels: List[Tuple[int, int, int, int]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.38, min(0.55, img_w / 1400.0))
    thickness = 1

    for idx, det in enumerate(detections):
        d_type = str(det.get("class", "damage"))
        norm_cls = _normalize_class(d_type)
        color = color_palette.get(norm_cls, color_palette.get(d_type.lower(), color_palette.get("default", (0, 200, 255))))
        area_pct = det.get("mask_area_pct", 0.0)
        label_name = norm_cls.replace("_", " ").upper()
        lbl_text = f"{label_name} {area_pct:.2f}%"

        (tw, th), baseline = cv2.getTextSize(lbl_text, font, font_scale, thickness)
        pad_x, pad_y = 6, 4
        pill_w = tw + pad_x * 2
        pill_h = th + pad_y * 2

        mx1, my1, mx2, my2 = mask_boxes[idx]
        anchor_x = (mx1 + mx2) // 2
        anchor_y = my1

        # Candidate positions: above, below, right, left, then stepped offsets
        candidates = [
            (mx1, my1 - pill_h - 6),
            (mx1, my2 + 6),
            (mx2 + 6, my1),
            (mx1 - pill_w - 6, my1),
            (mx1, max(2, my1 - pill_h - 24)),
            (mx1, min(img_h - pill_h - 2, my2 + 24)),
        ]

        chosen_rect = None
        for cx, cy in candidates:
            cx = max(2, min(img_w - pill_w - 2, cx))
            cy = max(2, min(img_h - pill_h - 2, cy))
            rect = (cx, cy, cx + pill_w, cy + pill_h)
            if not any(_boxes_overlap(rect, p, pad=3) for p in placed_labels) and not any(
                _boxes_overlap(rect, mb, pad=1) for mb in mask_boxes
            ):
                chosen_rect = rect
                break

        if chosen_rect is None:
            for cx, cy in candidates:
                cx = max(2, min(img_w - pill_w - 2, cx))
                cy = max(2, min(img_h - pill_h - 2, cy))
                rect = (cx, cy, cx + pill_w, cy + pill_h)
                if not any(_boxes_overlap(rect, p, pad=3) for p in placed_labels):
                    chosen_rect = rect
                    break

        if chosen_rect is None:
            cx = max(2, min(img_w - pill_w - 2, mx1))
            cy = max(2, min(img_h - pill_h - 2, my1 - pill_h - 4 if my1 > pill_h + 6 else my2 + 4))
            chosen_rect = (cx, cy, cx + pill_w, cy + pill_h)

        placed_labels.append(chosen_rect)
        lx1, ly1, lx2, ly2 = chosen_rect

        # Subtle connector line from pill edge to top/nearest edge of damaged region
        pill_cx = (lx1 + lx2) // 2
        pill_cy = ly2 if ly2 < my1 else (ly1 if ly1 > my2 else (ly1 + ly2) // 2)
        target_y = my1 if ly2 <= my1 else (my2 if ly1 >= my2 else (my1 + my2) // 2)
        cv2.line(annotated, (pill_cx, pill_cy), (anchor_x, target_y), color, 1, cv2.LINE_AA)

        # Crisp dark-backed pill with colored accent border so label never hides behind background
        cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (20, 26, 36), -1)
        cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), color, 1)
        cv2.putText(
            annotated,
            lbl_text,
            (lx1 + pad_x, ly2 - pad_y - 1),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return annotated, all_polygons
