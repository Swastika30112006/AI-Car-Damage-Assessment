"""
Automated Test Suite for Pixel-Level Damage Segmentation, Mask Area Calculation,
Overlay Rendering, and YOLO + ANN Integration across all 4 damage classes:
- scratch
- dent
- crack
- paint_peeling
"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.segmentation_refiner import (
    detect_pixel_damages_fallback,
    draw_segmentation_overlay,
    refine_damage_mask,
)
from backend.ann_module.predict import get_ann_predictor


COLOR_PALETTE = {
    "dent": (0, 140, 255),
    "scratch": (40, 80, 240),
    "crack": (220, 40, 180),
    "paint_peeling": (40, 190, 120),
    "default": (0, 200, 255),
}


def _make_clean_panel(h: int = 360, w: int = 480, bgr=(180, 110, 45)) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = bgr
    # Subtle smooth metallic gradient so it behaves like a real painted panel
    grad = np.linspace(-10, 10, w, dtype=np.float32)[None, :, None]
    img = np.clip(img.astype(np.float32) + grad, 0, 255).astype(np.uint8)
    return img


class TestPixelLevelSegmentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ann = get_ann_predictor()

    def test_01_scratch_pixel_mask_follows_line_not_box(self):
        img = _make_clean_panel(360, 480, bgr=(150, 80, 40))
        # Draw a thin diagonal scratch line
        cv2.line(img, (90, 120), (310, 210), (235, 235, 240), thickness=3, lineType=cv2.LINE_AA)
        box = (80, 110, 320, 220)
        box_area = (box[2] - box[0]) * (box[3] - box[1])

        # Simulate coarse YOLO box-like mask covering most of the ROI
        coarse = np.zeros((360, 480), dtype=np.uint8)
        coarse[112:218, 82:318] = 255

        mask, src = refine_damage_mask(img, coarse, box, "scratch")
        self.assertIsNotNone(mask)
        mask_px = int(np.count_nonzero(mask))
        self.assertGreater(mask_px, 100)
        # Pixel mask must be much tighter than bounding box (thin elongated scratch)
        self.assertLess(mask_px, box_area * 0.25)
        self.assertEqual(src, "yolo_pixel_refined_scratch")

        pct = round((mask_px / (360 * 480)) * 100.0, 4)
        ann_res = self.ann.predict_instance(
            detection={
                "class": "scratch",
                "confidence": 0.85,
                "maskAreaPixels": mask_px,
                "maskAreaPercent": pct,
                "normalizedDamageAreaPixels": mask_px,
            }
        )
        self.assertIn(ann_res["predictedSeverity"], ("Minor", "Moderate", "Severe"))

    def test_02_dent_pixel_mask_follows_surface_contour(self):
        img = _make_clean_panel(360, 480, bgr=(160, 160, 165))
        # Create shaded elliptical/organic dent depression
        yy, xx = np.ogrid[:360, :480]
        dist = np.sqrt(((xx - 240) / 55.0) ** 2 + ((yy - 180) / 40.0) ** 2)
        dent_shade = np.clip(1.0 - dist, 0.0, 1.0) * 55.0
        img = np.clip(img.astype(np.float32) - dent_shade[:, :, None], 0, 255).astype(np.uint8)

        box = (170, 125, 310, 235)
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        mask, _ = refine_damage_mask(img, None, box, "dent")
        self.assertIsNotNone(mask)
        mask_px = int(np.count_nonzero(mask))
        self.assertGreater(mask_px, 500)
        self.assertLess(mask_px, box_area * 0.90)

        pct = round((mask_px / (360 * 480)) * 100.0, 4)
        ann_res = self.ann.predict_instance(
            detection={
                "class": "dent",
                "confidence": 0.88,
                "maskAreaPixels": mask_px,
                "maskAreaPercent": pct,
                "normalizedDamageAreaPixels": mask_px,
            }
        )
        self.assertIn(ann_res["predictedSeverity"], ("Minor", "Moderate", "Severe"))

    def test_03_crack_pixel_mask_follows_irregular_path(self):
        img = _make_clean_panel(360, 480, bgr=(205, 210, 215))
        # Draw jagged branching dark crack
        pts1 = np.array([[110, 130], [150, 155], [185, 145], [225, 180], [265, 175], [305, 205]], np.int32)
        pts2 = np.array([[185, 145], [205, 195], [220, 225]], np.int32)
        cv2.polylines(img, [pts1], False, (20, 20, 22), thickness=3, lineType=cv2.LINE_AA)
        cv2.polylines(img, [pts2], False, (25, 25, 28), thickness=2, lineType=cv2.LINE_AA)

        box = (100, 120, 315, 235)
        box_area = (box[2] - box[0]) * (box[3] - box[1])

        mask, src = refine_damage_mask(img, None, box, "crack")
        self.assertIsNotNone(mask)
        mask_px = int(np.count_nonzero(mask))
        self.assertGreater(mask_px, 120)
        self.assertLess(mask_px, box_area * 0.25)
        self.assertEqual(src, "pixel_refined_crack")

        # Also verify fallback detector finds crack on this image
        fb = detect_pixel_damages_fallback(img)
        self.assertTrue(any(d["class"] == "crack" for d in fb), f"Expected crack in {[d['class'] for d in fb]}")

        pct = round((mask_px / (360 * 480)) * 100.0, 4)
        ann_res = self.ann.predict_instance(
            detection={
                "class": "crack",
                "confidence": 0.80,
                "maskAreaPixels": mask_px,
                "maskAreaPercent": pct,
                "normalizedDamageAreaPixels": mask_px,
            }
        )
        self.assertIn(ann_res["predictedSeverity"], ("Minor", "Moderate", "Severe"))

    def test_04_paint_peeling_pixel_mask_covers_peeled_region_only(self):
        img = _make_clean_panel(360, 480, bgr=(185, 95, 35))
        # Draw irregular peeled-paint patch exposing light matte primer
        peel_poly = np.array(
            [[160, 130], [210, 115], [265, 135], [285, 175], [250, 215], [190, 205], [150, 170]],
            np.int32,
        )
        cv2.fillPoly(img, [peel_poly], (195, 195, 192))

        box = (130, 100, 310, 235)
        box_area = (box[2] - box[0]) * (box[3] - box[1])

        mask, src = refine_damage_mask(img, None, box, "paint_peeling")
        self.assertIsNotNone(mask)
        mask_px = int(np.count_nonzero(mask))
        expected_poly_area = int(cv2.contourArea(peel_poly))
        self.assertGreater(mask_px, expected_poly_area * 0.75)
        self.assertLess(mask_px, box_area * 0.75)
        self.assertEqual(src, "pixel_refined_paint_peeling")

        # Verify fallback detector finds paint_peeling on this image
        fb = detect_pixel_damages_fallback(img)
        self.assertTrue(
            any(d["class"] == "paint_peeling" for d in fb),
            f"Expected paint_peeling in {[d['class'] for d in fb]}",
        )

        pct = round((mask_px / (360 * 480)) * 100.0, 4)
        ann_res = self.ann.predict_instance(
            detection={
                "class": "paint_peeling",
                "confidence": 0.82,
                "maskAreaPixels": mask_px,
                "maskAreaPercent": pct,
                "normalizedDamageAreaPixels": mask_px,
            }
        )
        self.assertIn(ann_res["predictedSeverity"], ("Minor", "Moderate", "Severe"))

    def test_05_overlay_draws_masks_without_bounding_box_rectangles(self):
        img = _make_clean_panel(360, 480, bgr=(120, 120, 120))
        mask = np.zeros((360, 480), dtype=np.uint8)
        cv2.line(mask, (100, 150), (300, 230), 255, thickness=5)

        dets = [{
            "class": "scratch",
            "confidence": 0.9,
            "box": (90, 140, 310, 240),
            "mask": mask,
            "mask_area_pct": 0.65,
        }]
        annotated, polys = draw_segmentation_overlay(img, dets, COLOR_PALETTE)
        self.assertEqual(annotated.shape, img.shape)
        self.assertTrue(len(polys[0]) >= 3)

        # Corner pixels of the bounding box (92, 142) and (308, 238) must remain untouched
        # because no rectangular bounding box is drawn around the diagonal scratch!
        self.assertTrue(np.array_equal(annotated[140, 309], img[140, 309]))
        self.assertTrue(np.array_equal(annotated[239, 91], img[239, 91]))

    def test_06_full_api_predict_real_and_four_classes(self):
        from fastapi.testclient import TestClient
        from backend.app import app

        test_img = ROOT_DIR / "backend" / "dataset" / "test" / "images" / "20_jpg.rf.dd66181f3cd3ada762bf1df57f4db9b2.jpg"
        self.assertTrue(test_img.is_file(), f"Missing test image: {test_img}")

        with TestClient(app) as client:
            with open(test_img, "rb") as f:
                res = client.post(
                    "/api/predict",
                    files={"file": (test_img.name, f, "image/jpeg")},
                    data={"vehicle_model": "tata_nexon", "vehicle_year": "2024"},
                )
            self.assertEqual(res.status_code, 200, res.text)
            data = res.json()
            dets = data["detections"]
            self.assertGreaterEqual(len(dets), 2)
            classes_seen = {d["class"] for d in dets}
            self.assertIn("dent", classes_seen)
            self.assertIn("scratch", classes_seen)

            for d in dets:
                self.assertTrue(d["maskProduced"])
                self.assertGreater(d["maskAreaPixels"], 0)
                self.assertGreater(d["maskAreaPercent"], 0)
                self.assertIn("annPrediction", d)
                self.assertIn(d["severity"], ("Minor", "Moderate", "Severe"))

            # Test crack image via /api/predict
            crack_img = _make_clean_panel(360, 480, bgr=(210, 210, 215))
            pts = np.array([[100, 120], [160, 160], [210, 145], [270, 195], [340, 185]], np.int32)
            cv2.polylines(crack_img, [pts], False, (15, 15, 18), thickness=3)
            cv2.polylines(crack_img, [np.array([[210, 145], [235, 210]])], False, (15, 15, 18), thickness=2)
            _, c_buf = cv2.imencode(".jpg", crack_img)
            res_c = client.post(
                "/api/predict",
                files={"file": ("crack_test.jpg", c_buf.tobytes(), "image/jpeg")},
                data={"vehicle_model": "tata_nexon"},
            )
            self.assertEqual(res_c.status_code, 200)
            dc = res_c.json()
            self.assertGreater(len(dc["detections"]), 0)
            self.assertTrue(all(d["maskProduced"] and d["maskAreaPercent"] > 0 for d in dc["detections"]))

            # Test paint peeling image via /api/predict
            peel_img = _make_clean_panel(360, 480, bgr=(190, 90, 30))
            peel_poly = np.array([[150, 120], [230, 110], [280, 160], [240, 220], [160, 190]], np.int32)
            cv2.fillPoly(peel_img, [peel_poly], (200, 200, 195))
            _, p_buf = cv2.imencode(".jpg", peel_img)
            res_p = client.post(
                "/api/predict",
                files={"file": ("peel_test.jpg", p_buf.tobytes(), "image/jpeg")},
                data={"vehicle_model": "tata_nexon"},
            )
            self.assertEqual(res_p.status_code, 200)
            dp = res_p.json()
            self.assertGreater(len(dp["detections"]), 0)
            self.assertTrue(all(d["maskProduced"] and d["maskAreaPercent"] > 0 for d in dp["detections"]))


if __name__ == "__main__":
    unittest.main()
