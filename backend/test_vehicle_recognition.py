"""
Test Suite for Automatic Vehicle Recognition and Confirmation Workflow.
Validates:
1. Automatic Identification endpoint (/api/vehicle/identify)
2. Confidence-aware behavior and candidate generation
3. User confirmation integration with repair cost and component mapping
4. Manual vehicle correction
5. Fallback behavior when vehicle is unknown or unrecognized
"""

import sys
from pathlib import Path

# Ensure root workspace is on sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import cv2
import numpy as np
from fastapi.testclient import TestClient
from backend.app import app


def create_synthetic_car_image(w=640, h=420) -> bytes:
    """Generates synthetic image with vehicle silhouette and damage area."""
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    # Ground shadow
    cv2.rectangle(img, (50, 360), (590, 400), (80, 80, 80), -1)
    # Vehicle main body (aspect ratio ~ 1.52)
    cv2.rectangle(img, (80, 180), (560, 350), (40, 60, 180), -1)
    # Greenhouse / roofline
    pts = np.array([[180, 180], [240, 90], [440, 90], [510, 180]], np.int32)
    cv2.fillPoly(img, [pts], (60, 80, 200))
    # Windshield / windows
    win_pts = np.array([[195, 175], [245, 105], [435, 105], [495, 175]], np.int32)
    cv2.fillPoly(img, [win_pts], (230, 240, 250))
    # Wheels
    cv2.circle(img, (180, 350), 45, (30, 30, 30), -1)
    cv2.circle(img, (460, 350), 45, (30, 30, 30), -1)
    # Front bumper dent damage patch
    cv2.rectangle(img, (90, 260), (160, 310), (15, 25, 90), -1)

    _, enc = cv2.imencode(".jpg", img)
    return enc.tobytes()


def create_close_up_scratch_image(w=300, h=300) -> bytes:
    """Generates synthetic close-up paint scratch on a uniform panel."""
    img = np.full((h, w, 3), 195, dtype=np.uint8)
    # Draw narrow scratch line
    cv2.line(img, (40, 80), (260, 220), (40, 40, 40), 3)
    cv2.line(img, (60, 100), (240, 240), (240, 240, 240), 1)
    _, enc = cv2.imencode(".jpg", img)
    return enc.tobytes()


def run_all_tests():
    with TestClient(app) as client:
        print("\n--- Test 1: POST /api/vehicle/identify ---")
        img_bytes = create_synthetic_car_image()
        response = client.post(
            "/api/vehicle/identify",
            files={"file": ("test_car.jpg", img_bytes, "image/jpeg")},
        )
        assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
        data = response.json()
        assert "topPrediction" in data
        assert "candidateModels" in data
        assert "isConfident" in data
        assert "identificationStatus" in data
        top = data["topPrediction"]
        print(f"Top prediction: {top['displayName']} (Score: {top['score']})")
        print(f"Category: {top['category']} | Gen: {top['generation']} | Years: {top['approximateYearRange']}")
        print(f"Status: {data['identificationStatus']} | IsConfident: {data['isConfident']}")
        print(f"Candidates count: {len(data['candidateModels'])}")
        print("✓ Test 1 Passed")

        print("\n--- Test 2: Close-up Panel Shot Uncertainty Handling ---")
        macro_bytes = create_close_up_scratch_image()
        response = client.post(
            "/api/vehicle/identify",
            files={"file": ("scratch_macro.jpg", macro_bytes, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        print(f"Identification Status: {data['identificationStatus']}")
        print(f"Is confident: {data['isConfident']}")
        print(f"Top score: {data['topPrediction']['score']}")
        print(f"Explanation: {data['explanation']}")
        assert data["identificationStatus"] in ["not_recognized_close_up_panel", "detected_uncertain"]
        assert data["isConfident"] is False, "Close-up macro should not be marked authoritative high confidence"
        print("✓ Test 2 Passed")

        print("\n--- Test 3: POST /api/predict (Initial Upload / Unconfirmed) ---")
        img_bytes = create_synthetic_car_image()
        response = client.post(
            "/api/predict",
            files={"file": ("vehicle.jpg", img_bytes, "image/jpeg")},
            data={"vehicle_confirmed": "false"},
        )
        assert response.status_code == 200, f"Predict failed: {response.text}"
        data = response.json()
        assert "vehicleRecognition" in data
        assert "vehicle" in data
        veh = data["vehicle"]
        print(f"Suggested Vehicle: {veh['displayName']}")
        print(f"Is Confirmed: {veh['isConfirmed']}")
        print(f"Pricing Disclaimer: {veh['pricingDisclaimer']}")
        assert veh["isConfirmed"] is False, "Initial upload must not be treated as confirmed"
        assert veh["pricingDisclaimer"] is not None, "Unconfirmed vehicle must include pricing disclosure"
        print("✓ Test 3 Passed")

        print("\n--- Test 4: POST /api/predict (User Confirmed Vehicle) ---")
        img_bytes = create_synthetic_car_image()
        response = client.post(
            "/api/predict",
            files={"file": ("vehicle.jpg", img_bytes, "image/jpeg")},
            data={
                "vehicle_model": "tata_nexon",
                "vehicle_year": "2024",
                "vehicle_variant": "Creative Plus",
                "vehicle_confirmed": "true",
            },
        )
        assert response.status_code == 200
        data = response.json()
        veh = data["vehicle"]
        print(f"Confirmed Vehicle: {veh['displayName']}")
        print(f"Is Confirmed: {veh['isConfirmed']}")
        print(f"Prediction Method: {data['overallRepairCost']['predictionMethod']}")
        assert veh["isConfirmed"] is True, "Vehicle must be recorded as confirmed"
        assert veh["pricingDisclaimer"] is None, "Confirmed vehicle should not have disclaimer warning"
        assert "Confirmed OEM Rate Card" in data["overallRepairCost"]["predictionMethod"]
        print("✓ Test 4 Passed")

        print("\n--- Test 5: POST /api/predict (User Corrected Vehicle) ---")
        img_bytes = create_synthetic_car_image()
        response = client.post(
            "/api/predict",
            files={"file": ("vehicle.jpg", img_bytes, "image/jpeg")},
            data={
                "vehicle_model": "mahindra_thar",
                "vehicle_year": "2023",
                "vehicle_confirmed": "true",
            },
        )
        assert response.status_code == 200
        data = response.json()
        veh = data["vehicle"]
        print(f"Corrected Vehicle: {veh['displayName']}")
        assert veh["modelKey"] == "mahindra_thar"
        assert veh["isConfirmed"] is True
        print("✓ Test 5 Passed")

        print("\n--- Test 6: POST /api/predict (User Selects 'I don't know my vehicle') ---")
        img_bytes = create_synthetic_car_image()
        response = client.post(
            "/api/predict",
            files={"file": ("vehicle.jpg", img_bytes, "image/jpeg")},
            data={
                "vehicle_model": "unknown",
                "vehicle_confirmed": "false",
            },
        )
        assert response.status_code == 200
        data = response.json()
        veh = data["vehicle"]
        print(f"Fallback Vehicle: {veh['displayName']}")
        print(f"Is Unidentified: {veh['isUnidentified']}")
        print(f"Cost Range: {data['overallRepairCost']['range']}")
        assert veh["isUnidentified"] is True
        assert veh["isConfirmed"] is False
        assert "General Segment Baseline" in data["overallRepairCost"]["predictionMethod"]
        assert "unavailable" in veh["pricingDisclaimer"].lower()
        print("✓ Test 6 Passed")


if __name__ == "__main__":
    run_all_tests()
    print("\n==========================================")
    print("ALL VEHICLE RECOGNITION TESTS PASSED (6/6)")
    print("==========================================")
