"""
Automated Integration and Validation Tests for the Upgraded Backend API.
Tests health, vehicle catalog, damage prediction, component mapping,
cost regression, insurance claims, and repair centre discovery.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend.app import app


def run_tests():
    print("==================================================")
    print("RUNNING AUTOMATED SYSTEM INTEGRATION TESTS")
    print("==================================================")

    with TestClient(app) as client:
        # 1. Health check
        res = client.get("/api/health")
        assert res.status_code == 200, f"Health check failed: {res.text}"
        health_data = res.json()
        print("✓ Health Check Passed:", health_data)

        # 2. Vehicle Catalog
        res = client.get("/api/vehicles")
        assert res.status_code == 200, f"Vehicles list failed: {res.text}"
        vehicles = res.json()
        assert len(vehicles) >= 10, "Expected at least 10 vehicles in catalog"
        print(f"✓ Vehicle Catalog Passed: {len(vehicles)} vehicles verified.")

        # Test specific vehicle info
        res = client.get("/api/vehicles/tata_nexon")
        assert res.status_code == 200
        nexon = res.json()
        assert nexon["make"] == "Tata Motors"
        assert "front_bumper" in nexon["partPrices"]
        print("✓ Vehicle Specification Query Passed (Tata Nexon).")

        # 3. Predict Endpoint Integration
        test_img_path = Path(__file__).resolve().parent / "dataset" / "test" / "images" / "0481_JPEG.rf.11340fc92b46f3f58ef06eb4421aa185.jpg"
        assert test_img_path.is_file(), f"Test image missing at {test_img_path}"

        with open(test_img_path, "rb") as f:
            pres = client.post(
                "/api/predict",
                files={"file": ("0481_test.jpg", f, "image/jpeg")},
                data={
                    "vehicle_model": "tata_nexon",
                    "vehicle_year": "2024",
                    "vehicle_variant": "Creative Plus",
                    "is_zero_dep": "true",
                    "deductible": "1000",
                },
            )

        assert pres.status_code == 200, f"Predict failed with {pres.status_code}: {pres.text}"
        pdata = pres.json()
        assert "detections" in pdata
        assert "overallRepairCost" in pdata
        assert "insuranceClaim" in pdata
        assert "annotatedImage" in pdata
        assert pdata["annotatedImage"].startswith("data:image/jpeg;base64,")

        print("✓ Prediction & Segmentation Passed:")
        print(f"  - Detections count: {len(pdata['detections'])}")
        print(f"  - Overall Repair Cost: {pdata['overallRepairCost']['range']}")
        print(f"  - Insurance Claim Range: {pdata['insuranceClaim']['estimatedClaimRange']}")
        if pdata["detections"]:
            first_det = pdata["detections"][0]
            print(f"  - Sample Damage: {first_det['class']} on {first_det['component']} (Severity: {first_det['severity']})")

        # 4. Standalone Cost Estimate
        c_res = client.post(
            "/api/estimate-cost",
            json={
                "vehicle_key": "toyota_fortuner",
                "component_id": "front_bumper",
                "damage_type": "dent",
                "severity": "Severe",
                "normalized_area_pixels": 25000.0,
            },
        )
        assert c_res.status_code == 200
        cost_info = c_res.json()
        assert cost_info["estimatedCostRange"][0] > 0
        print("✓ ML Cost Estimation Passed (Toyota Fortuner Severe Bumper):", cost_info["estimatedCostRange"])

        # 5. Claim Anomaly Analyzer
        a_res = client.post(
            "/api/claims/analyze",
            json={
                "claimed_amount": 85000.0,
                "estimated_cost_max": 18000.0,
                "vehicle_key": "tata_nexon",
            },
        )
        assert a_res.status_code == 200
        anomaly_info = a_res.json()
        assert anomaly_info["hasAnomalies"] is True
        print("✓ Claim Anomaly Detection Passed:", anomaly_info["anomalyFlags"])

        # 6. Repair Centres Live Discovery
        r_res = client.get("/api/repair-centres?city=Pune&vehicle_make=Tata Motors&radius_km=30")
        assert r_res.status_code == 200
        r_data = r_res.json()
        assert r_data["totalFound"] > 0
        print(f"✓ Repair Centres Discovery Passed: Found {r_data['totalFound']} workshops near {r_data['searchedLocation']['name']}")
        top_rc = r_data["repairCentres"][0]
        print(f"  - Top Recommendation: {top_rc['name']} (Brand Match: {top_rc['isBrandMatch']}, Dist: {top_rc['distanceKm']} km)")

        # 7. Assessment History
        h_res = client.get("/api/assessments")
        assert h_res.status_code == 200
        history = h_res.json()
        assert len(history) > 0
        print(f"✓ SQLite Persistent History Passed: {len(history)} stored assessment(s).")

    print("\n==================================================")
    print("ALL BACKEND INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    run_tests()
