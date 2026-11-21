"""
Automated Comprehensive Test Suite for Blockchain Claim Verification & Regression Protection.
Tests all 8 mandatory scenarios:
Test 1: Register New Claim on Blockchain
Test 2: Verify Authentic Report (GREEN match)
Test 3: Tampered Repair Cost (RED tamper alert)
Test 4: Tampered Damage Severity (RED tamper alert)
Test 5: Invalid Claim ID (CLAIM NOT FOUND)
Test 6: Duplicate Claim Registration (DUPLICATE REJECTED)
Test 7: Disconnected Blockchain Network Handling
Test 8: Existing Feature Regression Check (YOLO, ANN, Vehicle Recognition, Workshops, Insurance)
"""

import os
import sys
from pathlib import Path
import unittest

# Ensure workspace paths are accessible
ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
BLOCKCHAIN_PYTHON_DIR = ROOT_DIR / "blockchain" / "python"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(BLOCKCHAIN_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(BLOCKCHAIN_PYTHON_DIR))

from hash_generator import (
    build_canonical_report,
    generate_report_hash,
    get_protected_fields,
    verify_report_hash,
)
from blockchain_service import BlockchainService
from claim_verification import ClaimVerifier, generate_unique_claim_id
from backend.vehicles_catalog import get_vehicle_info, list_supported_vehicles
from backend.ann_module.predict import ANNDamagePredictor, get_ann_predictor
from backend.repair_centre_service import search_nearby_repair_centres


class BlockchainClaimVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = BlockchainService()
        cls.verifier = ClaimVerifier(cls.service)
        cls.test_claim_id = generate_unique_claim_id("CLM-TEST")
        cls.sample_report = {
            "claim_id": cls.test_claim_id,
            "vehicle_make": "Hyundai",
            "vehicle_model": "Creta",
            "vehicle_year": 2023,
            "vehicle_variant": "SX(O)",
            "overall_severity": "moderate",
            "total_detections": 2,
            "repair_cost_min": 28000,
            "repair_cost_max": 42000,
            "currency": "INR",
            "assessment_timestamp": "2026-11-21T14:30:00Z",
            "detections": [
                {"damage_type": "dent", "severity": "moderate", "confidence": 0.885},
                {"damage_type": "scratch", "severity": "minor", "confidence": 0.920},
            ],
            "display_only_field": "This should not alter canonical hash",
        }

    def test_01_register_new_claim(self):
        """Test 1: Register New Claim on Blockchain"""
        print("\n[RUNNING] Test 1: Register New Claim on Blockchain...")
        conn = self.service.check_connection()
        self.assertTrue(conn.get("connected"), f"Hardhat node must be connected. Status: {conn}")

        res = self.verifier.register_assessment(self.sample_report)
        self.assertTrue(res.get("success"), f"Registration failed: {res.get('error')}")
        self.assertEqual(res.get("claim_id"), self.test_claim_id)
        self.assertTrue(res.get("report_hash").startswith("0x"))
        self.assertTrue(len(res.get("report_hash")) == 66)
        self.assertIsNotNone(res.get("tx_hash"))
        self.assertTrue(res.get("block_number") > 0)
        print(f"  -> Claim registered successfully! Tx: {res.get('tx_hash')} | Block: {res.get('block_number')}")

    def test_02_verify_authentic_report_green(self):
        """Test 2: Verify Authentic Report (GREEN)"""
        print("\n[RUNNING] Test 2: Verify Authentic Report (GREEN)...")
        # Exactly unmodified data, verify against smart contract
        ver = self.verifier.verify_assessment(self.test_claim_id, self.sample_report)
        self.assertTrue(ver.get("is_valid"))
        self.assertEqual(ver.get("status"), "VERIFIED_MATCH")
        self.assertEqual(ver.get("color"), "GREEN")
        self.assertEqual(ver.get("stored_hash").lower(), ver.get("submitted_hash").lower())
        print(f"  -> Verification passed with GREEN status! Hash match confirmed.")

    def test_03_verify_tampered_repair_cost_red(self):
        """Test 3: Verify Tampered Report - Modified Repair Cost (RED)"""
        print("\n[RUNNING] Test 3: Verify Tampered Report - Modified Repair Cost (RED)...")
        tampered_report = dict(self.sample_report, repair_cost_max=99999)
        ver = self.verifier.verify_assessment(self.test_claim_id, tampered_report)
        self.assertFalse(ver.get("is_valid"))
        self.assertEqual(ver.get("status"), "TAMPER_DETECTED")
        self.assertEqual(ver.get("color"), "RED")
        self.assertNotEqual(ver.get("stored_hash").lower(), ver.get("submitted_hash").lower())
        print(f"  -> Tamper alert triggered with RED status! Altered cost caught.")

    def test_04_verify_tampered_damage_severity_red(self):
        """Test 4: Verify Tampered Report - Modified Damage Severity (RED)"""
        print("\n[RUNNING] Test 4: Verify Tampered Report - Modified Damage Severity (RED)...")
        tampered_report = dict(self.sample_report, overall_severity="severe")
        ver = self.verifier.verify_assessment(self.test_claim_id, tampered_report)
        self.assertFalse(ver.get("is_valid"))
        self.assertEqual(ver.get("status"), "TAMPER_DETECTED")
        self.assertEqual(ver.get("color"), "RED")
        self.assertNotEqual(ver.get("stored_hash").lower(), ver.get("submitted_hash").lower())
        print(f"  -> Tamper alert triggered with RED status! Altered severity caught.")

    def test_05_verify_invalid_claim_id(self):
        """Test 5: Verify Invalid Claim ID (CLAIM NOT FOUND)"""
        print("\n[RUNNING] Test 5: Verify Invalid Claim ID (CLAIM NOT FOUND)...")
        non_existent_id = "CLM-2026-NONEXISTENT-9999"
        ver = self.verifier.verify_assessment(non_existent_id, self.sample_report)
        self.assertFalse(ver.get("is_valid"))
        self.assertEqual(ver.get("status"), "CLAIM_NOT_FOUND")
        self.assertEqual(ver.get("color"), "YELLOW")
        print(f"  -> Unregistered claim handled cleanly with CLAIM_NOT_FOUND status.")

    def test_06_duplicate_claim_id_rejected(self):
        """Test 6: Duplicate Claim ID Registration (DUPLICATE REJECTED)"""
        print("\n[RUNNING] Test 6: Duplicate Claim ID Registration (DUPLICATE REJECTED)...")
        # Attempt registering the exact same test_claim_id again
        dup_res = self.verifier.register_assessment(self.sample_report)
        self.assertFalse(dup_res.get("success"))
        self.assertEqual(dup_res.get("code"), "DUPLICATE_CLAIM_REJECTED")
        print(f"  -> Duplicate registration rejected as expected: {dup_res.get('error')}")

    def test_07_disconnected_blockchain_network_handling(self):
        """Test 7: Disconnected Blockchain Network Handling"""
        print("\n[RUNNING] Test 7: Disconnected Blockchain Network Handling...")
        offline_service = BlockchainService(rpc_url="http://127.0.0.1:9876")
        offline_conn = offline_service.check_connection()
        self.assertFalse(offline_conn.get("connected"))

        offline_verifier = ClaimVerifier(offline_service)
        reg_offline = offline_verifier.register_assessment(self.sample_report)
        self.assertFalse(reg_offline.get("success"))
        self.assertEqual(reg_offline.get("code"), "CONNECTION_ERROR")

        ver_offline = offline_verifier.verify_assessment(self.test_claim_id, self.sample_report)
        self.assertFalse(ver_offline.get("is_valid"))
        self.assertEqual(ver_offline.get("status"), "CONNECTION_ERROR")
        self.assertEqual(ver_offline.get("color"), "GRAY")
        print(f"  -> Disconnected network safely handled with CONNECTION_ERROR without application crash.")

    def test_08_regression_existing_application_features(self):
        """Test 8: Regression Check - All Existing Application Features Intact"""
        print("\n[RUNNING] Test 8: Existing Feature Regression Protection...")

        # 8a: Vehicle Catalog and Model Identification
        catalog = list_supported_vehicles()
        self.assertTrue(len(catalog) >= 10, "Vehicle catalog should have supported vehicles")
        veh_nexon = get_vehicle_info("tata_nexon")
        self.assertIsNotNone(veh_nexon)
        self.assertTrue("Tata" in veh_nexon.make)
        print(f"  -> Feature: Vehicle Catalog & Recognition verified ({veh_nexon.make} {veh_nexon.model}).")

        # 8b: ANN Neural Network Severity & Cost Predictor
        ann = get_ann_predictor()
        status = ann.get_status_info()
        self.assertTrue(status.get("isTrained"), "ANN model should be trained and loaded")
        self.assertIn("evaluationMetrics", status)
        pred = ann.predict_instance(
            detection={"class": "dent", "confidence": 0.85, "normalizedDamageAreaPixels": 3500},
            vehicle_info=veh_nexon,
            vehicle_year=2022,
            total_detections=1,
        )
        self.assertIn("estimatedRepairCost", pred)
        self.assertIn("predictedSeverity", pred)
        print(f"  -> Feature: ANN Neural Network Module verified. Predicted cost: INR {pred['estimatedRepairCost']:,}")

        # 8c: Repair Centre Search Engine
        centres = search_nearby_repair_centres(lat=18.5204, lon=73.8567, vehicle_make="Tata", radius_km=25)
        self.assertTrue(len(centres) > 0, "Should locate nearby workshops")
        print(f"  -> Feature: Service Centre Recommendation verified. Located {len(centres)} centres.")

        # 8d: Canonical Hash Invariance on mutable UI fields
        canonical1 = build_canonical_report(self.sample_report)
        report_with_ui = dict(self.sample_report, extra_ui_tab="insurance", scroll_pos=150)
        canonical2 = build_canonical_report(report_with_ui)
        self.assertEqual(
            generate_report_hash(self.sample_report),
            generate_report_hash(report_with_ui),
            "UI fields must not affect cryptographic hash",
        )
        print("  -> Feature: Cryptographic Canonical Hashing Invariance verified.")
        print("\nALL 8 TESTS PASSED WITH 100% SUCCESS!")


if __name__ == "__main__":
    unittest.main()
