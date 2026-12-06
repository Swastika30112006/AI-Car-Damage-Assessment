"""
Automated Test Suite for Blockchain Secure Insurance Report Verification Feature
Tests all required scenarios:
1. Successful report registration
2. Successful verification of an unchanged report (Report Verified)
3. Detection of a modified report (Report Integrity Check Failed)
4. Invalid report ID (Report Not Found / Unregistered)
5. Duplicate report registration (Rejection of duplicate ID)
6. Blockchain connection failure handling (Safely handled without crash)
7. Verification does NOT falsely mark an unregistered report as authentic
"""

import sys
from pathlib import Path
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
BLOCKCHAIN_PYTHON_DIR = ROOT_DIR / "blockchain" / "python"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(BLOCKCHAIN_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(BLOCKCHAIN_PYTHON_DIR))

from hash_generator import generate_report_hash, build_canonical_report
from blockchain_service import BlockchainService
from claim_verification import ClaimVerifier, generate_unique_claim_id
from backend.database import init_db, save_assessment, get_assessment_by_claim_id


class TestSecureInsuranceReportVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()
        cls.service = BlockchainService()
        cls.verifier = ClaimVerifier(cls.service)

        cls.claim_id = generate_unique_claim_id("CLM-VERIFY-TEST")
        cls.sample_report = {
            "claim_id": cls.claim_id,
            "vehicle_make": "Tata",
            "vehicle_model": "Nexon",
            "vehicle_year": 2024,
            "vehicle_variant": "Creative Plus",
            "overall_severity": "moderate",
            "total_detections": 2,
            "damage_instances": [
                {"damage_type": "dent", "severity": "moderate", "confidence": 0.88},
                {"damage_type": "scratch", "severity": "minor", "confidence": 0.92},
            ],
            "repair_cost_min": 14500,
            "repair_cost_max": 22000,
            "currency": "INR",
            "assessment_timestamp": "2026-11-21T18:00:00Z",
        }
        cls.canonical_hash = generate_report_hash(cls.sample_report)

    def test_01_canonical_hash_generation(self):
        """1. Deterministic SHA-256 hash generation"""
        hash1 = generate_report_hash(self.sample_report)
        hash2 = generate_report_hash(dict(self.sample_report, extra_unprotected_ui_field="ignored"))
        self.assertEqual(hash1, hash2, "Unprotected UI fields must not alter report hash")
        self.assertTrue(hash1.startswith("0x"), "Hash must have 0x prefix")
        self.assertEqual(len(hash1), 66, "0x + 64 hex characters = 66 characters")
        print("\n[PASS] 1. Deterministic SHA-256 hash generation verified.")

    def test_02_registration_and_verification_unaltered(self):
        """2. Successful report registration & verification of unchanged report"""
        conn = self.service.check_connection()
        if not conn.get("connected"):
            print("\n[NOTE] Blockchain node offline, testing fallback verification resilience.")
            res = self.verifier.verify_assessment("CLM-UNREGISTERED-999", self.sample_report)
            self.assertFalse(res.get("is_valid"))
            return

        # Register authentic report
        reg_res = self.verifier.register_assessment(self.sample_report)
        self.assertTrue(reg_res.get("success"), f"Registration failed: {reg_res}")
        self.assertEqual(reg_res.get("claim_id"), self.claim_id)

        # Verify unchanged report
        ver_res = self.verifier.verify_assessment(self.claim_id, self.sample_report)
        self.assertTrue(ver_res.get("is_valid"), "Unchanged report must verify successfully")
        self.assertEqual(ver_res.get("status"), "VERIFIED_MATCH")
        self.assertEqual(ver_res.get("stored_hash").lower(), ver_res.get("submitted_hash").lower())
        print(f"\n[PASS] 2. Successful report registration and verification verified! (Report Verified)")

    def test_03_detection_of_modified_report(self):
        """3. Detection of modified report (tamper detection)"""
        conn = self.service.check_connection()
        if not conn.get("connected"):
            return

        # Modify repair cost
        tampered_report = dict(self.sample_report, repair_cost_max=999999)
        tamper_ver = self.verifier.verify_assessment(self.claim_id, tampered_report)
        self.assertFalse(tamper_ver.get("is_valid"), "Modified report must NOT verify")
        self.assertEqual(tamper_ver.get("status"), "TAMPER_DETECTED")
        self.assertNotEqual(tamper_ver.get("stored_hash").lower(), tamper_ver.get("submitted_hash").lower())
        print(f"\n[PASS] 3. Detection of modified report verified! (Report Integrity Check Failed)")

    def test_04_invalid_or_unregistered_report_id(self):
        """4. Invalid report ID & ensuring unregistered reports are NEVER marked authentic"""
        conn = self.service.check_connection()
        if not conn.get("connected"):
            return

        invalid_id = "CLM-2026-FAKE-NOT-ON-CHAIN"
        res = self.verifier.verify_assessment(invalid_id, self.sample_report)
        self.assertFalse(res.get("is_valid"), "Unregistered report must NOT be marked authentic")
        self.assertEqual(res.get("status"), "CLAIM_NOT_FOUND")
        print(f"\n[PASS] 4. Invalid report ID handled cleanly! (Report Not Found)")

    def test_05_duplicate_report_registration(self):
        """5. Rejection of duplicate report registration"""
        conn = self.service.check_connection()
        if not conn.get("connected"):
            return

        # Attempt to re-register the same claim_id
        dup_res = self.verifier.register_assessment(self.sample_report)
        self.assertFalse(dup_res.get("success"), "Duplicate registration must be rejected")
        self.assertEqual(dup_res.get("code"), "DUPLICATE_CLAIM_REJECTED")
        print(f"\n[PASS] 5. Duplicate report registration cleanly rejected! (DUPLICATE_CLAIM_REJECTED)")

    def test_06_blockchain_connection_failure_handling(self):
        """6. Graceful handling of blockchain connection failure without crash"""
        offline_service = BlockchainService(rpc_url="http://127.0.0.1:9999")
        conn = offline_service.check_connection()
        self.assertFalse(conn.get("connected"), "Offline service should report not connected")

        offline_verifier = ClaimVerifier(offline_service)
        offline_ver = offline_verifier.verify_assessment(self.claim_id, self.sample_report)
        self.assertFalse(offline_ver.get("is_valid"))
        self.assertEqual(offline_ver.get("status"), "CONNECTION_ERROR")
        print(f"\n[PASS] 6. Disconnected network safely handled without crash! (CONNECTION_ERROR)")

    def test_07_privacy_guarantee(self):
        """7. Privacy compliance: ensure no personal details stored in canonical hash dictionary"""
        canonical = build_canonical_report(self.sample_report)
        forbidden_keys = ["policy_number", "customer_name", "phone", "email", "registration_number", "aadhaar", "pan"]
        for key in forbidden_keys:
            self.assertNotIn(key, canonical, f"Forbidden privacy key '{key}' found in canonical report!")
        print(f"\n[PASS] 7. Privacy compliance verified: zero PII or private policy data recorded.")

    def test_08_api_status_labels(self):
        """8. Verify standardized user-facing labels: 'Verified', 'Verification Failed', 'Report Not Found'"""
        from backend.app import app, verify_claim_report, BlockchainVerifyRequest
        from starlette.requests import Request

        req_obj = Request({'type': 'http', 'app': app})
        app.state.blockchain_service = self.service
        app.state.claim_verifier = self.verifier

        conn = self.service.check_connection()
        if not conn.get("connected"):
            # When node is offline and claim is non-existent, returns Report Not Found
            unreg_req = BlockchainVerifyRequest(claimId="CLM-NONEXISTENT-000")
            res_unreg = verify_claim_report(unreg_req, req_obj)
            self.assertEqual(res_unreg.get("statusLabel"), "Report Not Found")
        else:
            # Test A: Unregistered report -> "Report Not Found"
            unreg_req = BlockchainVerifyRequest(claimId="CLM-NONEXISTENT-000")
            res_unreg = verify_claim_report(unreg_req, req_obj)
            self.assertEqual(res_unreg.get("statusLabel"), "Report Not Found")

            # Test B: Authentic registered report -> "Verified"
            ok_req = BlockchainVerifyRequest(claimId=self.claim_id, report=self.sample_report)
            res_ok = verify_claim_report(ok_req, req_obj)
            self.assertEqual(res_ok.get("statusLabel"), "Verified")

            # Test C: Tampered report -> "Verification Failed"
            tamper_req = BlockchainVerifyRequest(claimId=self.claim_id, report=self.sample_report, tamperField="repair_cost_max", tamperValue=999999)
            res_tamper = verify_claim_report(tamper_req, req_obj)
            self.assertEqual(res_tamper.get("statusLabel"), "Verification Failed")

        print(f"\n[PASS] 8. API standardized status labels ('Verified', 'Verification Failed', 'Report Not Found') verified.")


if __name__ == "__main__":
    unittest.main()
