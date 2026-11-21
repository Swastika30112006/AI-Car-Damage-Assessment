"""
Claim Verification Orchestration Module.
Combines deterministic canonical hashing and smart contract queries to verify damage assessment reports.
Provides human-readable verdicts:
- VERIFIED_MATCH (GREEN): 100% cryptographic integrity verified on Ethereum blockchain.
- TAMPER_DETECTED (RED): One or more protected assessment fields have been modified after registration.
- CLAIM_NOT_FOUND (YELLOW): Claim ID has never been registered on-chain.
- CONNECTION_ERROR (GRAY): Blockchain node is disconnected.
"""

import time
import uuid
from typing import Any, Dict, Optional

from hash_generator import (
    build_canonical_report,
    generate_report_hash,
    get_protected_fields,
    to_canonical_json,
)
from blockchain_service import BlockchainService


def generate_unique_claim_id(prefix: str = "CLM-2026") -> str:
    """Generates unique, collision-resistant Claim ID in standard format (e.g., CLM-2026-A83B4C91)."""
    short_uuid = uuid.uuid4().hex[:8].upper()
    return f"{prefix}-{short_uuid}"


class ClaimVerifier:
    def __init__(self, service: Optional[BlockchainService] = None):
        self.service = service or BlockchainService()

    def register_assessment(self, assessment_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Orchestrates full registration of an assessment onto the blockchain:
        1. Ensures or generates Claim ID
        2. Creates canonical deterministic report representation
        3. Computes SHA-256 hash
        4. Broadcasts registration transaction to smart contract
        5. Returns registration receipt
        """
        claim_id = assessment_data.get("claim_id") or assessment_data.get("claimId")
        if not claim_id:
            claim_id = generate_unique_claim_id()
            assessment_data["claim_id"] = claim_id

        # Generate canonical hash
        report_hash = generate_report_hash(assessment_data)
        canonical_dict = build_canonical_report(assessment_data)

        # Send to blockchain
        reg_result = self.service.register_claim(claim_id, report_hash)

        if not reg_result.get("success"):
            return {
                "success": False,
                "claim_id": claim_id,
                "report_hash": report_hash,
                "error": reg_result.get("error"),
                "code": reg_result.get("code", "REGISTRATION_FAILED"),
            }

        return {
            "success": True,
            "claim_id": claim_id,
            "report_hash": report_hash,
            "tx_hash": reg_result.get("tx_hash"),
            "block_number": reg_result.get("block_number"),
            "registered_by": reg_result.get("registered_by"),
            "timestamp": reg_result.get("timestamp"),
            "protected_fields": get_protected_fields(),
            "canonical_json": to_canonical_json(canonical_dict),
            "status": "REGISTERED_ON_CHAIN",
        }

    def verify_assessment(self, claim_id: str, current_report_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Orchestrates verification of an assessment report against the blockchain:
        1. Recalculates current canonical SHA-256 hash
        2. Queries on-chain contract for stored hash
        3. Compares hashes and returns detailed audit status
        """
        if not claim_id:
            return {
                "is_valid": False,
                "status": "INVALID_INPUT",
                "color": "RED",
                "message": "Claim ID must be provided for verification.",
            }

        # Calculate current report's hash
        current_report_data = dict(current_report_data, claim_id=claim_id)
        current_hash = generate_report_hash(current_report_data)
        canonical_dict = build_canonical_report(current_report_data)

        # Query blockchain contract
        verification = self.service.verify_claim(claim_id, current_hash)
        verification["canonical_json"] = to_canonical_json(canonical_dict)
        verification["protected_fields"] = get_protected_fields()

        return verification
