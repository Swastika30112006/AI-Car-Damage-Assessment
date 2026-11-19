"""
SQLite Database Persistence Layer for Assessment History and Claim Anomaly Screening.
Stores assessment sessions, vehicle specifications, perceptual hashes, and inspection logs.
"""

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent / "assessments.db"


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS assessments (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                vehicle_make TEXT,
                vehicle_model TEXT,
                vehicle_year INTEGER,
                vehicle_variant TEXT,
                image_filename TEXT,
                image_dhash TEXT,
                quality_score REAL,
                quality_warnings TEXT,
                total_detections INTEGER,
                detections_json TEXT,
                repair_cost_min INTEGER,
                repair_cost_max INTEGER,
                claim_amount_min INTEGER,
                claim_amount_max INTEGER,
                anomaly_flags TEXT
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_created_at ON assessments(created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_dhash ON assessments(image_dhash)")
    conn.close()


def save_assessment(
    vehicle_make: Optional[str],
    vehicle_model: Optional[str],
    vehicle_year: Optional[int],
    vehicle_variant: Optional[str],
    image_filename: str,
    image_dhash: str,
    quality_score: float,
    quality_warnings: List[str],
    detections: List[Dict[str, Any]],
    repair_cost_range: Optional[List[int]],
    claim_amount_range: Optional[List[int]],
    anomaly_flags: List[str],
) -> str:
    init_db()
    conn = get_db_connection()
    assessment_id = str(uuid.uuid4())
    now_iso = datetime.utcnow().isoformat() + "Z"

    cost_min = repair_cost_range[0] if repair_cost_range and len(repair_cost_range) == 2 else 0
    cost_max = repair_cost_range[1] if repair_cost_range and len(repair_cost_range) == 2 else 0
    claim_min = claim_amount_range[0] if claim_amount_range and len(claim_amount_range) == 2 else 0
    claim_max = claim_amount_range[1] if claim_amount_range and len(claim_amount_range) == 2 else 0

    with conn:
        conn.execute(
            """
            INSERT INTO assessments (
                id, created_at, vehicle_make, vehicle_model, vehicle_year, vehicle_variant,
                image_filename, image_dhash, quality_score, quality_warnings,
                total_detections, detections_json, repair_cost_min, repair_cost_max,
                claim_amount_min, claim_amount_max, anomaly_flags
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                assessment_id,
                now_iso,
                vehicle_make,
                vehicle_model,
                vehicle_year,
                vehicle_variant,
                image_filename,
                image_dhash,
                quality_score,
                json.dumps(quality_warnings),
                len(detections),
                json.dumps(detections),
                cost_min,
                cost_max,
                claim_min,
                claim_max,
                json.dumps(anomaly_flags),
            ),
        )
    conn.close()
    return assessment_id


def list_recent_assessments(limit: int = 15) -> List[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT id, created_at, vehicle_make, vehicle_model, vehicle_year, vehicle_variant,
               image_filename, quality_score, total_detections, repair_cost_min, repair_cost_max,
               claim_amount_min, claim_amount_max, anomaly_flags
        FROM assessments
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()

    results = []
    for r in rows:
        results.append({
            "id": r["id"],
            "createdAt": r["created_at"],
            "vehicle": f"{r['vehicle_make'] or ''} {r['vehicle_model'] or ''}".strip() or "General Vehicle",
            "year": r["vehicle_year"],
            "variant": r["vehicle_variant"],
            "fileName": r["image_filename"],
            "qualityScore": r["quality_score"],
            "totalDetections": r["total_detections"],
            "repairCostRange": [r["repair_cost_min"], r["repair_cost_max"]],
            "claimAmountRange": [r["claim_amount_min"], r["claim_amount_max"]],
            "anomalyFlags": json.loads(r["anomaly_flags"] or "[]"),
        })
    return results


def check_duplicate_image(new_dhash: str, max_hamming: int = 4) -> Optional[Dict[str, Any]]:
    """Checks whether the newly uploaded image is a perceptual duplicate of any past claim image."""
    init_db()
    conn = get_db_connection()
    rows = conn.execute("SELECT id, created_at, image_filename, image_dhash FROM assessments WHERE image_dhash IS NOT NULL").fetchall()
    conn.close()

    for r in rows:
        existing_hash = r["image_dhash"]
        if existing_hash and len(existing_hash) == len(new_dhash):
            dist = sum(c1 != c2 for c1, c2 in zip(existing_hash, new_dhash))
            if dist <= max_hamming:
                return {
                    "matchedAssessmentId": r["id"],
                    "matchedDate": r["created_at"],
                    "matchedFilename": r["image_filename"],
                    "hammingDistance": dist,
                }
    return None
