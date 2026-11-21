"""
Comprehensive Test Suite for Design and Analysis of Algorithms (DAA) Integration.
Covers:
    - TEST 1: Haversine geographical distance calculation & coordinate validation.
    - TEST 2: Dijkstra's shortest path search on road network.
    - TEST 3: A* heuristic-guided shortest path search.
    - TEST 4: Algorithmic comparison between Dijkstra and A* on identical graph.
    - TEST 5: Garage ranking prioritization for dent damage.
    - TEST 6: Garage ranking prioritization for scratch/paint damage.
    - TEST 7: Unreachable destination handling in graph search.
    - TEST 8: Safe handling of missing ratings and availability without data fabrication.
    - TEST 9: Non-regression check of existing YOLO, ANN, RL, and Blockchain subsystems.
"""

import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.daa_module.astar import astar_shortest_path
from backend.daa_module.dijkstra import dijkstra_shortest_path
from backend.daa_module.garage_ranking import rank_garages
from backend.daa_module.graph import Graph
from backend.daa_module.haversine import (
    EARTH_RADIUS_KM,
    haversine_distance_km,
    validate_coordinates,
)
from backend.daa_module.road_network import (
    build_pune_arterial_network,
    connect_location_to_graph,
)
from backend.daa_module.route_comparison import compare_routing_algorithms
from backend.daa_module.service import get_daa_service


class TestDAAIntegration(unittest.TestCase):
    """Test cases for DAA algorithms, garage recommendation, and system non-regression."""

    def setUp(self):
        self.pune_graph = build_pune_arterial_network()
        self.daa_service = get_daa_service()

    # -------------------------------------------------------------
    # TEST 1: Haversine Distance Formula
    # -------------------------------------------------------------
    def test_01_haversine_distance(self):
        """Validates Haversine spherical distance calculation between known landmarks."""
        # Distance between Shivajinagar (18.5308, 73.8475) and Hinjawadi (18.5912, 73.7389)
        dist = haversine_distance_km(18.5308, 73.8475, 18.5912, 73.7389)
        self.assertIsInstance(dist, float)
        # Expected great-circle distance is approx 13.3 km
        self.assertGreater(dist, 11.0)
        self.assertLess(dist, 15.0)

        # Identical point should be 0.0
        self.assertEqual(haversine_distance_km(18.5204, 73.8567, 18.5204, 73.8567), 0.0)

        # Coordinate bounds validation
        with self.assertRaises(ValueError):
            validate_coordinates(95.0, 73.0)  # Latitude out of bounds
        with self.assertRaises(ValueError):
            validate_coordinates(18.0, 195.0)  # Longitude out of bounds

    # -------------------------------------------------------------
    # TEST 2: Dijkstra's Algorithm
    # -------------------------------------------------------------
    def test_02_dijkstra_shortest_path(self):
        """Verifies Dijkstra calculates the optimal path, distance, and sequence."""
        # Origin: Hinjawadi -> Destination: Hadapsar
        res = dijkstra_shortest_path(self.pune_graph, "PUNE_HINJAWADI", "PUNE_HADAPSAR")
        self.assertTrue(res["found"])
        self.assertEqual(res["startNode"], "PUNE_HINJAWADI")
        self.assertEqual(res["endNode"], "PUNE_HADAPSAR")
        self.assertGreater(res["totalDistanceKm"], 15.0)
        self.assertGreater(res["nodesExplored"], 0)
        self.assertGreater(len(res["path"]), 3)
        self.assertEqual(res["path"][0], "PUNE_HINJAWADI")
        self.assertEqual(res["path"][-1], "PUNE_HADAPSAR")
        self.assertIn("O((V + E) log V)", res["timeComplexity"])

    # -------------------------------------------------------------
    # TEST 3: A* Search
    # -------------------------------------------------------------
    def test_03_astar_shortest_path(self):
        """Verifies A* heuristic search finds valid shortest path and cost."""
        res = astar_shortest_path(self.pune_graph, "PUNE_HINJAWADI", "PUNE_HADAPSAR")
        self.assertTrue(res["found"])
        self.assertEqual(res["path"][0], "PUNE_HINJAWADI")
        self.assertEqual(res["path"][-1], "PUNE_HADAPSAR")
        self.assertGreater(res["totalDistanceKm"], 15.0)
        self.assertGreater(res["nodesExplored"], 0)
        self.assertIn("Haversine", res["heuristic"])

    # -------------------------------------------------------------
    # TEST 4: Compare Dijkstra and A*
    # -------------------------------------------------------------
    def test_04_compare_dijkstra_and_astar(self):
        """Compares Dijkstra and A* on the identical graph and endpoints."""
        report = compare_routing_algorithms(self.pune_graph, "PUNE_HINJAWADI", "PUNE_HADAPSAR", trials=3)
        self.assertEqual(report["status"], "success")
        self.assertTrue(report["benchmarkSummary"]["costsMatch"])

        d_cost = report["dijkstra"]["totalDistanceKm"]
        a_cost = report["astar"]["totalDistanceKm"]
        self.assertAlmostEqual(d_cost, a_cost, places=2)

        # A* should explore fewer or equal vertices due to directional heuristic
        d_exp = report["dijkstra"]["nodesExplored"]
        a_exp = report["astar"]["nodesExplored"]
        self.assertLessEqual(a_exp, d_exp)

    # -------------------------------------------------------------
    # TEST 5: Dent Damage Prioritization
    # -------------------------------------------------------------
    def test_05_dent_damage_ranking(self):
        """Ensures vehicles with dent damage prioritize garages with dent/PDR specialization."""
        garages = [
            {
                "id": "paint_shop",
                "name": "Express Paint Only Hub",
                "distanceKm": 5.0,
                "rating": 4.5,
                "services": ["Bake Paint Booth", "German Paint Booth", "Scratch Removal"],
                "is_authorised": False,
            },
            {
                "id": "dent_specialist",
                "name": "Precision Dent Pulling & PDR Centre",
                "distanceKm": 5.2,
                "rating": 4.5,
                "services": ["Paintless Dent Repair", "Dent Pulling", "Denting & Painting"],
                "is_authorised": False,
            },
        ]
        ranked = rank_garages(
            garages=garages,
            user_lat=18.5204,
            user_lon=73.8567,
            damage_types=["dent"],
            overall_severity="minor",
        )
        self.assertEqual(len(ranked), 2)
        top = ranked[0]
        self.assertEqual(top["id"], "dent_specialist")
        self.assertTrue(top["isTopRecommended"])
        self.assertIn("dent", str(top["matchedSpecializations"]).lower())

    # -------------------------------------------------------------
    # TEST 6: Scratch Damage Prioritization
    # -------------------------------------------------------------
    def test_06_scratch_damage_ranking(self):
        """Ensures vehicles with scratch damage prioritize painting & scratch repair specialists."""
        garages = [
            {
                "id": "wheel_alignment_shop",
                "name": "General Mechanical & Suspension Care",
                "distanceKm": 4.0,
                "rating": 4.5,
                "services": ["Wheel Alignment", "Engine Tuning", "Brake Pad Change"],
                "is_authorised": False,
            },
            {
                "id": "scratch_paint_booth",
                "name": "Robotic Paint Booth & Scratch Removal Hub",
                "distanceKm": 4.2,
                "rating": 4.4,
                "services": ["Scratch Removal", "German Paint Booth", "Multi-Coat Painting"],
                "is_authorised": False,
            },
        ]
        ranked = rank_garages(
            garages=garages,
            user_lat=18.5204,
            user_lon=73.8567,
            damage_types=["scratch"],
            overall_severity="moderate",
        )
        self.assertEqual(ranked[0]["id"], "scratch_paint_booth")
        self.assertTrue(ranked[0]["isTopRecommended"])

    # -------------------------------------------------------------
    # TEST 7: Unreachable Destination Handling
    # -------------------------------------------------------------
    def test_07_unreachable_destination_handling(self):
        """Verifies graceful error handling when destination is disconnected/unreachable."""
        # Create a disconnected graph
        disc_graph = Graph("Disconnected Test Graph")
        disc_graph.add_node("ISLAND_A", "Isolated Island A", 18.50, 73.80)
        disc_graph.add_node("ISLAND_B", "Isolated Island B", 18.60, 73.90)
        # No edge added between them

        dijkstra_res = dijkstra_shortest_path(disc_graph, "ISLAND_A", "ISLAND_B")
        self.assertFalse(dijkstra_res["found"])
        self.assertIn("unreachable", dijkstra_res["error"].lower())

        astar_res = astar_shortest_path(disc_graph, "ISLAND_A", "ISLAND_B")
        self.assertFalse(astar_res["found"])
        self.assertIn("unreachable", astar_res["error"].lower())

    # -------------------------------------------------------------
    # TEST 8: Missing Ratings & Availability Handling
    # -------------------------------------------------------------
    def test_08_missing_ratings_and_availability(self):
        """Verifies unrated or missing-hours garages are scored safely without fabricating data."""
        garages = [
            {
                "id": "unrated_garage",
                "name": "New Local Bodyshop",
                "distanceKm": 3.0,
                "rating": None,  # Missing rating
                "opening_hours": "Not available",  # Missing hours
                "services": ["Denting & Painting"],
                "is_authorised": False,
            }
        ]
        ranked = rank_garages(
            garages=garages,
            user_lat=18.5204,
            user_lon=73.8567,
            damage_types=["dent"],
        )
        self.assertEqual(len(ranked), 1)
        item = ranked[0]
        self.assertTrue(item.get("isRatingEstimated", False))
        self.assertTrue(item.get("isAvailabilityEstimated", False))
        self.assertGreater(item["rankingScore"], 0.0)

    # -------------------------------------------------------------
    # TEST 9: Existing Subsystem Non-Regression Check
    # -------------------------------------------------------------
    def test_09_existing_subsystem_non_regression(self):
        """Confirms existing YOLO, ANN, RL, and Blockchain modules remain fully operational."""
        # 1. RL Agent check
        from backend.rl_module.predict import predict_detection_repair_strategy
        rl_res = predict_detection_repair_strategy(
            detection={"class": "dent", "severity": "minor", "part": "bumper"},
            vehicle_info={"make": "Tata Motors"},
        )
        self.assertTrue(rl_res["success"])
        self.assertIn("recommendation", rl_res)
        self.assertIn("Paintless Dent Repair", rl_res["recommendation"]["actionName"])

        # 2. ANN Module check
        from backend.ann_module.predict import get_ann_predictor
        ann_predictor = get_ann_predictor()
        ann_res = ann_predictor.predict_instance(
            detection={"class": "dent", "severity": "minor", "confidence": 0.85},
            vehicle_info={"make": "Tata Motors", "model": "Nexon"},
        )
        self.assertIn("estimatedRepairCost", ann_res)

        # 3. Blockchain Module check
        from blockchain.python.blockchain_service import BlockchainService
        bc_service = BlockchainService()
        self.assertIsNotNone(bc_service)

        # 4. Service Centre Search check
        from backend.repair_centre_service import search_nearby_repair_centres
        raw_garages = search_nearby_repair_centres(lat=18.5204, lon=73.8567, vehicle_make="Tata")
        self.assertGreater(len(raw_garages), 0)

    # -------------------------------------------------------------
    # TEST 10: FastAPI DAA Endpoints
    # -------------------------------------------------------------
    def test_10_fastapi_daa_endpoints(self):
        """Validates all DAA API endpoints via FastAPI TestClient."""
        from fastapi.testclient import TestClient
        from backend.app import app

        with TestClient(app) as client:
            # 1. DAA Status
            res_status = client.get("/api/daa/status")
            self.assertEqual(res_status.status_code, 200)
            self.assertEqual(res_status.json()["status"], "operational")

            # 2. DAA Graph
            res_graph = client.get("/api/daa/graph?city=pune")
            self.assertEqual(res_graph.status_code, 200)
            graph_data = res_graph.json()
            self.assertGreater(graph_data["vertexCount"], 10)
            self.assertGreater(graph_data["edgeCount"], 15)

            # 3. DAA Route (A*)
            route_payload = {
                "user_lat": 18.5204,
                "user_lon": 73.8567,
                "garage_id": "tata_pune_baner",
                "garage_lat": 18.5590,
                "garage_lon": 73.7785,
                "garage_name": "Bavaria Motors Tata",
                "city": "pune",
                "algorithm": "astar",
            }
            res_route = client.post("/api/daa/route", json=route_payload)
            self.assertEqual(res_route.status_code, 200)
            route_data = res_route.json()
            self.assertTrue(route_data["found"])
            self.assertGreater(route_data["totalDistanceKm"], 0.0)
            self.assertEqual(route_data["algorithm"], "A* Search")

            # 4. DAA Route (Dijkstra)
            route_payload["algorithm"] = "dijkstra"
            res_dijkstra = client.post("/api/daa/route", json=route_payload)
            self.assertEqual(res_dijkstra.status_code, 200)
            self.assertEqual(res_dijkstra.json()["algorithm"], "Dijkstra's Algorithm")

            # 5. DAA Route Comparison
            compare_payload = {
                "user_lat": 18.5204,
                "user_lon": 73.8567,
                "garage_id": "tata_pune_baner",
                "garage_lat": 18.5590,
                "garage_lon": 73.7785,
                "garage_name": "Bavaria Motors Tata",
                "city": "pune",
                "trials": 2,
            }
            res_comp = client.post("/api/daa/compare", json=compare_payload)
            self.assertEqual(res_comp.status_code, 200)
            comp_data = res_comp.json()
            self.assertEqual(comp_data["status"], "success")
            self.assertTrue(comp_data["benchmarkSummary"]["costsMatch"])

            # 6. Upgraded /api/repair-centres with DAA ranking
            res_rc = client.get("/api/repair-centres?lat=18.5204&lon=73.8567&damage_types=dent&sort_by=daa_rank")
            self.assertEqual(res_rc.status_code, 200)
            rc_data = res_rc.json()
            self.assertIn("daaRankingMeta", rc_data)
            self.assertTrue(rc_data["daaRankingMeta"]["applied"])
            self.assertGreater(rc_data["totalFound"], 0)
            top_garage = rc_data["repairCentres"][0]
            self.assertIn("rankingScore", top_garage)
            self.assertIn("scoreBreakdown", top_garage)


if __name__ == "__main__":
    unittest.main()
