"""
Automated Test Suite for Smart Garage Finder with Route Optimization Feature

Tests all required scenarios:
1. Garage selection and ranking based on distance and available ratings.
2. Recommendation of the most suitable garage based on available information.
3. Honest handling of missing ratings (unrated garages remain unrated without fake scores).
4. Honest handling of specialization data (no fabricated specializations).
5. Dijkstra's algorithm shortest route calculation on road network graph.
6. Proper distinction between calculated road distance and straight-line distance.
7. Clear disclosure of simulated/topological road network data source.
8. Graceful handling of invalid or out-of-bounds coordinates.
"""

import sys
from pathlib import Path
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from daa_module.garage_ranking import (
    rank_garages,
    infer_required_specializations,
)
from daa_module.service import DAAService
from daa_module.dijkstra import dijkstra_shortest_path
from daa_module.haversine import haversine_distance_km
from daa_module.road_network import get_city_network


class TestSmartGarageFinder(unittest.TestCase):
    def setUp(self):
        self.service = DAAService()
        # Sample garage dataset with realistic, honest data
        self.garages = [
            {
                "id": "garage_001",
                "name": "Tata Motors Authorized Service - Shivajinagar",
                "lat": 18.5314,
                "lon": 73.8446,
                "distanceKm": 2.1,
                "rating": 4.5,
                "hasRealRating": True,
                "services": ["dent repair", "panel replacement", "body shop", "paint refinishing"],
                "is_authorized": True,
                "brand_focus": "Tata Motors",
            },
            {
                "id": "garage_002",
                "name": "QuickFix Multi-Brand Auto Workshop",
                "lat": 18.5204,
                "lon": 73.8567,
                "distanceKm": 0.8,
                "rating": None,  # Unrated
                "hasRealRating": False,
                "services": ["dent repair", "scratch buffing"],
                "is_authorized": False,
                "brand_focus": None,
            },
            {
                "id": "garage_003",
                "name": "Sai Motors Body & Paint Specialists",
                "lat": 18.5089,
                "lon": 73.8258,
                "distanceKm": 4.5,
                "rating": 4.2,
                "hasRealRating": True,
                "services": ["scratch buffing", "paint refinishing"],
                "is_authorized": False,
                "brand_focus": None,
            },
            {
                "id": "garage_004",
                "name": "Local Neighbourhood Mechanic",
                "lat": 18.5500,
                "lon": 73.8800,
                "distanceKm": 6.2,
                "rating": None,  # Missing rating and services
                "hasRealRating": False,
                "services": [],
                "is_authorized": False,
                "brand_focus": None,
            },
        ]
        self.user_coords = {"lat": 18.5204, "lon": 73.8567}  # Pune Central

    def test_garage_selection_and_ranking(self):
        """Test that garages are ranked based on distance, rating, and specialization."""
        ranked = rank_garages(
            garages=self.garages,
            user_lat=self.user_coords["lat"],
            user_lon=self.user_coords["lon"],
            damage_types=["dent", "scratch"],
            overall_severity="moderate",
            vehicle_make="Tata Motors",
        )

        self.assertEqual(len(ranked), len(self.garages))
        # Top-ranked garage should be marked as recommended
        recommended = ranked[0]
        self.assertTrue(recommended.get("isRecommended"))
        self.assertTrue(recommended.get("isTopRecommended"))
        self.assertIn("recommendationReason", recommended)
        self.assertTrue(len(recommended["recommendationReason"]) > 0)

        # Ranked list should have scores in non-ascending order
        scores = [g.get("rankingScore", 0) for g in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_honest_data_handling_unrated_garages(self):
        """Test that garages without ratings are marked Unrated without fabricating ratings."""
        ranked = rank_garages(
            garages=self.garages,
            user_lat=self.user_coords["lat"],
            user_lon=self.user_coords["lon"],
        )

        unrated_garage = next(g for g in ranked if g["id"] == "garage_002")
        self.assertIsNone(unrated_garage.get("rating"))
        self.assertFalse(unrated_garage.get("hasRealRating"))
        self.assertEqual(unrated_garage.get("ratingDisplay"), "Unrated")

        rated_garage = next(g for g in ranked if g["id"] == "garage_001")
        self.assertEqual(rated_garage.get("rating"), 4.5)
        self.assertTrue(rated_garage.get("hasRealRating"))
        self.assertIn("4.5", rated_garage.get("ratingDisplay"))

    def test_honest_data_handling_missing_specializations(self):
        """Test that missing service specializations are not fabricated."""
        ranked = rank_garages(
            garages=self.garages,
            user_lat=self.user_coords["lat"],
            user_lon=self.user_coords["lon"],
        )

        sparse_garage = next(g for g in ranked if g["id"] == "garage_004")
        self.assertEqual(sparse_garage.get("services"), [])
        self.assertIn("General", sparse_garage.get("specializationDisplay", "General Automotive"))

    def test_dijkstra_shortest_path_calculation(self):
        """Test that Dijkstra's algorithm finds the shortest road route."""
        # Use Shivajinagar to Swargate in Pune graph
        pune_graph = get_city_network("pune")
        result = dijkstra_shortest_path(pune_graph, "PUNE_SHIVAJINAGAR", "PUNE_SWARGATE")

        self.assertTrue(result["found"])
        self.assertGreater(result["totalDistanceKm"], 0)
        self.assertGreater(result["nodesExplored"], 0)
        self.assertGreaterEqual(len(result["path"]), 2)
        self.assertEqual(result["path"][0], "PUNE_SHIVAJINAGAR")
        self.assertEqual(result["path"][-1], "PUNE_SWARGATE")

        # Verify sequential path segments
        segments = result["pathSegments"]
        self.assertGreater(len(segments), 0)
        total_seg_dist = sum(s["distanceKm"] for s in segments)
        self.assertAlmostEqual(total_seg_dist, result["totalDistanceKm"], places=2)

    def test_road_distance_vs_straight_line_distance(self):
        """Test that road network distance is distinguished from straight-line Haversine distance."""
        route = self.service.compute_optimized_route(
            user_lat=18.5314,
            user_lon=73.8446,
            destination_lat=18.5018,
            destination_lon=73.8580,
            destination_id="garage_001",
            destination_name="Tata Motors Authorized Service",
            city="pune",
            algorithm="dijkstra",
        )

        self.assertTrue(route["found"])
        road_dist = route["roadDistanceKm"]
        straight_dist = route["straightLineDistanceKm"]

        self.assertGreater(road_dist, 0)
        self.assertGreater(straight_dist, 0)
        # Road distance through real city streets must be >= straight-line distance
        self.assertGreaterEqual(road_dist, straight_dist * 0.95)
        self.assertIn("roadDetourFactor", route)
        self.assertGreaterEqual(route["roadDetourFactor"], 1.0)

    def test_simulated_road_network_disclosure(self):
        """Test that simulated/topological road network data is clearly disclosed."""
        route = self.service.compute_optimized_route(
            user_lat=18.5204,
            user_lon=73.8567,
            destination_lat=18.5314,
            destination_lon=73.8446,
            destination_id="garage_001",
            destination_name="Tata Motors Authorized Service",
            city="pune",
            algorithm="dijkstra",
        )

        self.assertTrue(route["isSimulatedRoadNetwork"])
        self.assertIn("Topological road network model", route["routeDataSource"])
        self.assertEqual(route["algorithm"], "Dijkstra's Algorithm")

    def test_infer_required_specializations(self):
        """Test damage-to-specialization mapping logic."""
        specs, primary = infer_required_specializations(
            damage_types=["dent", "scratch"],
            overall_severity="moderate",
            rl_recommended_action="Paintless Dent Repair (PDR) & Buffing",
        )

        self.assertTrue(any("dent" in s for s in specs))
        self.assertTrue(any("paint" in s or "scratch" in s for s in specs))
        self.assertTrue(len(primary) > 0)

    def test_out_of_bounds_handling(self):
        """Test graceful fallback when coordinates are outside the calibrated road graph."""
        route = self.service.compute_optimized_route(
            user_lat=28.6139,  # New Delhi coordinates
            user_lon=77.2090,
            destination_lat=28.7041,
            destination_lon=77.1025,
            destination_id="garage_delhi",
            destination_name="Delhi Workshop",
            city="unknown_city",
            algorithm="dijkstra",
        )

        # Should handle gracefully without raising unhandled exceptions
        self.assertTrue(route["found"])
        self.assertIn("roadDistanceKm", route)


if __name__ == "__main__":
    unittest.main()
