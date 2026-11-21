"""
High-Level DAA Service Orchestrator.
Bridges YOLO damage inference, location geocoding, multi-criteria garage ranking,
and graph-based route optimization (Dijkstra vs. A*).
"""

from typing import Any, Dict, List, Optional

from backend.daa_module.astar import astar_shortest_path
from backend.daa_module.dijkstra import dijkstra_shortest_path
from backend.daa_module.garage_ranking import rank_garages
from backend.daa_module.haversine import haversine_distance_km
from backend.daa_module.road_network import (
    connect_location_to_graph,
    get_city_network,
)
from backend.daa_module.route_comparison import compare_routing_algorithms
from backend.repair_centre_service import search_nearby_repair_centres


class DAAService:
    """Coordinates DAA graph routing and multi-criteria garage ranking."""

    def __init__(self):
        pass

    def get_road_network(self, city: str = "pune") -> Dict[str, Any]:
        """Returns the serialized topological road graph for visual rendering."""
        graph = get_city_network(city)
        return graph.to_dict()

    def find_and_rank_garages(
        self,
        user_lat: float,
        user_lon: float,
        damage_types: Optional[List[str]] = None,
        overall_severity: Optional[str] = None,
        vehicle_make: Optional[str] = None,
        rl_recommended_action: Optional[str] = None,
        radius_km: float = 35.0,
        authorised_only: bool = False,
        custom_weights: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves real nearby repair centres, calculates precise Haversine distances,
        and applies multi-criteria ranking scoring.
        """
        # Fetch base candidates from verified directory + live OpenStreetMap
        raw_garages = search_nearby_repair_centres(
            lat=user_lat,
            lon=user_lon,
            vehicle_make=vehicle_make,
            radius_km=radius_km,
            filter_authorised_only=authorised_only,
            sort_by="distance",
        )

        # Apply DAA Multi-Criteria Ranking Algorithm
        ranked = rank_garages(
            garages=raw_garages,
            user_lat=user_lat,
            user_lon=user_lon,
            damage_types=damage_types,
            overall_severity=overall_severity,
            vehicle_make=vehicle_make,
            rl_recommended_action=rl_recommended_action,
            custom_weights=custom_weights,
        )

        return ranked

    def compute_optimized_route(
        self,
        user_lat: float,
        user_lon: float,
        destination_lat: float,
        destination_lon: float,
        destination_id: str,
        destination_name: str,
        city: str = "pune",
        algorithm: str = "dijkstra",
    ) -> Dict[str, Any]:
        """
        Computes the shortest road route using Dijkstra's algorithm on the spatial road graph.
        """
        base_graph = get_city_network(city)
        routing_graph = base_graph.clone()

        # Connect user origin dynamically to nearest road intersections
        origin_node_id = "USER_ORIGIN"
        connect_location_to_graph(
            graph=routing_graph,
            lat=user_lat,
            lon=user_lon,
            node_id=origin_node_id,
            label="Your Current Location",
            node_type="user_origin",
        )

        # Connect destination garage if not already part of base network
        dest_node_id = destination_id
        if not routing_graph.has_node(dest_node_id):
            connect_location_to_graph(
                graph=routing_graph,
                lat=destination_lat,
                lon=destination_lon,
                node_id=dest_node_id,
                label=destination_name,
                node_type="garage",
            )

        # Execute Dijkstra's single-source shortest path algorithm
        route_result = dijkstra_shortest_path(routing_graph, origin_node_id, dest_node_id)

        # Calculate straight-line Haversine distance to distinguish from road distance
        straight_line_km = haversine_distance_km(user_lat, user_lon, destination_lat, destination_lon)
        road_km = route_result.get("totalDistanceKm", 0.0)

        route_result["roadDistanceKm"] = road_km
        route_result["straightLineDistanceKm"] = straight_line_km
        route_result["roadDetourFactor"] = round(road_km / max(0.1, straight_line_km), 2)
        route_result["destinationName"] = destination_name
        route_result["isSimulatedRoadNetwork"] = True
        route_result["routeDataSource"] = "Topological road network model (calibrated with real WGS-84 intersection coordinates)"

        return route_result

    def compare_algorithms_for_destination(
        self,
        user_lat: float,
        user_lon: float,
        destination_lat: float,
        destination_lon: float,
        destination_id: str,
        destination_name: str,
        city: str = "pune",
    ) -> Dict[str, Any]:
        """
        Runs both Dijkstra and A* head-to-head on the identical graph to generate
        measured performance benchmarks and complexity analysis.
        """
        base_graph = get_city_network(city)
        routing_graph = base_graph.clone()

        origin_node_id = "USER_ORIGIN"
        connect_location_to_graph(
            graph=routing_graph,
            lat=user_lat,
            lon=user_lon,
            node_id=origin_node_id,
            label="Your Current Location",
            node_type="user_origin",
        )

        dest_node_id = destination_id
        if not routing_graph.has_node(dest_node_id):
            connect_location_to_graph(
                graph=routing_graph,
                lat=destination_lat,
                lon=destination_lon,
                node_id=dest_node_id,
                label=destination_name,
                node_type="garage",
            )

        report = compare_routing_algorithms(
            graph=routing_graph,
            start_node_id=origin_node_id,
            end_node_id=dest_node_id,
            trials=3,
        )

        straight_line_km = haversine_distance_km(user_lat, user_lon, destination_lat, destination_lon)
        report["benchmarkSummary"]["straightLineKm"] = straight_line_km
        report["benchmarkSummary"]["destinationName"] = destination_name

        return report


_daa_singleton: Optional[DAAService] = None


def get_daa_service() -> DAAService:
    """Returns the singleton DAAService instance."""
    global _daa_singleton
    if _daa_singleton is None:
        _daa_singleton = DAAService()
    return _daa_singleton
