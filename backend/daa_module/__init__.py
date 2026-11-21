"""
Design and Analysis of Algorithms (DAA) Module.
Provides algorithmic solutions for:
    - Great-Circle Haversine Geographical Distance
    - Dijkstra's Single-Source Shortest Path Algorithm (O((V+E) log V))
    - A* (A-Star) Heuristic Goal-Directed Path Optimization
    - Multi-Criteria Garage Utility Ranking (Timsort O(N log N))
    - Comparative Algorithmic Benchmarking and Computational Complexity
"""

from backend.daa_module.astar import astar_shortest_path
from backend.daa_module.dijkstra import dijkstra_shortest_path
from backend.daa_module.garage_ranking import rank_garages
from backend.daa_module.graph import Edge, Graph, Node
from backend.daa_module.haversine import EARTH_RADIUS_KM, haversine_distance_km, validate_coordinates
from backend.daa_module.road_network import (
    build_delhi_arterial_network,
    build_mumbai_arterial_network,
    build_pune_arterial_network,
    connect_location_to_graph,
    get_city_network,
)
from backend.daa_module.route_comparison import compare_routing_algorithms
from backend.daa_module.service import DAAService, get_daa_service

__all__ = [
    "haversine_distance_km",
    "validate_coordinates",
    "EARTH_RADIUS_KM",
    "Graph",
    "Node",
    "Edge",
    "dijkstra_shortest_path",
    "astar_shortest_path",
    "rank_garages",
    "build_pune_arterial_network",
    "build_mumbai_arterial_network",
    "build_delhi_arterial_network",
    "get_city_network",
    "connect_location_to_graph",
    "compare_routing_algorithms",
    "DAAService",
    "get_daa_service",
]
