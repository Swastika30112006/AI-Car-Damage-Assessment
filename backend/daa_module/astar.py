"""
A* (A-Star) Search Algorithm for Route Optimization.
Implements heuristic-guided shortest path search on spatial graphs.

Mathematical Formulation:
    f(n) = g(n) + h(n)
Where:
    g(n) = Exact accumulated cost (distance in km) from origin to node n.
    h(n) = Admissible heuristic estimate of remaining cost from node n to destination.
           Computed via spherical Haversine distance between coordinates of n and target.
    f(n) = Estimated total cost of path passing through node n to target.

Admissibility and Consistency Proof:
    - Admissibility: The great-circle (Haversine) distance represents the shortest possible physical
      distance between two geographic points on Earth. Any actual road distance c(u, v) is >= Haversine(u, v).
      Therefore, h(n) <= h*(n) for all n, guaranteeing that A* finds the optimal shortest path.
    - Consistency (Monotonicity): By the spherical triangle inequality on Earth's surface,
      h(u) <= Haversine(u, v) + h(v) <= c(u, v) + h(v). Thus h(n) is consistent, ensuring that
      nodes need not be re-expanded once settled.

Complexity:
    - Worst-Case Time Complexity: O((|V| + |E|) log |V|)
    - Effective Time: Significantly faster than Dijkstra due to directional heuristic pruning.
    - Space Complexity: O(|V|)
"""

import heapq
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from backend.daa_module.graph import Graph, Node
from backend.daa_module.haversine import haversine_distance_km


def default_haversine_heuristic(node_a: Node, node_b: Node) -> float:
    """Computes straight-line Haversine distance between two spatial graph nodes in km."""
    if node_a.lat == 0.0 and node_a.lon == 0.0:
        return 0.0
    if node_b.lat == 0.0 and node_b.lon == 0.0:
        return 0.0
    return haversine_distance_km(node_a.lat, node_a.lon, node_b.lat, node_b.lon)


def astar_shortest_path(
    graph: Graph,
    start_node_id: str,
    end_node_id: str,
    heuristic_fn: Optional[Callable[[Node, Node], float]] = None,
) -> Dict[str, Any]:
    """
    Executes A* Search to find the shortest road route from start_node_id to end_node_id.

    Args:
        graph: Graph instance representing the road network.
        start_node_id: Identifier of the source vertex.
        end_node_id: Identifier of the target vertex.
        heuristic_fn: Optional heuristic callback h(u, target). Defaults to Haversine distance.

    Returns:
        Dictionary containing path, distance, nodes explored, and performance metrics.
    """
    start_time = time.perf_counter()

    # Input validation
    if not graph.has_node(start_node_id):
        raise ValueError(f"Origin node '{start_node_id}' not found in road network graph.")
    if not graph.has_node(end_node_id):
        raise ValueError(f"Destination node '{end_node_id}' not found in road network graph.")

    target_node = graph.get_node(end_node_id)
    h_func = heuristic_fn or default_haversine_heuristic

    # g_score: exact minimum distance from start to node
    g_score: Dict[str, float] = {node_id: float("inf") for node_id in graph.nodes}
    g_score[start_node_id] = 0.0

    # f_score: g_score + h_score
    start_node = graph.get_node(start_node_id)
    initial_h = h_func(start_node, target_node) if start_node and target_node else 0.0
    f_score: Dict[str, float] = {node_id: float("inf") for node_id in graph.nodes}
    f_score[start_node_id] = initial_h

    # Predecessor map for path reconstruction: child -> (parent_id, road_name, edge_weight)
    prev: Dict[str, Optional[Tuple[str, str, float]]] = {node_id: None for node_id in graph.nodes}

    # Binary Min-Heap Priority Queue: stores tuples of (f_score, g_score, node_id)
    # Breaking ties with g_score (higher g preferred to advance closer to goal)
    pq: List[Tuple[float, float, str]] = [(initial_h, 0.0, start_node_id)]

    # Closed set of settled vertices
    closed_set: Set[str] = set()

    nodes_explored_count = 0
    visited_order: List[str] = []
    destination_reached = False

    while pq:
        current_f, current_g, u = heapq.heappop(pq)

        if u in closed_set:
            continue

        closed_set.add(u)
        nodes_explored_count += 1
        visited_order.append(u)

        # Early termination upon reaching destination
        if u == end_node_id:
            destination_reached = True
            break

        current_u_node = graph.get_node(u)

        for edge in graph.get_neighbors(u):
            v = edge.target_id
            if v in closed_set:
                continue

            tentative_g = current_g + edge.weight
            if tentative_g < g_score[v]:
                prev[v] = (u, edge.road_name, edge.weight)
                g_score[v] = tentative_g

                v_node = graph.get_node(v)
                h_val = h_func(v_node, target_node) if v_node and target_node else 0.0
                new_f = tentative_g + h_val
                f_score[v] = new_f

                heapq.heappush(pq, (new_f, tentative_g, v))

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    # Unreachable check
    if not destination_reached and g_score[end_node_id] == float("inf"):
        return {
            "found": False,
            "error": f"Destination node '{end_node_id}' is unreachable from origin '{start_node_id}'.",
            "path": [],
            "pathDetails": [],
            "totalDistanceKm": float("inf"),
            "nodesExplored": nodes_explored_count,
            "visitedNodesOrder": visited_order,
            "executionTimeMs": round(elapsed_ms, 4),
            "algorithm": "A* Search",
            "heuristic": "Spherical Haversine Great-Circle Distance (Admissible & Consistent)",
            "timeComplexity": "O((V + E) log V)",
            "spaceComplexity": "O(V)",
        }

    # Reconstruct optimal path
    path_nodes: List[str] = []
    path_segments: List[Dict[str, Any]] = []
    curr = end_node_id

    while curr is not None:
        path_nodes.append(curr)
        step = prev[curr]
        if step is not None:
            parent_id, road_name, seg_weight = step
            node_obj = graph.get_node(curr)
            path_segments.append({
                "fromNode": parent_id,
                "toNode": curr,
                "roadName": road_name,
                "distanceKm": round(seg_weight, 3),
                "lat": node_obj.lat if node_obj else None,
                "lon": node_obj.lon if node_obj else None,
            })
            curr = parent_id
        else:
            break

    path_nodes.reverse()
    path_segments.reverse()

    path_details = []
    for idx, nid in enumerate(path_nodes):
        n = graph.get_node(nid)
        road_used = path_segments[idx - 1]["roadName"] if idx > 0 and idx - 1 < len(path_segments) else "Origin Point"
        path_details.append({
            "nodeId": nid,
            "label": n.label if n else nid,
            "lat": n.lat if n else 0.0,
            "lon": n.lon if n else 0.0,
            "type": n.node_type if n else "intersection",
            "roadUsed": road_used,
        })

    return {
        "found": True,
        "path": path_nodes,
        "pathDetails": path_details,
        "pathSegments": path_segments,
        "totalDistanceKm": round(g_score[end_node_id], 3),
        "nodesExplored": nodes_explored_count,
        "visitedNodesOrder": visited_order,
        "executionTimeMs": round(elapsed_ms, 4),
        "algorithm": "A* Search",
        "heuristic": "Spherical Haversine Great-Circle Distance (Admissible & Consistent)",
        "timeComplexity": "O((V + E) log V)",
        "spaceComplexity": "O(V)",
        "startNode": start_node_id,
        "endNode": end_node_id,
    }
