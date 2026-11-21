"""
Dijkstra's Single-Source Shortest Path Algorithm for Road Networks.
Implements the optimal shortest path search on a weighted graph using a Binary Min-Heap Priority Queue.

Complexity Analysis:
    - Time Complexity: O((|V| + |E|) log |V|)
      Each vertex is extracted from the binary heap at most once: |V| * log |V|.
      Each edge is relaxed at most once, performing a heap push/decrease-key: |E| * log |V|.
    - Space Complexity: O(|V| + |E|)
      Distances table: O(|V|), Predecessors map: O(|V|), Priority Queue: O(|V|), Adjacency List: O(|V| + |E|).
"""

import heapq
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.daa_module.graph import Graph, Node


def dijkstra_shortest_path(
    graph: Graph,
    start_node_id: str,
    end_node_id: str,
) -> Dict[str, Any]:
    """
    Executes Dijkstra's algorithm to compute the shortest road path from start_node_id to end_node_id.

    Args:
        graph: Graph instance representing the road network.
        start_node_id: Identifier of the source vertex.
        end_node_id: Identifier of the target vertex.

    Returns:
        Dictionary containing:
            - found: bool (True if path exists, False if unreachable)
            - path: List of node IDs in sequence from start to end
            - pathDetails: List of detailed node objects with lat/lon and road names
            - totalDistanceKm: Total path distance in km
            - nodesExplored: Total number of vertices popped from the priority queue
            - visitedNodesOrder: Order of nodes visited during exploration
            - executionTimeMs: Execution time in milliseconds
            - algorithm: "Dijkstra"
            - timeComplexity: "O((V + E) log V)"
            - spaceComplexity: "O(V)"
    """
    start_time = time.perf_counter()

    # Input validation
    if not graph.has_node(start_node_id):
        raise ValueError(f"Origin node '{start_node_id}' not found in road network graph.")
    if not graph.has_node(end_node_id):
        raise ValueError(f"Destination node '{end_node_id}' not found in road network graph.")

    # Distance table: node_id -> minimum tentative distance from start
    dist: Dict[str, float] = {node_id: float("inf") for node_id in graph.nodes}
    dist[start_node_id] = 0.0

    # Predecessor map for path reconstruction: child -> (parent_id, road_name, edge_weight)
    prev: Dict[str, Optional[Tuple[str, str, float]]] = {node_id: None for node_id in graph.nodes}

    # Binary Min-Heap Priority Queue: stores tuples of (tentative_distance, node_id)
    pq: List[Tuple[float, str]] = [(0.0, start_node_id)]

    # Set of settled vertices whose shortest path is finalized
    settled: Set[str] = set()

    nodes_explored_count = 0
    visited_order: List[str] = []

    destination_reached = False

    while pq:
        current_dist, u = heapq.heappop(pq)

        # Skip obsolete entries in the priority queue (lazy deletion)
        if u in settled:
            continue

        settled.add(u)
        nodes_explored_count += 1
        visited_order.append(u)

        # Early termination: once destination is extracted from min-heap, its shortest distance is optimal
        if u == end_node_id:
            destination_reached = True
            break

        # Edge relaxation step for all adjacent vertices v
        for edge in graph.get_neighbors(u):
            v = edge.target_id
            if v in settled:
                continue

            new_dist = current_dist + edge.weight
            if new_dist < dist[v]:
                dist[v] = new_dist
                prev[v] = (u, edge.road_name, edge.weight)
                heapq.heappush(pq, (new_dist, v))

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    # Path reconstruction
    if not destination_reached and dist[end_node_id] == float("inf"):
        return {
            "found": False,
            "error": f"Destination node '{end_node_id}' is unreachable from origin '{start_node_id}'.",
            "path": [],
            "pathDetails": [],
            "totalDistanceKm": float("inf"),
            "nodesExplored": nodes_explored_count,
            "visitedNodesOrder": visited_order,
            "executionTimeMs": round(elapsed_ms, 4),
            "algorithm": "Dijkstra's Algorithm",
            "timeComplexity": "O((V + E) log V)",
            "spaceComplexity": "O(V)",
        }

    # Backtrack from destination to source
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

    # Build detailed node list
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
        "totalDistanceKm": round(dist[end_node_id], 3),
        "nodesExplored": nodes_explored_count,
        "visitedNodesOrder": visited_order,
        "executionTimeMs": round(elapsed_ms, 4),
        "algorithm": "Dijkstra's Algorithm",
        "timeComplexity": "O((V + E) log V)",
        "spaceComplexity": "O(V)",
        "startNode": start_node_id,
        "endNode": end_node_id,
    }
