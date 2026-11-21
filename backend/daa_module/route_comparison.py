"""
Comparative Performance Analysis: Dijkstra vs. A* Search.
Executes both shortest-path graph algorithms on the identical road network and endpoints,
capturing high-resolution empirical benchmarks and theoretical complexity proofs.
"""

import time
from typing import Any, Dict, List, Optional

from backend.daa_module.astar import astar_shortest_path
from backend.daa_module.dijkstra import dijkstra_shortest_path
from backend.daa_module.graph import Graph


def compare_routing_algorithms(
    graph: Graph,
    start_node_id: str,
    end_node_id: str,
    trials: int = 5,
) -> Dict[str, Any]:
    """
    Executes and statistically benchmarks Dijkstra's and A* search algorithms
    on identical graph topology and terminal pairs.

    Args:
        graph: Road network Graph instance.
        start_node_id: Source node identifier.
        end_node_id: Destination node identifier.
        trials: Number of benchmark warmup and timing iterations.

    Returns:
        Structured comparative report with execution timings, node exploration statistics,
        path lengths, and academic complexity analysis.
    """
    if not graph.has_node(start_node_id):
        raise ValueError(f"Origin node '{start_node_id}' does not exist in graph.")
    if not graph.has_node(end_node_id):
        raise ValueError(f"Destination node '{end_node_id}' does not exist in graph.")

    # 1. Run Dijkstra
    dijkstra_times: List[float] = []
    dijkstra_res = None
    for _ in range(max(1, trials)):
        t0 = time.perf_counter()
        dijkstra_res = dijkstra_shortest_path(graph, start_node_id, end_node_id)
        dijkstra_times.append((time.perf_counter() - t0) * 1000.0)

    # 2. Run A*
    astar_times: List[float] = []
    astar_res = None
    for _ in range(max(1, trials)):
        t0 = time.perf_counter()
        astar_res = astar_shortest_path(graph, start_node_id, end_node_id)
        astar_times.append((time.perf_counter() - t0) * 1000.0)

    avg_dijkstra_ms = round(sum(dijkstra_times) / len(dijkstra_times), 4)
    avg_astar_ms = round(sum(astar_times) / len(astar_times), 4)

    d_explored = dijkstra_res.get("nodesExplored", 0)
    a_explored = astar_res.get("nodesExplored", 0)

    # Calculate search space reduction achieved by A*'s directional heuristic
    if d_explored > 0:
        search_reduction_pct = round(((d_explored - a_explored) / d_explored) * 100.0, 1)
    else:
        search_reduction_pct = 0.0

    d_cost = dijkstra_res.get("totalDistanceKm", 0.0)
    a_cost = astar_res.get("totalDistanceKm", 0.0)

    # Path cost equality verification
    cost_diff = abs(d_cost - a_cost)
    costs_match = cost_diff < 0.001

    return {
        "status": "success",
        "benchmarkSummary": {
            "origin": start_node_id,
            "originLabel": graph.get_node(start_node_id).label if graph.get_node(start_node_id) else start_node_id,
            "destination": end_node_id,
            "destinationLabel": graph.get_node(end_node_id).label if graph.get_node(end_node_id) else end_node_id,
            "graphVertices": graph.vertex_count,
            "graphEdges": graph.edge_count,
            "trialsRan": trials,
            "costsMatch": costs_match,
            "searchReductionPct": search_reduction_pct,
            "heuristicSpeedupFactor": round(avg_dijkstra_ms / max(0.0001, avg_astar_ms), 2),
        },
        "dijkstra": {
            "algorithm": "Dijkstra's Shortest Path",
            "found": dijkstra_res.get("found", False),
            "executionTimeMs": avg_dijkstra_ms,
            "nodesExplored": d_explored,
            "pathLengthHops": len(dijkstra_res.get("path", [])),
            "totalDistanceKm": d_cost,
            "path": dijkstra_res.get("path", []),
            "pathDetails": dijkstra_res.get("pathDetails", []),
            "visitedNodesOrder": dijkstra_res.get("visitedNodesOrder", []),
            "timeComplexity": "O((|V| + |E|) log |V|)",
            "spaceComplexity": "O(|V|)",
            "searchStrategy": "Exhaustive Uniform-Cost Wavefront Expansion",
        },
        "astar": {
            "algorithm": "A* Search",
            "found": astar_res.get("found", False),
            "executionTimeMs": avg_astar_ms,
            "nodesExplored": a_explored,
            "pathLengthHops": len(astar_res.get("path", [])),
            "totalDistanceKm": a_cost,
            "path": astar_res.get("path", []),
            "pathDetails": astar_res.get("pathDetails", []),
            "visitedNodesOrder": astar_res.get("visitedNodesOrder", []),
            "heuristic": "Spherical Haversine Distance (Admissible & Monotonic)",
            "timeComplexity": "O((|V| + |E|) log |V|) worst-case; O(b^d) directed",
            "spaceComplexity": "O(|V|)",
            "searchStrategy": "Heuristic-Guided Goal-Directed Best-First Search",
        },
        "academicAnalysis": {
            "admissibility": "Haversine straight-line distance is guaranteed to be <= real road distance, ensuring optimal path finding without overestimation.",
            "efficiency": f"A* pruned {search_reduction_pct}% of node expansions compared to Dijkstra's unguided exploration.",
            "theoreticalTakeaway": "Dijkstra explores radially in all directions (O((V+E) log V)), whereas A* focuses search towards the goal using f(n) = g(n) + h(n), drastically cutting queue churn.",
        },
    }
