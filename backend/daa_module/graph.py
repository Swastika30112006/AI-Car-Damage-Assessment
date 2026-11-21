"""
Graph Representation for Road Networks and Service Centre Topologies.
Implements an adjacency list graph structure with spatial nodes and weighted edges.

Time Complexity of Operations:
    - add_node: O(1)
    - add_edge: O(1)
    - get_neighbors: O(deg(v)) where deg(v) is the degree of node v
    - get_node: O(1) average lookup
Space Complexity: O(V + E) where V = vertices (intersections), E = edges (roads)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class Node:
    """Represents a road intersection, landmark, or service centre."""
    id: str
    label: str
    lat: float
    lon: float
    node_type: str = "intersection"  # "intersection", "garage", "user_origin", "landmark"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "lat": self.lat,
            "lon": self.lon,
            "type": self.node_type,
            "metadata": self.metadata,
        }


@dataclass
class Edge:
    """Represents a road segment connecting two nodes with distance weight."""
    target_id: str
    weight: float  # Road distance in kilometres
    road_name: str = "Arterial Road"
    speed_limit_kmh: float = 40.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target_id,
            "weight": round(self.weight, 3),
            "roadName": self.road_name,
            "speedLimit": self.speed_limit_kmh,
        }


class Graph:
    """
    Weighted Directed/Undirected Graph implemented via an Adjacency List.
    Nodes represent geographical intersections; edges represent road segments.
    """

    def __init__(self, name: str = "Road Network Graph"):
        self.name: str = name
        self.nodes: Dict[str, Node] = {}
        self.adj: Dict[str, List[Edge]] = {}

    def add_node(
        self,
        node_id: str,
        label: Optional[str] = None,
        lat: float = 0.0,
        lon: float = 0.0,
        node_type: str = "intersection",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Node:
        """Adds a vertex (intersection or facility) to the graph."""
        clean_id = str(node_id).strip()
        if clean_id not in self.nodes:
            node = Node(
                id=clean_id,
                label=label or clean_id,
                lat=float(lat),
                lon=float(lon),
                node_type=node_type,
                metadata=metadata or {},
            )
            self.nodes[clean_id] = node
            self.adj[clean_id] = []
        return self.nodes[clean_id]

    def add_edge(
        self,
        u: str,
        v: str,
        weight: float,
        road_name: str = "Arterial Road",
        bidirectional: bool = True,
        speed_limit_kmh: float = 40.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Adds a weighted directed edge from u to v.
        If bidirectional=True, also adds reverse edge from v to u.
        """
        if u not in self.nodes:
            raise KeyError(f"Source node '{u}' does not exist in graph '{self.name}'.")
        if v not in self.nodes:
            raise KeyError(f"Target node '{v}' does not exist in graph '{self.name}'.")

        weight_val = max(0.001, float(weight))
        meta = metadata or {}

        # Add forward edge
        self.adj[u].append(Edge(target_id=v, weight=weight_val, road_name=road_name, speed_limit_kmh=speed_limit_kmh, metadata=meta))

        # Add backward edge if bidirectional road
        if bidirectional:
            self.adj[v].append(Edge(target_id=u, weight=weight_val, road_name=road_name, speed_limit_kmh=speed_limit_kmh, metadata=meta))

    def get_neighbors(self, node_id: str) -> List[Edge]:
        """Returns adjacent edges for node_id."""
        return self.adj.get(node_id, [])

    def get_node(self, node_id: str) -> Optional[Node]:
        """Returns Node object or None."""
        return self.nodes.get(node_id)

    def has_node(self, node_id: str) -> bool:
        """Checks if a node exists."""
        return node_id in self.nodes

    @property
    def vertex_count(self) -> int:
        """Total number of vertices |V|."""
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        """Total number of directed edges |E|."""
        return sum(len(edges) for edges in self.adj.values())

    def clone(self) -> "Graph":
        """Creates a deep copy of the graph for dynamic node injections."""
        new_g = Graph(name=self.name)
        for n_id, n in self.nodes.items():
            new_g.add_node(n_id, n.label, n.lat, n.lon, n.node_type, dict(n.metadata))
        for u, edges in self.adj.items():
            for e in edges:
                new_g.adj[u].append(
                    Edge(
                        target_id=e.target_id,
                        weight=e.weight,
                        road_name=e.road_name,
                        speed_limit_kmh=e.speed_limit_kmh,
                        metadata=dict(e.metadata),
                    )
                )
        return new_g

    def to_dict(self) -> Dict[str, Any]:
        """Serializes graph topology for UI visualization and API consumers."""
        edges_list = []
        seen_edges: Set[Tuple[str, str]] = set()

        for u, edges in self.adj.items():
            for e in edges:
                v = e.target_id
                # Avoid duplicate entries for visualization if undirected
                pair = tuple(sorted([u, v]))
                if pair not in seen_edges:
                    seen_edges.add(pair)
                    edges_list.append({
                        "source": u,
                        "target": v,
                        "weight": round(e.weight, 2),
                        "roadName": e.road_name,
                    })

        return {
            "name": self.name,
            "vertexCount": self.vertex_count,
            "edgeCount": self.edge_count,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": edges_list,
        }
