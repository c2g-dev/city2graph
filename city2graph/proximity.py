"""
Proximity-Based Graph Generation Module.

This module provides comprehensive functionality for generating graph networks based
on spatial proximity relationships between geographic features. It implements several
classical proximity models commonly used in spatial network analysis and geographic
information systems. The module is particularly useful for constructing heterogeneous
graphs from multiple domains of geospatial relations, enabling complex spatial analysis
across different feature types and scales.
"""

# Future annotations for type hints
from __future__ import annotations

# Standard library imports
import logging
import math
import warnings
from dataclasses import dataclass
from itertools import pairwise
from numbers import Real
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast

if TYPE_CHECKING:  # Only needed for typing annotations
    from collections.abc import Hashable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from scipy import sparse


# Third-party imports
import geopandas as gpd
import libpysal
import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.spatial import Delaunay
from scipy.spatial import cKDTree
from scipy.spatial import distance as sdist
from shapely import get_coordinates
from shapely.geometry import LineString

# Local imports
from .base import GeoDataProcessor
from .base import adjacency
from .base import closest_positions
from .base import distance_batches
from .base import frame_records
from .base import geometry_column_crs
from .base import row_batches
from .utils import gdf_to_nx
from .utils import nx_to_gdf
from .utils import symmetrize_edges
from .utils import validate_gdf

# Module logger configuration
logger = logging.getLogger(__name__)

__all__ = [
    "bridge_nodes",
    "contiguity_graph",
    "delaunay_graph",
    "euclidean_minimum_spanning_tree",
    "fixed_radius_graph",
    "gabriel_graph",
    "group_nodes",
    "knn_graph",
    "relative_neighborhood_graph",
    "waxman_graph",
]

# Simple type alias for readability
EdgePair = tuple[Any, Any]

AUTO_NETWORK_LENGTH_ATTR = "__c2g_edge_length"
_FAST_REAL_TYPES = (float, int, np.floating, np.integer)
_REAL_NUMBER_TYPES = (*_FAST_REAL_TYPES, Real)
_MAX_WEIGHT_ERROR_EXAMPLES = 3


def _validate_preferred_network_weight(graph: nx.Graph, preferred_attr: str) -> None:
    """
    Validate a user-supplied network edge weight attribute in a single pass.

    Checks that every edge provides a real numeric value that is non-negative
    and not NaN (positive infinity is permitted to represent impassable edges).
    Missing or non-numeric weights take precedence over negative/NaN values,
    matching the original two-stage error priority.

    Parameters
    ----------
    graph : networkx.Graph
        Network graph whose edges are validated.
    preferred_attr : str
        Edge attribute name to check.

    Raises
    ------
    ValueError
        If any edge is missing a numeric value or has a negative or NaN weight.
    """
    missing: list[EdgePair] = []
    invalid: list[EdgePair] = []
    for u, v, data in graph.edges(data=True):
        value = data.get(preferred_attr)
        # Both negative values and NaN fail ``>= 0`` while +inf passes.
        if isinstance(value, _FAST_REAL_TYPES):
            if value >= 0:
                continue
        elif isinstance(value, Real):
            if float(value) >= 0:
                continue
        else:
            missing.append((u, v))
            if len(missing) == _MAX_WEIGHT_ERROR_EXAMPLES:
                break
            continue
        if len(invalid) < _MAX_WEIGHT_ERROR_EXAMPLES:
            invalid.append((u, v))

    if missing:
        sample = ", ".join(map(str, missing))
        msg = (
            f"Edges missing numeric '{preferred_attr}' attribute required for network weights;"
            f" examples: {sample}"
        )
        raise ValueError(msg)
    if invalid:
        sample = ", ".join(map(str, invalid))
        msg = f"Network weights in '{preferred_attr}' must be non-negative and not NaN; examples: {sample}"
        raise ValueError(msg)


def _resolve_network_weight_attribute(
    graph: nx.Graph,
    pos: dict[Any, tuple[float, float]],
    preferred_attr: str | None,
    geometry_column: Hashable | None,
) -> str:
    """
    Return edge weight attribute, computing lengths when unspecified.

    This helper function determines which edge attribute to use for network
    distance calculations. If a preferred attribute is specified, it validates
    that all edges have non-negative numeric values other than NaN. Positive
    infinity is allowed to represent an impassable edge.
    Otherwise, it computes edge lengths automatically from geometries or node
    positions.

    Parameters
    ----------
    graph : networkx.Graph
        The network graph containing edges.
    pos : dict[Any, tuple[float, float]]
        Mapping from node IDs to (x, y) coordinate tuples.
    preferred_attr : str or None
        Preferred edge attribute name to use as weight. If None, lengths
        are computed automatically.
    geometry_column : hashable or None
        Name of the network's active geometry column, if present.

    Returns
    -------
    str
        Name of the edge attribute to use for network weights.

    Raises
    ------
    ValueError
        If preferred_attr is specified but some edges are missing this
        attribute or its values are non-numeric, negative, or NaN.
    """
    if preferred_attr:
        _validate_preferred_network_weight(graph, preferred_attr)
        return preferred_attr

    for u, v, data in graph.edges(data=True):
        existing = data.get(AUTO_NETWORK_LENGTH_ATTR)
        if isinstance(existing, _REAL_NUMBER_TYPES):
            continue
        geom = data.get(geometry_column)
        if geom is not None and hasattr(geom, "length"):
            candidate = float(getattr(geom, "length", 0.0))
        elif u in pos and v in pos:
            ux, uy = pos[u]
            vx, vy = pos[v]
            candidate = math.hypot(vx - ux, vy - uy)
        else:
            candidate = 0.0
        data[AUTO_NETWORK_LENGTH_ATTR] = candidate

    return AUTO_NETWORK_LENGTH_ATTR


# Shortest-path searches shared by the network distance metric.
# Unbounded searches from many origins reuse one sparse matrix; NetworkX remains
# the reference for distances and for the paths chosen among equal-length routes.


def _first_predecessor_path(
    source: Hashable, target: Hashable, predecessors: dict[Any, list[Any]]
) -> list[Any] | None:
    """
    Return the path selected by the first NetworkX predecessors.

    The first predecessor of each node is the one that reached it at its final
    distance, which is the path NetworkX builds from strict improvements.

    Parameters
    ----------
    source : hashable
        Search origin.
    target : hashable
        Search destination.
    predecessors : dict
        Predecessor lists from :func:`networkx.dijkstra_predecessor_and_distance`.

    Returns
    -------
    list or None
        Nodes from source to target, or None for an unreached target.
    """
    if target not in predecessors:
        return None
    path = [target]
    while path[-1] != source:
        path.append(predecessors[path[-1]][0])
    path.reverse()
    return path


class NetworkXSearch:
    """
    Single-origin search computed by NetworkX.

    The search retains the predecessor lists and lengths of one Dijkstra
    traversal so that distances and paths share the same traversal.

    Parameters
    ----------
    graph : networkx.Graph
        Network to search.
    source : hashable
        Search origin.
    weight : str
        Edge weight attribute.
    cutoff : float, optional
        Maximum explored distance; nodes at the cutoff are included.
    """

    def __init__(
        self, graph: nx.Graph, source: Hashable, weight: str, cutoff: float | None
    ) -> None:
        """
        Run one Dijkstra traversal and retain its predecessor tree.

        Nodes beyond ``cutoff`` are not reached and have no predecessors.

        Parameters
        ----------
        graph : networkx.Graph
            Network to search.
        source : hashable
            Search origin.
        weight : str
            Edge weight attribute.
        cutoff : float, optional
            Maximum explored distance; nodes at the cutoff are included.
        """
        self.source = source
        self.predecessors, self.lengths = nx.dijkstra_predecessor_and_distance(
            graph, source, cutoff=cutoff, weight=weight
        )

    def distances(self, targets: Sequence[Hashable]) -> npt.NDArray[np.float64]:
        """
        Return distances to targets, with ``inf`` for unreached nodes.

        Targets keep their order, and repeated targets repeat their distance.

        Parameters
        ----------
        targets : sequence of hashable
            Destination nodes.

        Returns
        -------
        numpy.ndarray
            Distance for each target in order.
        """
        return np.asarray([self.lengths.get(t, np.inf) for t in targets], dtype=float)

    def distance(self, target: Hashable) -> float:
        """
        Return the distance to one target.

        Targets outside the search, including those beyond its cutoff, are
        reported as unreached.

        Parameters
        ----------
        target : hashable
            Destination node.

        Returns
        -------
        float
            Shortest-path length, or ``inf`` when unreached.
        """
        length: float = self.lengths.get(target, math.inf)
        return length

    def paths(self, targets: Sequence[Hashable]) -> list[list[Any] | None]:
        """
        Return the first-predecessor path to each target.

        Paths start at the search origin and end at the target.

        Parameters
        ----------
        targets : sequence of hashable
            Destination nodes.

        Returns
        -------
        list
            Node path, or None for an unreached target, for each target.
        """
        return [_first_predecessor_path(self.source, t, self.predecessors) for t in targets]


class SparseNetwork:
    """
    Directed CSR adjacency built once from a NetworkX graph.

    Undirected edges are stored in both directions. Parallel edges keep their
    minimum weight, as NetworkX does when it searches a multigraph. Edges with
    infinite weight are omitted. Explicit zero weights remain edges.

    Parameters
    ----------
    graph : networkx.Graph
        Source network, which may be directed or a multigraph.
    weight : str
        Edge weight attribute; missing values count as 1, as in NetworkX.
    nodes : list
        Node order of the matrix.
    matrix : scipy.sparse.csr_matrix
        Weighted adjacency from row to column.
    has_infinite : bool
        Whether infinite-weight edges were omitted.
    integral : bool
        Whether every weight is an integer, so finite distances are integers.
    """

    def __init__(
        self,
        graph: nx.Graph,
        weight: str,
        nodes: list[Any],
        matrix: sparse.csr_matrix,
        has_infinite: bool,
        integral: bool,
    ) -> None:
        """
        Store the converted network and its node order.

        Use :meth:`from_graph` to build the matrix from a NetworkX graph.

        Parameters
        ----------
        graph : networkx.Graph
            Source network, retained for NetworkX path decisions.
        weight : str
            Edge weight attribute.
        nodes : list
            Node order of the matrix.
        matrix : scipy.sparse.csr_matrix
            Weighted adjacency from row to column.
        has_infinite : bool
            Whether infinite-weight edges were omitted.
        integral : bool
            Whether every weight is an integer, so finite distances are integers.
        """
        self.graph = graph
        self.weight = weight
        self.nodes = nodes
        self.index = {node: i for i, node in enumerate(nodes)}
        self.matrix = matrix
        self.has_infinite = has_infinite
        self.integral = integral
        self._incoming: tuple[list[int], list[int], list[float]] | None = None

    @classmethod
    def from_graph(cls, graph: nx.Graph, weight: str) -> SparseNetwork | None:
        """
        Convert a NetworkX graph, or return None if NetworkX must be kept.

        Weights must be all floats or all integers. NetworkX adds them with the
        same rounding as the sparse search and returns floats or integers in the
        same way; mixed or other numeric types keep NetworkX.

        Parameters
        ----------
        graph : networkx.Graph
            Network with non-negative weights.
        weight : str
            Edge weight attribute.

        Returns
        -------
        SparseNetwork or None
            Converted network, or None when the weights cannot be converted exactly.
        """
        nodes = list(graph)
        index = {node: i for i, node in enumerate(nodes)}
        rows: list[int] = []
        cols: list[int] = []
        weights: list[float] = []
        integers = 0
        exact_integer_limit = (2**53) // max(1, len(nodes) - 1)
        for u, v, value in graph.edges(data=weight, default=1):
            if isinstance(value, (int, np.integer)):
                if int(value) > exact_integer_limit:
                    return None
                integers += 1
            # numpy.float64 subclasses float; other numpy floats do not.
            elif not isinstance(value, float):
                return None
            rows.append(index[u])
            cols.append(index[v])
            weights.append(float(value))
        if 0 < integers < len(weights):
            return None
        row = np.asarray(rows, dtype=np.int64)
        col = np.asarray(cols, dtype=np.int64)
        data = np.asarray(weights, dtype=np.float64)
        if not graph.is_directed():
            row, col = np.concatenate([row, col]), np.concatenate([col, row])
            data = np.concatenate([data, data])
        if np.any(np.isnan(data)):
            return None
        finite = data < np.inf
        has_infinite = not bool(finite.all())
        row, col, data = row[finite], col[finite], data[finite]
        matrix = adjacency(row, col, data, len(nodes))
        return cls(graph, weight, nodes, matrix, has_infinite, integers > 0)

    def searches(
        self,
        sources: Sequence[Hashable],
        targets: Sequence[Hashable],
        cutoff: float | None = None,
    ) -> Iterator[tuple[SparseSearch, npt.NDArray[np.float64]]]:
        """
        Yield searches and target distances in source order.

        Sources are processed in batches so that temporary distance and
        predecessor arrays stay bounded.

        Parameters
        ----------
        sources : sequence of hashable
            Search origins; repeated origins are searched again.
        targets : sequence of hashable
            Destination nodes whose distances are returned for each origin.
        cutoff : float, optional
            Maximum explored distance; nodes at the cutoff are included.

        Yields
        ------
        tuple[SparseSearch, numpy.ndarray]
            Search for one origin and its distances to ``targets``.
        """
        source_index = np.asarray([self.index[s] for s in sources], dtype=np.int64)
        target_index = np.asarray([self.index[t] for t in targets], dtype=np.int64)
        limit = np.inf if cutoff is None else cutoff
        for batch, distances, predecessors in distance_batches(
            self.matrix, source_index, limit, paths=True
        ):
            assert predecessors is not None
            for offset, position in enumerate(range(batch.start, batch.stop)):
                search = SparseSearch(
                    self, sources[position], distances[offset], predecessors[offset], cutoff
                )
                yield search, distances[offset][target_index]

    def incoming(self) -> tuple[list[int], list[int], list[float]]:
        """
        Return incoming adjacency lists for predecessor checks.

        The lists are built on first use and reused by every search.

        Returns
        -------
        tuple[list[int], list[int], list[float]]
            CSR pointer, source node positions and weights by target node.
        """
        if self._incoming is None:
            reverse = self.matrix.transpose().tocsr()
            self._incoming = (
                reverse.indptr.tolist(),
                reverse.indices.tolist(),
                reverse.data.tolist(),
            )
        return self._incoming


class SparseSearch:
    """
    Single-origin search from a sparse batch, with NetworkX path parity.

    NetworkX keeps the first predecessor that reaches each node at its final
    distance. With non-negative weights, that is the settled predecessor with the
    smallest distance. When several predecessors share that distance, the choice
    depends on traversal order, so those paths are recomputed by NetworkX with
    the furthest affected target as the cutoff.

    Parameters
    ----------
    network : SparseNetwork
        Network that produced the search.
    source : hashable
        Search origin.
    distances : numpy.ndarray
        Distances from the origin to every network node.
    predecessors : numpy.ndarray
        SciPy predecessor positions for every network node.
    cutoff : float, optional
        Maximum distance explored by the search.
    """

    def __init__(
        self,
        network: SparseNetwork,
        source: Hashable,
        distances: npt.NDArray[np.float64],
        predecessors: npt.NDArray[np.int32],
        cutoff: float | None = None,
    ) -> None:
        """
        Retain one row of a batched search.

        The row arrays are views into the batch that produced them.

        Parameters
        ----------
        network : SparseNetwork
            Network that produced the search.
        source : hashable
            Search origin.
        distances : numpy.ndarray
            Distances from the origin to every network node.
        predecessors : numpy.ndarray
            SciPy predecessor positions for every network node.
        cutoff : float, optional
            Maximum distance explored by the search.
        """
        self.network = network
        self.source = source
        self.cutoff = cutoff
        self._distances = distances
        self._predecessors = predecessors
        self._source_index = network.index[source]
        self._unique: set[int] = set()
        self._fallback: tuple[float, dict[Any, list[Any]]] | None = None

    def distance(self, target: Hashable) -> float:
        """
        Return the distance to one target.

        Targets outside the search, including those beyond its cutoff, are
        reported as unreached.

        Parameters
        ----------
        target : hashable
            Destination node.

        Returns
        -------
        float
            Shortest-path length, or ``inf`` when unreached. Finite lengths on
            integer-weighted networks are integers, as in NetworkX.
        """
        length = float(self._distances[self.network.index[target]])
        if self.network.integral and length < math.inf:
            return int(length)
        return length

    def paths(self, targets: Sequence[Hashable]) -> list[list[Any] | None]:
        """
        Return the path NetworkX would select to each target.

        Targets with tied predecessors share one bounded NetworkX search.

        Parameters
        ----------
        targets : sequence of hashable
            Destination nodes.

        Returns
        -------
        list
            Node path, or None for an unreached target, for each target.
        """
        paths: list[list[Any] | None] = []
        pending: list[int] = []
        for position, target in enumerate(targets):
            path = self._sparse_path(self.network.index[target])
            if path is False:
                pending.append(position)
                paths.append(None)
            else:
                paths.append(path)
        if pending:
            bound = max(self.distance(targets[p]) for p in pending)
            predecessors = self._networkx_predecessors(bound)
            for position in pending:
                paths[position] = _first_predecessor_path(
                    self.source, targets[position], predecessors
                )
        return paths

    def _sparse_path(self, target: int) -> list[Any] | Literal[False] | None:
        """
        Follow SciPy predecessors when they match the NetworkX choice.

        Each node on the path must have exactly one incoming edge that reaches
        it at its final distance from a node no further than the SciPy
        predecessor.

        Parameters
        ----------
        target : int
            Destination node position.

        Returns
        -------
        list, None or bool
            Node path, None for an unreachable target, or False when NetworkX
            must decide the path.
        """
        distances = self._distances
        if distances[target] == np.inf:
            # Infinite-weight edges are omitted here but traversed by NetworkX.
            return False if self.network.has_infinite else None
        pointer, sources, weights = self.network.incoming()
        path = [target]
        node = target
        while node != self._source_index:
            previous = int(self._predecessors[node])
            if node not in self._unique:
                bound = distances[previous]
                reached = distances[node]
                tied = 0
                for j in range(pointer[node], pointer[node + 1]):
                    other = sources[j]
                    if (
                        other != node
                        and distances[other] <= bound
                        and distances[other] + weights[j] == reached
                    ):
                        tied += 1
                if tied != 1:
                    return False
                self._unique.add(node)
            path.append(previous)
            node = previous
        nodes = self.network.nodes
        return [nodes[i] for i in reversed(path)]

    def _networkx_predecessors(self, bound: float) -> dict[Any, list[Any]]:
        """
        Return NetworkX predecessors for nodes within ``bound``.

        A cutoff leaves the predecessor order of nodes within it unchanged.

        Parameters
        ----------
        bound : float
            Largest distance whose path is required.

        Returns
        -------
        dict
            NetworkX predecessor lists.
        """
        if self._fallback is None or self._fallback[0] < bound:
            cutoff = self.cutoff if bound == np.inf else bound
            predecessors, _ = nx.dijkstra_predecessor_and_distance(
                self.network.graph, self.source, cutoff=cutoff, weight=self.network.weight
            )
            self._fallback = (bound, predecessors)
        return self._fallback[1]


class DistanceMetric:
    """
    Encapsulate distance-metric normalisation and distance-matrix creation.

    Instances provide a unified interface that hides the implementation detail
    behind Euclidean, Manhattan, or network-based measurements. The class
    normalizes metric names, validates that required resources (such as a
    network GeoDataFrame) are available when needed, and provides methods
    for computing distance matrices as well as sparse per-source network
    distance rows that avoid materialising a dense matrix.

    Parameters
    ----------
    metric : str
        Raw metric name (``euclidean``, ``manhattan``, or ``network``).
    network_gdf : geopandas.GeoDataFrame, optional
        Auxiliary network edges required when ``metric`` equals ``network``.
    network_weight : str, optional
        Edge attribute present in ``network_gdf`` to use as the shortest-path weight.
        Defaults to automatically computed geometry lengths when omitted.
    """

    def __init__(
        self,
        metric: str,
        network_gdf: gpd.GeoDataFrame | None = None,
        network_weight: str | None = None,
    ) -> None:
        """
        Initialize the distance metric configuration.

        Normalizes the metric name and validates that any required resources
        (such as a network GeoDataFrame) are provided.

        Parameters
        ----------
        metric : str
            Raw metric name (``euclidean``, ``manhattan``, or ``network``).
        network_gdf : geopandas.GeoDataFrame, optional
            Auxiliary network edges required when ``metric`` equals ``network``.
        network_weight : str, optional
            Edge attribute inside ``network_gdf`` that supplies weights for network
            distances. When omitted, lengths are derived from edge geometries.
        """
        self.name = self._normalize_metric(metric)
        if self.name not in {"euclidean", "manhattan", "network"}:
            msg = f"Unknown distance metric: {metric}"
            raise ValueError(msg)
        self.network_gdf = network_gdf
        self.network_weight = network_weight
        self._network_cache: (
            tuple[
                nx.Graph,
                dict[Any, tuple[float, float]],
                npt.NDArray[np.floating],
                list[Any],
                str,
            ]
            | None
        ) = None
        self._net_kdtree: cKDTree | None = None
        self._network_geometry_column: Hashable | None = None
        self._network_edge_coordinates: dict[EdgePair, npt.NDArray[np.float64]] = {}
        self._sparse_network: tuple[SparseNetwork | None] | None = None
        self._active_search: NetworkXSearch | SparseSearch | None = None
        self._selected_paths: dict[tuple[Any, Any], tuple[float, LineString | None]] = {}

    def validate(self, crs: object) -> None:
        """
        Validate metric requirements against a CRS.

        The check guarantees that network-based distances only operate when a
        compatible network GeoDataFrame and matching CRS are present.

        Parameters
        ----------
        crs : object
            The Coordinate Reference System to validate against.

        Raises
        ------
        ValueError
            If the metric is 'network' and the CRS does not match the network's CRS.
        """
        if self.name == "network":
            if self.network_gdf is None:
                msg = "network_gdf is required for network distance metric"
                raise ValueError(msg)
            if crs and self.network_gdf.crs != crs:
                msg = f"CRS mismatch between inputs and network: {crs} != {self.network_gdf.crs}"
                raise ValueError(msg)

    def matrix(self, coords: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """
        Compute a distance matrix that matches the configured metric.

        This method dispatches to the appropriate helper and therefore hides
        metric-specific implementation details from callers.

        Parameters
        ----------
        coords : npt.NDArray[np.floating]
            Array of coordinates.

        Returns
        -------
        npt.NDArray[np.floating]
            Distance matrix.

        Raises
        ------
        ValueError
            If the metric is unknown.
        """
        if self.name == "manhattan":
            return self._manhattan_dm(coords)
        if self.name == "network":
            return self._network_dm(coords)
        return self._euclidean_dm(coords)

    def _get_network_support(
        self,
    ) -> tuple[nx.Graph, dict[Any, tuple[float, float]], npt.NDArray[np.floating], list[Any], str]:
        """
        Return cached NetworkX graph plus positional helpers.

        This method builds and caches the network support infrastructure needed
        for network-based distance calculations. It converts the network GeoDataFrame
        to a NetworkX graph, extracts node positions, and resolves the weight attribute
        to use for shortest path calculations.

        Returns
        -------
        tuple[networkx.Graph, dict[Any, tuple[float, float]], numpy.ndarray, list[Any], str]
            A 5-tuple containing:
            - NetworkX graph representation of the network
            - Dictionary mapping node IDs to (x, y) positions
            - NumPy array of network node coordinates
            - List of network node IDs
            - str Weight attribute name for shortest path calculations

        Raises
        ------
        ValueError
            If network_gdf is None or if the network lacks valid node positions.
        """
        if self.network_gdf is None:
            msg = "network_gdf is required for network distance metric"
            raise ValueError(msg)

        if self._network_cache is None:
            net_nx = gdf_to_nx(edges=self.network_gdf)
            pos = nx.get_node_attributes(net_nx, "pos")
            if not pos:
                msg = "network_gdf must include geometries with valid node positions"
                raise ValueError(msg)
            self._network_geometry_column = self.network_gdf.active_geometry_name
            weight_attr = _resolve_network_weight_attribute(
                net_nx, pos, self.network_weight, self._network_geometry_column
            )
            net_coords = np.asarray(list(pos.values()), dtype=float)
            net_ids = list(pos.keys())
            self._network_cache = (net_nx, pos, net_coords, net_ids, weight_attr)

        return self._network_cache

    def _snap_to_network(self, coords: npt.NDArray[np.floating]) -> list[Any]:
        """
        Map sample coordinates to their nearest network node IDs.

        The lookup is served by a cached k-d tree over the network node
        coordinates so that repeated snapping queries stay cheap.

        Parameters
        ----------
        coords : npt.NDArray[np.floating]
            Array of (x, y) coordinates to snap onto the network.

        Returns
        -------
        list[Any]
            Nearest network node ID for each input coordinate, in order.
        """
        _net_nx, _pos, net_coords, net_ids, _weight_attr = self._get_network_support()
        if self._net_kdtree is None:
            self._net_kdtree = cKDTree(net_coords)
        _, idx = self._net_kdtree.query(coords)
        return [net_ids[int(i)] for i in np.atleast_1d(idx)]

    def _iter_network_rows(
        self,
        src_coords: npt.NDArray[np.floating],
        dst_coords: npt.NDArray[np.floating] | None = None,
        *,
        cutoff: float | None = None,
    ) -> Iterator[tuple[list[int], npt.NDArray[np.floating]]]:
        """
        Yield per-source network distance rows without a dense matrix.

        Sources sharing the same snapped network node are grouped so that a
        single Dijkstra traversal serves all of them. Unbounded traversals are
        computed in bounded batches on a cached sparse matrix.

        Parameters
        ----------
        src_coords : npt.NDArray[np.floating]
            Coordinates of the source points.
        dst_coords : npt.NDArray[np.floating], optional
            Coordinates of the destination points. When omitted, the source
            points also act as destinations.
        cutoff : float, optional
            Maximum shortest-path length explored by each Dijkstra traversal.
            Destinations beyond the cutoff receive ``numpy.inf``.

        Yields
        ------
        tuple[list[int], npt.NDArray[np.floating]]
            Pair of source row indices sharing one snapped node and the array
            of network distances from that node to every destination.
        """
        src_nearest = self._snap_to_network(src_coords)
        dst_nearest = src_nearest if dst_coords is None else self._snap_to_network(dst_coords)

        groups: dict[Any, list[int]] = {}
        for i, node in enumerate(src_nearest):
            groups.setdefault(node, []).append(i)

        searches = self._network_searches(list(groups), dst_nearest, cutoff)
        for (search, row), indices in zip(searches, groups.values(), strict=True):
            self._active_search = search
            yield indices, row
            self._active_search = None

    def _network_searches(
        self, sources: list[Any], targets: list[Any], cutoff: float | None
    ) -> Iterator[tuple[NetworkXSearch | SparseSearch, npt.NDArray[np.floating]]]:
        """
        Yield one shortest-path search per source node in order.

        Searches from several origins share a cached sparse matrix. The cutoff
        applies to each traversal in the batch.

        Parameters
        ----------
        sources : list
            Network source nodes; repeated nodes are searched again.
        targets : list
            Network nodes whose distances are returned for each source.
        cutoff : float, optional
            Maximum explored distance. Targets beyond it receive ``numpy.inf``.

        Yields
        ------
        tuple
            Search for one source and its distances to ``targets``.
        """
        graph, _pos, _coords, _ids, weight = self._get_network_support()
        # Conversion costs about one unbounded NetworkX search, so a single
        # origin is searched directly unless a matrix already exists.
        if len(sources) > 1 or self._sparse_network is not None:
            if self._sparse_network is None:
                self._sparse_network = (SparseNetwork.from_graph(graph, weight),)
            network = self._sparse_network[0]
            if network is not None:
                yield from network.searches(sources, targets, cutoff)
                return
        for source in sources:
            search = NetworkXSearch(graph, source, weight, cutoff)
            yield search, search.distances(targets)

    def _remember_targets(self, coords: npt.NDArray[np.floating]) -> None:
        """
        Retain geometries only for selected network destinations.

        Materialise selected paths while the current predecessor tree is available, then allow the traversal to be released.

        Parameters
        ----------
        coords : numpy.ndarray
            Selected destination coordinates.
        """
        search = self._active_search
        assert search is not None
        source = search.source
        missing = [
            target
            for target in dict.fromkeys(self._snap_to_network(coords))
            if (source, target) not in self._selected_paths
        ]
        for target, path in zip(missing, search.paths(missing), strict=True):
            self._selected_paths[source, target] = (
                search.distance(target),
                self._path_geometry(path),
            )

    def _path_geometry(self, path: list[Any] | None) -> LineString | None:
        """
        Build the geometry of one shortest network path.

        Paths follow the first NetworkX predecessor of each node, which is the
        path chosen by strict distance improvements.
        Retain intermediate vertices in traversal order and reuse the coordinate
        arrays of roads shared by multiple paths.

        Parameters
        ----------
        path : list or None
            Network nodes from the snapped source to the snapped destination.

        Returns
        -------
        LineString or None
            Network geometry, or None for a missing or zero-edge path.
        """
        if path is None or len(path) < 2:
            return None
        graph, positions, _coords, _ids, _weight = self._get_network_support()
        coordinates = [np.asarray([positions[path[0]]], dtype=np.float64)]
        for u, v in pairwise(path):
            edge = (u, v)
            if edge not in self._network_edge_coordinates:
                geometry = graph[u][v].get(self._network_geometry_column)
                start, end = positions[u], positions[v]
                if isinstance(geometry, LineString) and not geometry.is_empty:
                    vertices = get_coordinates(geometry)
                    if tuple(vertices[0]) == end and tuple(vertices[-1]) == start:
                        vertices = vertices[::-1]
                    if tuple(vertices[0]) != start or tuple(vertices[-1]) != end:
                        vertices = np.asarray([start, end], dtype=np.float64)
                else:
                    vertices = np.asarray([start, end], dtype=np.float64)
                # Cache both directions as views, skipping the joint already in the path.
                self._network_edge_coordinates[edge] = vertices[1:]
                self._network_edge_coordinates[(v, u)] = vertices[-2::-1]
            coordinates.append(self._network_edge_coordinates[edge])
        return LineString(np.concatenate(coordinates))

    @staticmethod
    def _normalize_metric(metric: object) -> str:
        """
        Normalize a user-provided distance metric label.

        The helper accepts loosely typed inputs and falls back to the default
        Euclidean metric whenever the argument is not a non-empty string.

        Parameters
        ----------
        metric : object
            Raw metric identifier supplied by the caller.

        Returns
        -------
        str
            Lower-case metric name compatible with :class:`DistanceMetric`.
        """
        if not isinstance(metric, str) or not metric:
            return "euclidean"
        return metric.lower()

    @staticmethod
    def _euclidean_dm(coords: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """
        Compute a dense pairwise Euclidean distance matrix.

        This routine is a thin wrapper around :func:`scipy.spatial.distance.pdist`
        that guarantees a NumPy matrix suitable for subsequent graph construction.

        Parameters
        ----------
        coords : numpy.typing.NDArray[np.floating]
            Array of point coordinates shaped as (n_samples, 2).

        Returns
        -------
        numpy.typing.NDArray[np.floating]
            Symmetric matrix of Euclidean distances.
        """
        return cast("npt.NDArray[np.floating]", sdist.squareform(sdist.pdist(coords)))

    @staticmethod
    def _manhattan_dm(coords: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """
        Compute a dense pairwise Manhattan (city-block) distance matrix.

        The resulting matrix matches the shape of the Euclidean counterpart but
        uses the L1 norm, which is often preferred in rectilinear grids.

        Parameters
        ----------
        coords : numpy.typing.NDArray[np.floating]
            Array of point coordinates shaped as (n_samples, 2).

        Returns
        -------
        numpy.typing.NDArray[np.floating]
            Symmetric matrix of Manhattan distances.
        """
        return cast(
            "npt.NDArray[np.floating]", sdist.squareform(sdist.pdist(coords, metric="cityblock"))
        )

    def _network_dm(self, coords: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """
        Compute a network-based distance matrix using shortest paths.

        The routine projects sample points onto the auxiliary network, runs a
        Dijkstra traversal between nearest nodes, and backfills the distances.

        Parameters
        ----------
        coords : npt.NDArray[np.floating]
            Array of coordinates.

        Returns
        -------
        npt.NDArray[np.floating]
            Network distance matrix.
        """
        net_nx, _pos, _net_coords, _net_ids, weight_attr = self._get_network_support()

        # Map sample points to nearest network nodes
        nearest = self._snap_to_network(coords)

        # Pre-allocate distance matrix
        n = len(coords)
        dm: npt.NDArray[np.floating] = np.full((n, n), np.inf)
        np.fill_diagonal(dm, 0)

        # Calculate all-pairs shortest paths
        use_weight = weight_attr

        for i in range(n):
            lengths = nx.single_source_dijkstra_path_length(net_nx, nearest[i], weight=use_weight)
            for j in range(i + 1, n):
                dist = lengths.get(nearest[j], np.inf)
                dm[i, j] = dm[j, i] = dist
        return dm


class GraphBuilder:
    """
    Helper that consolidates GeoDataFrame data into NetworkX graphs.

    The builder centralises node preparation, distance computation, and edge
    enrichment so that the public APIs can focus on graph semantics.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame containing nodes.
    metric : DistanceMetric
        Distance metric used for weights and validation.
    directed : bool, default False
        Whether the resulting graph should be directed.
    """

    def __init__(
        self, gdf: gpd.GeoDataFrame, metric: DistanceMetric, directed: bool = False
    ) -> None:
        """
        Initialize the GraphBuilder with the core graph context.

        The object stores references to the source GeoDataFrame, preferred
        metric, and graph directionality so repeated operations remain cheap.

        Parameters
        ----------
        gdf : geopandas.GeoDataFrame
            GeoDataFrame containing nodes.
        metric : DistanceMetric
            Distance metric to use.
        directed : bool, default False
            Whether the graph is directed.
        """
        self.gdf = gdf
        self.metric = metric
        self.directed = directed
        self.G = nx.DiGraph() if directed else nx.Graph()
        self.coords: npt.NDArray[np.floating] | None = None
        self.node_ids: list[Any] | None = None
        self.dm: npt.NDArray[np.floating] | None = None
        self.network_cutoff: float | None = None

    def prepare_nodes(self, geometry: gpd.GeoSeries | None = None) -> None:
        """
        Add nodes from GeoDataFrame to the graph.

        This method extracts coordinates and attributes from the GeoDataFrame
        and adds them to the NetworkX graph.

        Parameters
        ----------
        geometry : geopandas.GeoSeries, optional
            Optional point geometries to override centroid-derived positions.
        """
        validated_nodes, _, _ = validate_gdf(nodes_gdf=self.gdf)
        self.gdf = cast("gpd.GeoDataFrame", validated_nodes)
        geom = geometry.loc[self.gdf.index] if geometry is not None else self.gdf.geometry
        centroids = geom.centroid
        self.coords = np.column_stack([centroids.x, centroids.y])
        self.node_ids = list(self.gdf.index)

        # Bulk-add nodes
        attrs_list = frame_records(self.gdf)
        self.G.add_nodes_from(
            (
                node_id,
                {"pos": (float(x), float(y)), **attrs},
            )
            for node_id, attrs, (x, y) in zip(self.node_ids, attrs_list, self.coords, strict=False)
        )
        self.G.graph["crs"] = self.gdf.crs
        self.G.graph["node_geom_cols"] = geometry_column_crs(self.gdf)
        self.G.graph["node_index_names"] = list(self.gdf.index.names)

        # Validate metric against CRS
        self.metric.validate(self.gdf.crs)

    def compute_distance_matrix(self) -> None:
        """
        Compute and cache distance matrix.

        This method computes the pairwise distance matrix between all nodes
        using the configured distance metric.
        """
        assert self.coords is not None

        self.dm = self.metric.matrix(self.coords)

    def add_edges(self, edges: list[EdgePair] | set[EdgePair]) -> None:
        """
        Add edges with weights and geometries.

        Any missing node preparation work is completed automatically so that
        callers can provide lightweight edge tuples without additional context.

        Parameters
        ----------
        edges : list[EdgePair] | set[EdgePair]
            Collection of edges to add, where each edge is a tuple of (u, v).
        """
        if not edges:
            return

        edge_list = list(edges)
        self.G.add_edges_from(edge_list)

        assert self.coords is not None
        assert self.node_ids is not None

        weights, geoms = self._compute_edge_data(edge_list)
        # Preserve first insertion order and last value for repeated oriented
        # pairs, as the previous attribute dictionaries did.
        attributes = dict(zip(edge_list, zip(weights, geoms, strict=True), strict=True))
        for (u, v), (weight, geometry) in attributes.items():
            self.G[u][v].update(weight=weight, geometry=geometry)

    def _compute_edge_data(self, edges: list[EdgePair]) -> tuple[list[float], list[LineString]]:
        """
        Compute weights and geometries for edges.

        The method inspects the active distance metric to derive both scalar
        weights and representative geometries for each candidate edge.

        Parameters
        ----------
        edges : list[EdgePair]
            List of edges to compute data for.

        Returns
        -------
        tuple[list[float], list[LineString]]
            Tuple containing lists of weights and geometries.
        """
        assert self.node_ids is not None
        assert self.coords is not None

        idx_map = {n: i for i, n in enumerate(self.node_ids)}
        u_indices = [idx_map[u] for u, v in edges]
        v_indices = [idx_map[v] for u, v in edges]
        p1 = self.coords[u_indices]
        p2 = self.coords[v_indices]

        weights: list[float] = []
        geoms: list[LineString] = []

        if self.metric.name == "network":
            return self._compute_network_edge_data(edges, idx_map)

        if self.metric.name == "manhattan":
            for i in range(len(edges)):
                w = abs(p1[i][0] - p2[i][0]) + abs(p1[i][1] - p2[i][1])
                weights.append(w)
                geoms.append(
                    LineString([(p1[i][0], p1[i][1]), (p2[i][0], p1[i][1]), (p2[i][0], p2[i][1])])
                )
        else:  # Euclidean
            if self.dm is not None:
                for u, v in edges:
                    weights.append(self.dm[idx_map[u], idx_map[v]])
            else:
                d = np.hypot(p1[:, 0] - p2[:, 0], p1[:, 1] - p2[:, 1])
                weights = d.tolist()
            geoms = [LineString([pt1, pt2]) for pt1, pt2 in zip(p1, p2, strict=False)]

        return weights, geoms

    def _compute_network_edge_data(
        self, edges: list[EdgePair], idx_map: dict[Any, int]
    ) -> tuple[list[float], list[LineString]]:
        """
        Compute weights and geometries for network edges.

        When network distances are enabled, each graph edge must follow the
        auxiliary network, so we map sample points to their closest network
        nodes and trace the shortest paths.

        Parameters
        ----------
        edges : list[EdgePair]
            List of edges to compute data for.
        idx_map : dict[Any, int]
            Mapping from node ID to index in coords array.

        Returns
        -------
        tuple[list[float], list[LineString]]
            Tuple containing lists of weights and geometries.
        """
        assert self.metric.network_gdf is not None
        assert self.coords is not None
        assert self.node_ids is not None

        snapped = self.metric._snap_to_network(self.coords)
        nearest = {self.node_ids[i]: s for i, s in enumerate(snapped)}
        selected = self.metric._selected_paths

        # Group edges by snapped source node so co-located sources share a Dijkstra
        edges_by_src_nn: dict[Any, list[int]] = {}
        for i, (u, _v) in enumerate(edges):
            edges_by_src_nn.setdefault(nearest[u], []).append(i)

        weights = [0.0] * len(edges)
        geoms = [LineString()] * len(edges)

        # Search only from sources with at least one path not selected earlier.
        paths: dict[EdgePair, tuple[float, LineString | None]] = {}
        sources = [
            src_nn
            for src_nn, indices in edges_by_src_nn.items()
            if any((src_nn, nearest[edges[i][1]]) not in selected for i in indices)
        ]
        searches = self.metric._network_searches(sources, [], self.network_cutoff)
        for search, _row in searches:
            src_nn = search.source
            targets = list(
                dict.fromkeys(
                    nearest[edges[i][1]]
                    for i in edges_by_src_nn[src_nn]
                    if (src_nn, nearest[edges[i][1]]) not in selected
                )
            )
            for dst_nn, path in zip(targets, search.paths(targets), strict=True):
                paths[src_nn, dst_nn] = (
                    search.distance(dst_nn),
                    self.metric._path_geometry(path),
                )

        for src_nn, indices in edges_by_src_nn.items():
            for i in indices:
                u, v = edges[i]
                dst_nn = nearest[v]
                cached = selected.get((src_nn, dst_nn))
                distance, geometry = cached if cached is not None else paths[src_nn, dst_nn]
                weights[i] = self.dm[idx_map[u], idx_map[v]] if self.dm is not None else distance
                geoms[i] = (
                    geometry
                    if geometry is not None
                    else LineString([self.coords[idx_map[u]], self.coords[idx_map[v]]])
                )

        return weights, geoms

    def to_output(
        self, as_nx: bool, *, duplicate_edges: bool = False
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
        """
        Return graph in requested format.

        Final consumers can request either GeoDataFrame outputs or the raw
        NetworkX object depending on their downstream workflow needs.

        Parameters
        ----------
        as_nx : bool
            If True, return a NetworkX graph. Otherwise, return GeoDataFrames.
        duplicate_edges : bool, default False
            If True, add the reverse (v, u) row of every undirected edge to
            the edges GeoDataFrame. Only valid when ``as_nx`` is False.

        Returns
        -------
        tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph
            The generated graph.
        """
        if as_nx:
            return self.G
        nodes, edges = nx_to_gdf(self.G, nodes=True, edges=True)
        if duplicate_edges:
            edges = symmetrize_edges(edges)
        return nodes, edges


def _validate_duplicate_edges(
    duplicate_edges: bool,
    as_nx: bool,
    target_gdf: gpd.GeoDataFrame | None = None,
) -> None:
    """
    Validate ``duplicate_edges`` against incompatible output options.

    Reciprocal (u, v) / (v, u) rows can only be represented in GeoDataFrame
    output of undirected graphs, so conflicting combinations are rejected
    before any computation happens.

    Parameters
    ----------
    duplicate_edges : bool
        Whether the caller requested reciprocal edge rows.
    as_nx : bool
        Whether the caller requested NetworkX output.
    target_gdf : geopandas.GeoDataFrame, optional
        Target GeoDataFrame triggering the directed graph variant, if any.

    Raises
    ------
    ValueError
        If ``duplicate_edges`` is combined with ``as_nx=True`` or with a
        directed graph variant.
    """
    if not duplicate_edges:
        return
    if as_nx:
        msg = (
            "duplicate_edges=True is not supported with as_nx=True: an "
            "undirected nx.Graph cannot hold reciprocal (u, v) and (v, u) "
            "edges. Use as_nx=False to get a symmetrized edge GeoDataFrame."
        )
        raise ValueError(msg)
    if target_gdf is not None:
        msg = (
            "duplicate_edges=True is not supported with target_gdf: the "
            "resulting graph is directed, so its edges are not symmetrized."
        )
        raise ValueError(msg)


# ============================================================================
# GRAPH GENERATORS
# ============================================================================


def knn_graph(
    gdf: gpd.GeoDataFrame,
    k: int = 5,
    distance_metric: str = "euclidean",
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    *,
    target_gdf: gpd.GeoDataFrame | None = None,
    as_nx: bool | None = None,
    duplicate_edges: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    r"""
    Generate a k-nearest neighbour graph from a GeoDataFrame of points.

    This function constructs a graph where each node is connected to its k nearest neighbors
    based on the specified distance metric. The resulting graph captures local spatial
    relationships and is commonly used in spatial analysis, clustering, and network topology
    studies.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame containing the points (nodes) for the graph. The index of this
        GeoDataFrame will be used as node IDs.
    k : int, default 5
        The number of nearest neighbors to connect to each node. Must be positive and
        less than the total number of nodes.
    distance_metric : str, default "euclidean"
        The distance metric to use for calculating nearest neighbors. Options are:
        - "euclidean": Straight-line distance
        - "manhattan": City-block distance (L1 norm)
        - "network": Shortest path distance along a network
    network_gdf : geopandas.GeoDataFrame, optional
        A GeoDataFrame representing a network (e.g., roads, paths) to use for "network"
        distance calculations. Required if `distance_metric` is "network".
    network_weight : str, optional
        Edge attribute name in `network_gdf` to use as the network distance weight.
        When omitted, weights default to the geometry length of each network edge.
    target_gdf : geopandas.GeoDataFrame, optional
        If provided, creates a directed graph where edges connect nodes from `gdf` to
        their k nearest neighbors in `target_gdf`. If None, creates an undirected graph
        within `gdf` itself.
    as_nx : bool, optional
        If True, returns a NetworkX graph object. Otherwise, returns a tuple of
        GeoDataFrames (nodes, edges). If not explicitly set, defaults to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.
    duplicate_edges : bool, default False
        If True, the edges GeoDataFrame contains both (u, v) and (v, u) rows
        for every undirected edge (roughly doubling the row count), so
        neighbourhood queries on the MultiIndex are complete. Incompatible
        with ``as_nx=True`` and with ``target_gdf`` (directed variant).

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        If `as_nx` is False, returns a tuple of GeoDataFrames:
        - nodes_gdf: GeoDataFrame of nodes with spatial and attribute information
        - edges_gdf: GeoDataFrame of edges with 'weight' and 'geometry' attributes
        If `as_nx` is True, returns a NetworkX graph object with spatial attributes.

    Raises
    ------
    ValueError
        If `distance_metric` is "network" but `network_gdf` is not provided.
        If `k` is greater than or equal to the number of available nodes.
        If `duplicate_edges` is True together with `as_nx=True` or `target_gdf`.
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    _validate_duplicate_edges(duplicate_edges, as_nx, target_gdf)

    # Handle directed variant
    if target_gdf is not None:
        return _directed_graph(
            src_gdf=gdf,
            dst_gdf=target_gdf,
            distance_metric=distance_metric,
            method="knn",
            param=k,
            as_nx=as_nx,
            network_gdf=network_gdf,
            network_weight=network_weight,
        )

    metric = DistanceMetric(distance_metric, network_gdf, network_weight)
    builder = GraphBuilder(gdf, metric)
    builder.prepare_nodes()
    assert builder.coords is not None
    assert builder.node_ids is not None

    if len(builder.coords) <= 1 or k <= 0:
        return builder.to_output(as_nx, duplicate_edges=duplicate_edges)

    if metric.name == "network":
        # Per-source distance rows instead of a dense matrix.
        # Sources snapped to the same network node share one row and are all at distance 0,
        # so a source is not necessarily first in the ordering: drop it by index, not position.
        n = len(builder.coords)
        selections: list[npt.NDArray[np.intp]] = [np.empty(0, dtype=np.intp)] * n
        for indices, row in metric._iter_network_rows(builder.coords):
            nearest = closest_positions(row, k + 1)
            for i in indices:
                neighbours = nearest[nearest != i][:k]
                selections[i] = neighbours[row[neighbours] < np.inf]
                metric._remember_targets(builder.coords[selections[i]])
        edges = [
            (builder.node_ids[i], builder.node_ids[j]) for i in range(n) for j in selections[i]
        ]
    else:
        p_norm = 1 if metric.name == "manhattan" else 2
        n_neigh = min(k + 1, len(builder.coords))
        tree = cKDTree(builder.coords)
        _, idxs = tree.query(builder.coords, k=n_neigh, p=p_norm)
        idxs = idxs.reshape(len(builder.coords), -1)
        # Coincident points are all at distance 0, so a point is not necessarily its own
        # first neighbour: drop it by index, not position.
        edges = [
            (builder.node_ids[i], builder.node_ids[j])
            for i, neigh in enumerate(idxs)
            for j in neigh[neigh != i][:k]
        ]

    builder.add_edges(edges)
    return builder.to_output(as_nx, duplicate_edges=duplicate_edges)


def delaunay_graph(
    gdf: gpd.GeoDataFrame,
    distance_metric: str = "euclidean",
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    *,
    as_nx: bool | None = None,
    duplicate_edges: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    r"""
    Generate a Delaunay triangulation graph from a GeoDataFrame of points.

    This function constructs a graph based on the Delaunay triangulation of the
    input points. Each edge in the graph corresponds to an edge in the Delaunay
    triangulation.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame containing the points (nodes) for the graph. The index of this
        GeoDataFrame will be used as node IDs.
    distance_metric : str, default "euclidean"
        The distance metric to use for calculating edge weights. Options are
        "euclidean", "manhattan", or "network".
    network_gdf : geopandas.GeoDataFrame, optional
        A GeoDataFrame representing a network (e.g., roads) to use for "network"
        distance calculations. Required if `distance_metric` is "network".
    network_weight : str, optional
        Edge attribute name in `network_gdf` used as the path weight when
        `distance_metric` is ``"network"``. Defaults to geometry length.
    as_nx : bool, optional
        If True, returns a NetworkX graph object. Otherwise, returns a tuple of
        GeoDataFrames (nodes, edges). If not explicitly set, defaults to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.
    duplicate_edges : bool, default False
        If True, the edges GeoDataFrame contains both (u, v) and (v, u) rows
        for every undirected edge (roughly doubling the row count), so
        neighbourhood queries on the MultiIndex are complete. Incompatible
        with ``as_nx=True``.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        If `as_nx` is False, returns a tuple of GeoDataFrames:
        - nodes_gdf: GeoDataFrame of nodes with spatial and attribute information
        - edges_gdf: GeoDataFrame of edges with 'weight' and 'geometry' attributes
        If `as_nx` is True, returns a NetworkX graph object with spatial attributes.

    Raises
    ------
    ValueError
        If `distance_metric` is "network" but `network_gdf` is not provided.
        If `duplicate_edges` is True together with `as_nx=True`.

    See Also
    --------
    knn_graph : Generate a k-nearest neighbour graph.
    fixed_radius_graph : Generate a fixed-radius graph.
    waxman_graph : Generate a probabilistic Waxman graph.

    Notes
    -----
    - Node IDs are preserved from the input GeoDataFrame's index.
    - Edge weights represent the distance between connected nodes.
    - Edge geometries are LineStrings connecting the centroids of the nodes.
    - If the input gdf has fewer than 3 points, an empty graph will be returned as Delaunay
      triangulation requires at least 3 non-collinear points.

    References
    ----------
    .. [1] Lee, D. T., & Schachter, B. J. (1980). Two algorithms for constructing a
       Delaunay triangulation. International Journal of Computer & Information Sciences, 9(3),
       219-242. https://doi.org/10.1007/BF00977785
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    _validate_duplicate_edges(duplicate_edges, as_nx)

    metric = DistanceMetric(distance_metric, network_gdf, network_weight)
    builder = GraphBuilder(gdf, metric)
    builder.prepare_nodes()
    assert builder.coords is not None
    assert builder.node_ids is not None

    if len(builder.coords) < 3:
        return builder.to_output(as_nx, duplicate_edges=duplicate_edges)

    builder.add_edges(
        [(builder.node_ids[i], builder.node_ids[j]) for i, j in _delaunay_pairs(builder.coords)]
    )
    return builder.to_output(as_nx, duplicate_edges=duplicate_edges)


def gabriel_graph(
    gdf: gpd.GeoDataFrame,
    distance_metric: str = "euclidean",
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    *,
    as_nx: bool | None = None,
    duplicate_edges: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    r"""
    Generate a Gabriel graph from a GeoDataFrame of points.

    In a Gabriel graph two nodes u and v are connected iff the open disc that has
    $uv$ as its diameter contains no other node of the set, i.e. no third node w
    satisfies $d(u,w)^2 + d(v,w)^2 < d(u,v)^2$.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Input point layer. The GeoDataFrame index is preserved as the node id.
    distance_metric : {"euclidean", "manhattan", "network"}, default "euclidean"
        Metric used for edge weights / geometries (see the other generators).
    network_gdf : geopandas.GeoDataFrame, optional
        Required when `distance_metric='network'`.
    network_weight : str, optional
        Edge attribute in `network_gdf` that supplies weights for network distances.
        Defaults to geometry length when not provided.
    as_nx : bool, optional
        If True return a NetworkX graph, otherwise return two GeoDataFrames (nodes, edges)
        via `nx_to_gdf`. If not explicitly set, defaults to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.
    duplicate_edges : bool, default False
        If True, the edges GeoDataFrame contains both (u, v) and (v, u) rows
        for every undirected edge (roughly doubling the row count), so
        neighbourhood queries on the MultiIndex are complete. Incompatible
        with ``as_nx=True``.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        If `as_nx` is False, returns a tuple of GeoDataFrames:
        - nodes_gdf: GeoDataFrame of nodes with spatial and attribute information
        - edges_gdf: GeoDataFrame of edges with 'weight' and 'geometry' attributes
        If `as_nx` is True, returns a NetworkX graph object with spatial attributes.

    Raises
    ------
    ValueError
        If `duplicate_edges` is True together with `as_nx=True`.

    Notes
    -----
    - The Gabriel graph is a sub-graph of the Delaunay triangulation; therefore the
      implementation first builds the Delaunay edges then filters them according to the
      disc-emptiness predicate, achieving an overall $O(n \\log n + mk)$
      complexity (m = Delaunay edges, k = average neighbours tested per edge).
    - When the input layer has exactly two points, the unique edge is returned.
    - If the layer has fewer than two points, an empty graph is produced.

    References
    ----------
    .. [1] Gabriel, K. R., & Sokal, R. R. (1969). A new statistical approach to geographic
       variation analysis. Systematic zoology, 18(3), 259-278.
       https://doi.org/10.2307/2412323
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    _validate_duplicate_edges(duplicate_edges, as_nx)

    metric = DistanceMetric(distance_metric, network_gdf, network_weight)
    builder = GraphBuilder(gdf, metric)
    builder.prepare_nodes()
    assert builder.coords is not None
    assert builder.node_ids is not None

    n_points = len(builder.coords)
    if n_points < 2:
        return builder.to_output(as_nx, duplicate_edges=duplicate_edges)

    # Candidate edges
    delaunay_edges = [(0, 1)] if n_points == 2 else _delaunay_pairs(builder.coords)

    # Gabriel filtering
    kept_edges = []
    coords = builder.coords
    tree = cKDTree(coords)

    for i, j in delaunay_edges:
        candidates = _nearby_edge_points(tree, coords, i, j)
        dots = np.einsum("ij,ij->i", coords[i] - candidates, coords[j] - candidates)
        if not np.any(dots < 0.0):
            kept_edges.append((builder.node_ids[i], builder.node_ids[j]))

    builder.add_edges(kept_edges)
    return builder.to_output(as_nx, duplicate_edges=duplicate_edges)


def _delaunay_pairs(coords: npt.NDArray[np.floating]) -> list[tuple[int, int]]:
    """
    Return the edges of a Delaunay triangulation as sorted position pairs.

    The order depends only on the point positions, so results are the same in
    every run whatever the type of the node IDs.

    Parameters
    ----------
    coords : numpy.ndarray
        Coordinates of at least three points.

    Returns
    -------
    list[tuple[int, int]]
        Unique ``(i, j)`` pairs with ``i < j``, in ascending order.
    """
    corners = Delaunay(coords).simplices[:, [[0, 1], [0, 2], [1, 2]]]
    pairs = np.unique(np.sort(corners.reshape(-1, 2), axis=1), axis=0)
    return [(int(i), int(j)) for i, j in pairs]


def _nearby_edge_points(
    tree: cKDTree, coords: npt.NDArray[np.floating], i: int, j: int
) -> npt.NDArray[np.floating]:
    """
    Prune points using a conservative search envelope.

    The expanded box contains all potential Gabriel-disk and lune witnesses; original predicates decide acceptance.

    Parameters
    ----------
    tree : scipy.spatial.cKDTree
        Spatial index over the coordinates.
    coords : numpy.ndarray
        Input point coordinates.
    i : int
        First endpoint position.
    j : int
        Second endpoint position.

    Returns
    -------
    numpy.ndarray
        Candidate witness coordinates.
    """
    # Any witness is closer to i than j is. Expand the L-infinity box to
    # accommodate rounded coordinate subtraction before applying exact predicates.
    radius = np.linalg.norm(coords[i] - coords[j])
    padding = np.finfo(float).eps * max(float(np.max(np.abs(coords[[i, j]]))), radius, 1.0) * 64
    return cast(
        "npt.NDArray[np.floating]",
        coords[tree.query_ball_point(coords[i], radius + padding, p=np.inf)],
    )


def relative_neighborhood_graph(
    gdf: gpd.GeoDataFrame,
    distance_metric: str = "euclidean",
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    *,
    as_nx: bool | None = None,
    duplicate_edges: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    r"""
    Generate a Relative-Neighbourhood Graph (RNG) from a GeoDataFrame.

    In an RNG two nodes u and v are connected iff there is no third node *w* such that both
    $d(u,w) < d(u,v)$ and $d(v,w) < d(u,v)$. Equivalently, the intersection of the
    two open discs having radius $d(u,v)$ and centres u and v (the lune) is empty.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Input point layer whose index provides the node ids.
    distance_metric : {"euclidean", "manhattan", "network"}, default "euclidean"
        Metric used to attach edge weights / geometries (see the other generators).
    network_gdf : geopandas.GeoDataFrame, optional
        Required when `distance_metric='network'`.
    network_weight : str, optional
        Edge attribute in `network_gdf` used for network distances. Defaults to
        geometry length when omitted.
    as_nx : bool, optional
        If True return a NetworkX graph, otherwise return two GeoDataFrames (nodes, edges)
        via `nx_to_gdf`. If not explicitly set, defaults to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.
    duplicate_edges : bool, default False
        If True, the edges GeoDataFrame contains both (u, v) and (v, u) rows
        for every undirected edge (roughly doubling the row count), so
        neighbourhood queries on the MultiIndex are complete. Incompatible
        with ``as_nx=True``.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        If `as_nx` is False, returns a tuple of GeoDataFrames:
        - nodes_gdf: GeoDataFrame of nodes with spatial and attribute information
        - edges_gdf: GeoDataFrame of edges with 'weight' and 'geometry' attributes
        If `as_nx` is True, returns a NetworkX graph object with spatial attributes.

    Raises
    ------
    ValueError
        If `duplicate_edges` is True together with `as_nx=True`.

    Notes
    -----
    - The RNG is a sub-graph of the Delaunay triangulation; therefore the
      implementation first collects Delaunay edges ($O(n \\log n)$) and then filters
      them according to the lune-emptiness predicate.
    - When the input layer has exactly two points the unique edge is returned.
    - If the layer has fewer than two points, an empty graph is produced.

    References
    ----------
    .. [1] Toussaint, G. T. (1980). The relative neighbourhood graph of a finite planar
       set. Pattern recognition, 12(4), 261-268.
       https://doi.org/10.1016/0031-3203(80)90066-7
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    _validate_duplicate_edges(duplicate_edges, as_nx)

    metric = DistanceMetric(distance_metric, network_gdf, network_weight)
    builder = GraphBuilder(gdf, metric)
    builder.prepare_nodes()
    assert builder.coords is not None
    assert builder.node_ids is not None

    n_points = len(builder.coords)
    if n_points < 2:
        return builder.to_output(as_nx, duplicate_edges=duplicate_edges)

    cand_edges = [(0, 1)] if n_points == 2 else _delaunay_pairs(builder.coords)

    kept_edges = []
    coords = builder.coords
    tree = cKDTree(coords)

    for i, j in cand_edges:
        candidates = _nearby_edge_points(tree, coords, i, j)
        dots = np.einsum("ij,ij->i", coords[i] - candidates, coords[j] - candidates)
        if np.any(dots < 0.0):
            continue
        dij2 = np.dot(coords[i] - coords[j], coords[i] - coords[j])
        threshold = dij2 - np.finfo(float).eps * max(dij2, 1.0) * 64.0
        di2 = np.sum((candidates - coords[i]) ** 2, axis=1) < threshold
        dj2 = np.sum((candidates - coords[j]) ** 2, axis=1) < threshold
        closer_both = np.where(di2 & dj2)[0]
        if len(closer_both) == 0:
            kept_edges.append((builder.node_ids[i], builder.node_ids[j]))

    builder.add_edges(kept_edges)
    return builder.to_output(as_nx, duplicate_edges=duplicate_edges)


def euclidean_minimum_spanning_tree(
    gdf: gpd.GeoDataFrame,
    distance_metric: str = "euclidean",
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    *,
    as_nx: bool | None = None,
    duplicate_edges: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    r"""
    Generate a (generalised) Euclidean Minimum Spanning Tree from a GeoDataFrame of points.

    The classical Euclidean Minimum Spanning Tree (EMST) is the minimum-total-length tree
    that connects a set of points when edge weights are the straight-line ($L_2$)
    distances. For consistency with the other generators this implementation also supports
    manhattan and network metrics - it simply computes the minimum-weight spanning tree
    under the chosen metric. When the metric is euclidean the edge search is restricted to
    the Delaunay triangulation (EMST ⊆ Delaunay), guaranteeing an $O(n \log n)$
    overall complexity. With other metrics, or degenerate cases where the triangulation
    cannot be built, the algorithm gracefully falls back to the complete graph.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Input point layer. The index is preserved as the node identifier.
    distance_metric : {"euclidean", "manhattan", "network"}, default "euclidean"
        Metric used for the edge weights / geometries.
    network_gdf : geopandas.GeoDataFrame, optional
        Required when `distance_metric='network'`. Must contain the network arcs with
        valid pos attributes on its nodes.
    network_weight : str, optional
        Edge attribute name in `network_gdf` used for weighting shortest paths when
        `distance_metric='network'`. Defaults to geometry length.
    as_nx : bool, optional
        If True return a NetworkX graph, otherwise return two GeoDataFrames (nodes, edges)
        via `nx_to_gdf`. If not explicitly set, defaults to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.
    duplicate_edges : bool, default False
        If True, the edges GeoDataFrame contains both (u, v) and (v, u) rows
        for every undirected edge (roughly doubling the row count), so
        neighbourhood queries on the MultiIndex are complete. Incompatible
        with ``as_nx=True``.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        If `as_nx` is False, returns a tuple of GeoDataFrames:
        - nodes_gdf: GeoDataFrame of nodes with spatial and attribute information
        - edges_gdf: GeoDataFrame of edges with 'weight' and 'geometry' attributes
        If `as_nx` is True, returns a NetworkX graph object with spatial attributes.

    Raises
    ------
    ValueError
        If `duplicate_edges` is True together with `as_nx=True`.

    See Also
    --------
    delaunay_graph : Generate a Delaunay triangulation graph.
    gabriel_graph : Generate a Gabriel graph.
    relative_neighborhood_graph : Generate a Relative Neighborhood Graph.

    Notes
    -----
    - The resulting graph always contains n - 1 edges (or 0 / 1 when the input has < 2 points).
    - For planar Euclidean inputs the computation is $O(n \\log n)$ thanks to the
      Delaunay pruning.
    - For the ``manhattan`` and ``network`` metrics the candidate set is the complete
      graph, so candidate-edge generation is inherently $O(n^2)$ in the number of edges;
      the Delaunay sparsification applies to the Euclidean metric only.
    - All the usual spatial attributes (weight, geometry, CRS checks, etc.) are attached
      through the shared private helpers.

    References
    ----------
    .. [1] March, W. B., Ram, P., & Gray, A. G. (2010, July). Fast euclidean minimum
       spanning tree: algorithm, analysis, and applications. In Proceedings of the 16th ACM
       SIGKDD international conference on Knowledge discovery and data mining (pp.
       603-612). https://doi.org/10.1145/1835804.1835882
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    _validate_duplicate_edges(duplicate_edges, as_nx)

    metric = DistanceMetric(distance_metric, network_gdf, network_weight)
    builder = GraphBuilder(gdf, metric)
    builder.prepare_nodes()
    assert builder.coords is not None
    assert builder.node_ids is not None

    n_points = len(builder.coords)
    if n_points < 2:
        return builder.to_output(as_nx, duplicate_edges=duplicate_edges)

    # Candidate edges
    if metric.name == "euclidean" and n_points >= 3:
        cand_edges = _delaunay_pairs(builder.coords)
    else:
        cand_edges = [(i, j) for i in range(n_points) for j in range(i + 1, n_points)]

    # Convert to node IDs, keeping the positional order: it decides between edges of
    # equal weight, so the tree must not depend on how the IDs are hashed.
    named_edges = list(
        dict.fromkeys((builder.node_ids[i], builder.node_ids[j]) for i, j in cand_edges)
    )
    del cand_edges
    _add_minimum_spanning_edges(builder, named_edges)
    return builder.to_output(as_nx, duplicate_edges=duplicate_edges)


def _add_minimum_spanning_edges(builder: GraphBuilder, edges: list[EdgePair]) -> None:
    """
    Select the minimum spanning tree before constructing geometry.

    Stable Kruskal ordering reproduces the original NetworkX adjacency and equal-weight ordering.

    Parameters
    ----------
    builder : GraphBuilder
        Prepared nodes and metric.
    edges : list[tuple]
        Unique candidate edges; their order decides between equal weights.
    """
    assert builder.node_ids is not None
    assert builder.coords is not None
    if not builder.gdf.index.is_unique or not np.isfinite(builder.coords).all():
        # Duplicate IDs collapse candidate orientations in NetworkX. Preserve
        # that behaviour and its non-finite weight validation on unusual inputs.
        builder.add_edges(edges)
        builder.G = nx.minimum_spanning_tree(builder.G, weight="weight", algorithm="kruskal")
        return
    index = {node: i for i, node in enumerate(builder.node_ids)}
    sources = np.asarray([index[u] for u, _v in edges])
    targets = np.asarray([index[v] for _u, v in edges])
    weights = np.empty(len(edges))
    if builder.metric.name == "network":
        by_source: dict[int, list[int]] = {}
        for position, source_index in enumerate(sources):
            by_source.setdefault(int(source_index), []).append(position)
        for indices, distances in builder.metric._iter_network_rows(builder.coords):
            for source in indices:
                positions = by_source.get(source, [])
                weights[positions] = distances[targets[positions]]
    else:
        for batch in row_batches(len(edges), 2):
            delta = builder.coords[sources[batch]] - builder.coords[targets[batch]]
            weights[batch] = (
                np.abs(delta).sum(axis=1)
                if builder.metric.name == "manhattan"
                else np.hypot(delta[:, 0], delta[:, 1])
            )
    if np.isnan(weights).any():
        builder.add_edges(edges)
        builder.G = nx.minimum_spanning_tree(builder.G, weight="weight", algorithm="kruskal")
        return
    # Graph.edges iterates in node order, then candidate insertion order.
    order = np.lexsort((np.arange(len(edges)), sources, weights))
    components = nx.utils.UnionFind()
    selected = []
    selected_weights = []
    for position in order:
        u, v = edges[position]
        if components[u] != components[v]:
            components.union(u, v)
            selected.append((u, v))
            selected_weights.append(weights[position])
    builder.add_edges(selected)
    for (u, v), weight in zip(selected, selected_weights, strict=True):
        builder.G[u][v]["weight"] = weight


def _validate_radius(radius: float) -> None:
    """
    Check that a fixed-radius cutoff is finite and non-negative.

    A zero cutoff is valid and can select distinct nodes with coincident
    coordinates. Reject invalid values before querying the neighbor index.

    Parameters
    ----------
    radius : float
        Maximum distance for a connection.

    Raises
    ------
    ValueError
        If the radius is negative or not finite.
    """
    if not math.isfinite(radius) or radius < 0:
        msg = "radius must be finite and non-negative"
        raise ValueError(msg)


def fixed_radius_graph(
    gdf: gpd.GeoDataFrame,
    radius: float,
    distance_metric: str = "euclidean",
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    *,
    target_gdf: gpd.GeoDataFrame | None = None,
    as_nx: bool | None = None,
    duplicate_edges: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    r"""
    Generate a fixed-radius graph from a GeoDataFrame of points.

    This function constructs a graph where nodes are connected if the distance
    between them is within a specified radius. This model is particularly useful for
    modeling communication networks, ecological connectivity, and spatial influence
    zones where interaction strength has a clear distance threshold.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame containing the source points (nodes) for the graph. The index
        of this GeoDataFrame will be used as node IDs.
    radius : float
        The maximum distance for connecting nodes. Nodes within this radius will
        have an edge between them. Must be finite and non-negative; ``0``
        connects distinct coincident points.
    distance_metric : str, default "euclidean"
        The distance metric to use for determining connections. Options are:
        - "euclidean": Straight-line distance
        - "manhattan": City-block distance (L1 norm)
        - "network": Shortest path distance along a network
    network_gdf : geopandas.GeoDataFrame, optional
        A GeoDataFrame representing a network (e.g., roads) to use for "network"
        distance calculations. Required if `distance_metric` is "network".
    network_weight : str, optional
        Edge attribute in `network_gdf` used as path weights when
        `distance_metric="network"`. Defaults to geometry length when not provided.
    target_gdf : geopandas.GeoDataFrame, optional
        If provided, creates a directed graph where edges connect nodes from `gdf` to
        nodes in `target_gdf` within the specified radius. If None, creates an undirected
        graph from `gdf` itself.
    as_nx : bool, optional
        If True, returns a NetworkX graph object. Otherwise, returns a tuple of
        GeoDataFrames (nodes, edges). If not explicitly set, defaults to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.
    duplicate_edges : bool, default False
        If True, the edges GeoDataFrame contains both (u, v) and (v, u) rows
        for every undirected edge (roughly doubling the row count), so
        neighbourhood queries on the MultiIndex are complete. Incompatible
        with ``as_nx=True`` and with ``target_gdf`` (directed variant).

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        If `as_nx` is False, returns a tuple of GeoDataFrames:
        - nodes_gdf: GeoDataFrame of nodes with spatial and attribute information
        - edges_gdf: GeoDataFrame of edges with 'weight' and 'geometry' attributes
        If `as_nx` is True, returns a NetworkX graph object with spatial attributes.

    Raises
    ------
    ValueError
        If `distance_metric` is "network" but `network_gdf` is not provided.
        If `radius` is negative or not finite.
        If `duplicate_edges` is True together with `as_nx=True` or `target_gdf`.

    See Also
    --------
    knn_graph : Generate a k-nearest neighbour graph.
    delaunay_graph : Generate a Delaunay triangulation graph.
    waxman_graph : Generate a probabilistic Waxman graph.

    Notes
    -----
    - Node IDs are preserved from the input GeoDataFrame's index
    - Edge weights represent the actual distance between connected nodes
    - Edge geometries are LineStrings connecting node centroids
    - The graph stores the radius parameter in G.graph["radius"]
    - For Manhattan distance, edges follow L-shaped geometric paths

    References
    ----------
    .. [1] Bentley, J. L., Stanat, D. F., & Williams Jr, E. H. (1977). The complexity of
       finding fixed-radius near neighbors. Information processing letters, 6(6),
       209-212. https://doi.org/10.1016/0020-0190(77)90070-9
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    _validate_duplicate_edges(duplicate_edges, as_nx, target_gdf)
    _validate_radius(radius)

    if target_gdf is not None:
        return _directed_graph(
            src_gdf=gdf,
            dst_gdf=target_gdf,
            distance_metric=distance_metric,
            method="radius",
            param=radius,
            as_nx=as_nx,
            network_gdf=network_gdf,
            network_weight=network_weight,
        )

    metric = DistanceMetric(distance_metric, network_gdf, network_weight)
    builder = GraphBuilder(gdf, metric)
    builder.prepare_nodes()
    assert builder.coords is not None
    assert builder.node_ids is not None

    if len(builder.coords) < 2:
        return builder.to_output(as_nx, duplicate_edges=duplicate_edges)

    if metric.name == "network":
        # Cutoff-bounded per-source Dijkstra rows instead of a dense matrix
        n = len(builder.coords)
        selections: list[npt.NDArray[np.intp]] = [np.empty(0, dtype=np.intp)] * n
        for indices, row in metric._iter_network_rows(builder.coords, cutoff=radius):
            within = np.where(row <= radius)[0]
            for i in indices:
                selections[i] = within[within > i]
                metric._remember_targets(builder.coords[selections[i]])
        edges = [
            (builder.node_ids[i], builder.node_ids[j]) for i in range(n) for j in selections[i]
        ]
    else:
        p_norm = 1 if metric.name == "manhattan" else 2
        tree = cKDTree(builder.coords)
        idxs = tree.query_ball_point(builder.coords, r=radius, p=p_norm)
        edges = [
            (builder.node_ids[i], builder.node_ids[j])
            for i, neigh in enumerate(idxs)
            for j in neigh
            if i < j
        ]

    builder.network_cutoff = radius
    builder.add_edges(edges)
    builder.G.graph["radius"] = radius
    return builder.to_output(as_nx, duplicate_edges=duplicate_edges)


def waxman_graph(
    gdf: gpd.GeoDataFrame,
    beta: float,
    r0: float,
    seed: int | None = None,
    distance_metric: Literal["euclidean", "manhattan", "network"] = "euclidean",
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    *,
    as_nx: bool | None = None,
    duplicate_edges: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    r"""
    Generate a probabilistic Waxman graph from a GeoDataFrame of points.

    This function constructs a random graph where the probability of an edge
    existing between two nodes decreases exponentially with their distance. The model is
    based on the Waxman random graph model, commonly used to simulate realistic
    network topologies in telecommunications, transportation, and social networks where
    connection probability diminishes with distance.

    The connection probability follows the formula:

    $$
    P(u,v) = \beta \times \exp \left(-\frac{\text{dist}(u,v)}{r_0}\right)
    $$

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame containing the points (nodes) for the graph. The index of this
        GeoDataFrame will be used as node IDs.
    beta : float
        Parameter controlling the overall probability of edge creation. Higher
        values (closer to 1.0) increase the likelihood of connections. Must be between 0 and 1.
    r0 : float
        Parameter controlling the decay rate of probability with distance. Higher
        values result in longer-range connections being more likely. Must be positive.
    seed : int, optional
        Seed for the random number generator to ensure reproducibility of results.
        If None, results will vary between runs.
    distance_metric : str, default "euclidean"
        The distance metric to use for calculating distances between nodes. Options are:
        - "euclidean": Straight-line distance
        - "manhattan": City-block distance (L1 norm)
        - "network": Shortest path distance along a network
    network_gdf : geopandas.GeoDataFrame, optional
        A GeoDataFrame representing a network (e.g., roads) to use for "network"
        distance calculations. Required if `distance_metric` is "network".
    network_weight : str, optional
        Edge attribute name in `network_gdf` used for network distances. Defaults to
        geometry length when omitted.
    as_nx : bool, optional
        If True, returns a NetworkX graph object. Otherwise, returns a tuple of
        GeoDataFrames (nodes, edges). If not explicitly set, defaults to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.
    duplicate_edges : bool, default False
        If True, the edges GeoDataFrame contains both (u, v) and (v, u) rows
        for every undirected edge (roughly doubling the row count), so
        neighbourhood queries on the MultiIndex are complete. Incompatible
        with ``as_nx=True``.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        If `as_nx` is False, returns a tuple of GeoDataFrames:
        - nodes_gdf: GeoDataFrame of nodes with spatial and attribute information
        - edges_gdf: GeoDataFrame of edges with 'weight' and 'geometry' attributes
        If `as_nx` is True, returns a NetworkX graph object with spatial attributes.

    Raises
    ------
    ValueError
        If `distance_metric` is "network" but `network_gdf` is not provided.
        If `beta` is not between 0 and 1, or if `r0` is not positive.
        If `duplicate_edges` is True together with `as_nx=True`.

    See Also
    --------
    knn_graph : Generate a k-nearest neighbour graph.
    delaunay_graph : Generate a Delaunay triangulation graph.
    fixed_radius_graph : Generate a fixed-radius graph.

    Notes
    -----
    - Node IDs are preserved from the input GeoDataFrame's index
    - Edge weights represent the actual distance between connected nodes
    - Edge geometries are LineStrings connecting node centroids
    - The graph stores parameters in G.graph["beta"] and G.graph["r0"]
    - Results are stochastic; use seed parameter for reproducible outputs
    - The graph is undirected with symmetric edge probabilities
    - Pairwise probabilities and random draws are processed in bounded batches.
      All n-by-n random draws are consumed in their original order to preserve
      seeded results. Computation remains quadratic; output storage depends on
      the number of selected edges.

    References
    ----------
    .. [1] Waxman, B. M. (2002). Routing of multipoint connections. IEEE journal on
       selected areas in communications, 6(9), 1617-1622.
       https://doi.org/10.1109/49.12889
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    _validate_duplicate_edges(duplicate_edges, as_nx)

    rng = np.random.default_rng(seed)
    metric = DistanceMetric(distance_metric, network_gdf, network_weight)
    builder = GraphBuilder(gdf, metric)
    builder.prepare_nodes()
    assert builder.coords is not None
    assert builder.node_ids is not None

    if len(builder.coords) < 2:
        return builder.to_output(as_nx, duplicate_edges=duplicate_edges)

    edges: list[EdgePair] = []
    selected_weights: list[float] = []
    n = len(builder.coords)
    if metric.name == "network":
        # Consume the random stream in original point order, sharing each
        # row's traversal with geometry construction.
        snapped = metric._snap_to_network(builder.coords)
        searches = metric._network_searches(snapped, snapped, None)
        for i, (search, distances) in enumerate(searches):
            metric._active_search = search
            targets = _waxman_targets(distances, rng.random(n), i, beta, r0)
            metric._remember_targets(builder.coords[targets])
            edges.extend((builder.node_ids[i], builder.node_ids[j]) for j in targets)
            selected_weights.extend(distances[targets])
        metric._active_search = None
    else:
        metric_name = "cityblock" if metric.name == "manhattan" else "euclidean"
        for batch in row_batches(n, n):
            distances = sdist.cdist(builder.coords[batch], builder.coords, metric=metric_name)
            random_values = rng.random(distances.shape)
            for offset, row in enumerate(distances):
                i = batch.start + offset
                targets = _waxman_targets(row, random_values[offset], i, beta, r0)
                edges.extend((builder.node_ids[i], builder.node_ids[j]) for j in targets)
                selected_weights.extend(row[targets])
    builder.add_edges(edges)
    if builder.gdf.index.is_unique:
        for (u, v), selected_weight in zip(edges, selected_weights, strict=True):
            builder.G[u][v]["weight"] = selected_weight
    # Repeated IDs retain the builder's last-occurrence coordinate lookup,
    # including zero-distance self-edges created by distinct input positions.
    builder.G.graph.update({"beta": beta, "r0": r0})
    return builder.to_output(as_nx, duplicate_edges=duplicate_edges)


def _waxman_targets(
    distances: npt.NDArray[np.floating],
    random_values: npt.NDArray[np.floating],
    source: int,
    beta: float,
    r0: float,
) -> npt.NDArray[np.intp]:
    """
    Select Waxman destinations for one source row.

    Apply the original probability comparison after consuming every random draw, including diagonal and lower-triangle draws.

    Parameters
    ----------
    distances : numpy.ndarray
        Distances to all points.
    random_values : numpy.ndarray
        Random values for the complete row.
    source : int
        Source position.
    beta : float
        Connection probability multiplier.
    r0 : float
        Distance decay scale.

    Returns
    -------
    numpy.ndarray
        Selected destination positions in ascending order.
    """
    with np.errstate(divide="ignore"):
        probabilities = beta * np.exp(-distances / r0)
    probabilities[distances == np.inf] = 0
    return np.flatnonzero(random_values[source + 1 :] <= probabilities[source + 1 :]) + source + 1


def _normalize_layer_types(
    values: Iterable[str] | None,
    label: str,
    node_order: tuple[str, ...],
    node_set: set[str],
) -> list[str]:
    """
    Return requested node types if they are defined.

    The helper validates requested node types against the available set and
    preserves the original ordering to maintain deterministic layer pairing.

    Parameters
    ----------
    values : Iterable[str] | None
        Requested node types (``None`` means all types).
    label : str
        Role label used for error messaging.
    node_order : tuple[str, ...]
        Ordered tuple of available node types.
    node_set : set[str]
        Lookup set for validating requested node types.

    Returns
    -------
    list[str]
        Ordered list of validated node types.
    """
    if values is None:
        return list(node_order)
    unique_values = list(dict.fromkeys(values))
    missing = [v for v in unique_values if v not in node_set]
    if missing:
        sorted_missing = ", ".join(sorted(missing))
        msg = f"Unknown {label} node types: {sorted_missing}"
        raise ValueError(msg)
    return unique_values


_BRIDGE_OPTIONS = frozenset({"k", "radius", "distance_metric", "network_gdf", "network_weight"})


def bridge_nodes(
    nodes_dict: dict[str, gpd.GeoDataFrame],
    proximity_method: str = "knn",
    *,
    source_node_types: Iterable[str] | None = None,
    target_node_types: Iterable[str] | None = None,
    multigraph: bool = False,
    as_nx: bool | None = None,
    **kwargs: float | str | bool,
) -> tuple[dict[str, gpd.GeoDataFrame], dict[tuple[str, str, str], gpd.GeoDataFrame]] | nx.Graph:
    r"""
    Build directed proximity edges between every ordered pair of node layers.

    This function creates a multi-layer spatial network by generating directed
    proximity edges from nodes in one GeoDataFrame layer to nodes in another. It
    systematically processes all ordered pairs of layers and applies either k-nearest
    neighbors (KNN) or fixed-radius method to establish inter-layer connections. This
    function is specifically designed for constructing heterogeneous graphs by
    generating new edge types ("is_nearby") between different types of nodes, enabling the
    modeling of complex relationships across multiple domains. It is useful for
    modeling complex urban systems, ecological networks, or multi-modal transportation
    systems where different types of entities interact through spatial proximity.

    Parameters
    ----------
    nodes_dict : dict[str, geopandas.GeoDataFrame]
        A dictionary where keys are layer names (strings) and values are
        GeoDataFrames representing the nodes of each layer. Each GeoDataFrame should
        contain point geometries with consistent CRS across all layers.
    proximity_method : str, default "knn"
        The method to use for generating proximity edges between layers. Options are:
        - "knn": k-nearest neighbors method
        - "fixed_radius": fixed-radius method
    source_node_types : Iterable[str], optional
        Node types from ``nodes_dict`` that should act as sources. When None, all
        node types are considered sources.
    target_node_types : Iterable[str], optional
        Node types from ``nodes_dict`` that should act as targets. When None, all
        node types are considered targets.
    multigraph : bool, default False
        If True, the resulting NetworkX graph will be a MultiGraph, allowing
        multiple edges between the same pair of nodes from different proximity relationships.
    as_nx : bool, optional
        If True, returns a NetworkX graph object containing all nodes and
        inter-layer edges. Otherwise, returns dictionaries of GeoDataFrames.
        If not explicitly set, defaults to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.
    **kwargs : Any
        Additional keyword arguments passed to the underlying proximity method:

        For `proximity_method="knn"`:
            - k : int, default 1
              Number of nearest neighbors to connect to in target layer
            - distance_metric : str, default "euclidean"
              Distance metric ("euclidean", "manhattan", "network")
            - network_gdf : geopandas.GeoDataFrame, optional
              Network for "network" distance calculations
            - network_weight : str, optional
                Edge attribute used as shortest-path weight when ``distance_metric='network'``

        For `proximity_method="fixed_radius"`:
            - radius : float, required
              Maximum connection distance between layers
            - distance_metric : str, default "euclidean"
              Distance metric ("euclidean", "manhattan", "network")
            - network_gdf : geopandas.GeoDataFrame, optional
              Network for "network" distance calculations
            - network_weight : str, optional
                Edge attribute used as shortest-path weight when ``distance_metric='network'``

    Returns
    -------
    tuple[dict[str, geopandas.GeoDataFrame], dict[tuple[str, str, str], geopandas.GeoDataFrame]] or networkx.Graph
        If `as_nx` is False, returns a tuple containing:

        - nodes_dict: The original input nodes_dict (unchanged)
        - edges_dict: Dictionary where keys are edge type tuples of the form
          (source_layer_name, "is_nearby", target_layer_name) and values are GeoDataFrames
          of the generated directed edges. Each unique tuple represents a distinct edge type
          in the heterogeneous graph, enabling differentiation between relationships across
          different node type combinations.

        If `as_nx` is True, returns a NetworkX graph object containing all nodes from all
        layers and the generated directed inter-layer edges, forming a heterogeneous graph
        structure where different node types are connected through proximity-based relationships.

    Raises
    ------
    TypeError
        If a keyword argument is not an option of any `proximity_method`.
    ValueError
        If `nodes_dict` contains fewer than two layers.
        If `proximity_method` is not "knn" or "fixed_radius".
        If `proximity_method` is "fixed_radius" but `radius` is missing, negative or not finite.
        If unknown node types are provided via ``source_node_types`` or ``target_node_types``.

    See Also
    --------
    knn_graph : Generate a k-nearest neighbour graph.
    fixed_radius_graph : Generate a fixed-radius graph.

    Notes
    -----
    - All generated edges are directed from source layer to target layer
    - The relation type for all generated edges is fixed as "is_nearby", creating a
      new edge type that bridges different node types in heterogeneous graphs
    - Each ordered pair of node layers generates a distinct edge type, enabling the
      construction of rich heterogeneous graph structures with multiple relationship
      types between different domain entities
    - Edge weights and geometries are calculated based on the chosen `distance_metric`
    - Each ordered pair of layers generates a separate edge GeoDataFrame
    - Self-connections (layer to itself) are not created
    - The resulting structure is ideal for heterogeneous graph neural networks,
      multi-layer network analysis, and cross-domain spatial relationship modeling
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    if len(nodes_dict) < 2:
        msg = "`nodes_dict` needs at least two layers"
        raise ValueError(msg)

    if proximity_method.lower() not in {"knn", "fixed_radius"}:
        msg = "proximity_method must be 'knn' or 'fixed_radius'"
        raise ValueError(msg)

    method = proximity_method.lower()
    if unexpected := sorted(set(kwargs) - _BRIDGE_OPTIONS):
        msg = (
            f"Unexpected keyword arguments: {', '.join(unexpected)}. "
            f"Accepted: {', '.join(sorted(_BRIDGE_OPTIONS))}"
        )
        raise TypeError(msg)
    metric_name = str(kwargs.get("distance_metric", "euclidean"))
    net_gdf = kwargs.get("network_gdf")
    net_weight_raw = kwargs.get("network_weight")
    net_weight: str | None = net_weight_raw if isinstance(net_weight_raw, str) else None

    if method == "knn":
        param = float(kwargs.get("k", 1))
    else:
        if "radius" not in kwargs:
            msg = "radius is required for fixed_radius"
            raise ValueError(msg)
        param = float(kwargs["radius"])
        _validate_radius(param)

    node_order = tuple(nodes_dict.keys())
    node_set = set(node_order)

    source_types = _normalize_layer_types(source_node_types, "source", node_order, node_set)
    target_types = _normalize_layer_types(target_node_types, "target", node_order, node_set)

    edge_dict = _build_bridge_edges(
        nodes_dict,
        source_types,
        target_types,
        method=method,
        param=param,
        distance_metric=metric_name,
        network_gdf=net_gdf,
        network_weight=net_weight,
    )

    if as_nx:
        return gdf_to_nx(nodes=nodes_dict, edges=edge_dict, multigraph=multigraph, directed=True)
    return nodes_dict, edge_dict


def _build_bridge_edges(
    nodes_dict: dict[str, gpd.GeoDataFrame],
    source_types: list[str],
    target_types: list[str],
    *,
    method: str,
    param: float,
    distance_metric: str,
    network_gdf: gpd.GeoDataFrame | None,
    network_weight: str | None,
) -> dict[tuple[str, str, str], gpd.GeoDataFrame]:
    """
    Build directed proximity edges for every ordered pair of node layers.

    Iterates over the ordered (source, target) layer pairs, skipping
    same-layer pairs, and computes the directed edges for each pair with the
    requested proximity method, unwrapping the layer index back to the
    original node IDs.

    Parameters
    ----------
    nodes_dict : dict[str, geopandas.GeoDataFrame]
        Mapping of node type to node GeoDataFrame.
    source_types : list[str]
        Ordered, validated source node types.
    target_types : list[str]
        Ordered, validated target node types.
    method : str
        ``"knn"`` or ``"fixed_radius"`` proximity strategy.
    param : float
        Method-specific parameter (``k`` or radius).
    distance_metric : str
        Metric name as understood by :class:`DistanceMetric`.
    network_gdf : geopandas.GeoDataFrame | None
        Supporting network data required for the ``network`` metric.
    network_weight : str | None
        Edge attribute used as weight for the ``network`` metric.

    Returns
    -------
    dict[tuple[str, str, str], geopandas.GeoDataFrame]
        Edge GeoDataFrames keyed by ``(source_type, 'is_nearby', target_type)``.
    """
    edge_dict = {}
    shared_metric = None
    for src_type in source_types:
        destinations = [target for target in target_types if target != src_type]
        if not destinations:
            continue
        if shared_metric is None:
            shared_metric = DistanceMetric(distance_metric, network_gdf, network_weight)
        selected = (
            _network_layer_selections(
                nodes_dict, src_type, destinations, shared_metric, method, param
            )
            if shared_metric.name == "network"
            else {}
        )
        for dst_type in target_types:
            if src_type == dst_type:
                continue

            src_gdf = nodes_dict[src_type]
            dst_gdf = nodes_dict[dst_type]

            _, edges_gdf = _directed_graph(
                src_gdf=src_gdf,
                dst_gdf=dst_gdf,
                distance_metric=distance_metric,
                method=method,
                param=param,
                as_nx=False,
                network_gdf=network_gdf,
                network_weight=network_weight,
                return_nodes=False,
                shared_metric=shared_metric,
                selected_edges=selected.get(dst_type),
            )

            # Strip the ("src", id) and ("dst", id) wrappers to return original IDs
            if not edges_gdf.empty:
                edges_gdf.index = GeoDataProcessor.unwrap_layer_edge_index(edges_gdf.index)
            edge_dict[(src_type, "is_nearby", dst_type)] = edges_gdf
        shared_metric._selected_paths.clear()
    return edge_dict


def _network_layer_selections(
    nodes: dict[str, gpd.GeoDataFrame],
    source_type: str,
    target_types: list[str],
    metric: DistanceMetric,
    method: str,
    param: float,
) -> dict[str, list[EdgePair]]:
    """
    Share network traversals across destination layers.

    Apply each layer selection independently to the same source distances and retain only selected path geometries.

    Parameters
    ----------
    nodes : dict[str, geopandas.GeoDataFrame]
        Input node layers.
    source_type : str
        Source layer key.
    target_types : list[str]
        Destination keys in requested order.
    metric : DistanceMetric
        Call-local network context.
    method : str
        Nearest-neighbour or radius strategy.
    param : float
        Neighbour count or distance threshold.

    Returns
    -------
    dict[str, list[tuple]]
        Selected edges for each target layer.
    """
    validated_source, _, _ = validate_gdf(nodes_gdf=nodes[source_type])
    source = cast("gpd.GeoDataFrame", validated_source)
    metric.validate(source.crs)
    source_coords = np.column_stack([source.geometry.centroid.x, source.geometry.centroid.y])
    targets = []
    target_ids = {}
    sizes = []
    for target_type in target_types:
        validated_target, _, _ = validate_gdf(nodes_gdf=nodes[target_type])
        target = cast("gpd.GeoDataFrame", validated_target)
        if source.crs != target.crs:
            msg = "CRS mismatch between source and target GeoDataFrames"
            raise ValueError(msg)
        targets.append(np.column_stack([target.geometry.centroid.x, target.geometry.centroid.y]))
        target_ids[target_type] = target.index
        sizes.append(len(target))
    target_coords = np.concatenate(targets)
    if source.empty or len(target_coords) == 0 or (method == "knn" and param <= 0):
        return {target: [] for target in target_types}
    offsets = np.cumsum([0, *sizes])
    selections: dict[str, list[npt.NDArray[np.intp]]] = {
        target: [np.empty(0, dtype=np.intp)] * len(source) for target in target_types
    }
    cutoff = None if method == "knn" else param
    for indices, row in metric._iter_network_rows(source_coords, target_coords, cutoff=cutoff):
        for position, target in enumerate(target_types):
            distances = row[offsets[position] : offsets[position + 1]]
            if method == "knn":
                top = np.argsort(distances)[: int(param)]
                selected = np.sort(top[distances[top] < np.inf])
            else:
                selected = np.flatnonzero(distances <= param)
            metric._remember_targets(targets[position][selected])
            for index in indices:
                selections[target][index] = selected
    return {
        target: [
            (source.index[i], target_ids[target][j])
            for i, selected in enumerate(rows)
            for j in selected
        ]
        for target, rows in selections.items()
    }


def group_nodes(
    polygons_gdf: gpd.GeoDataFrame,
    points_gdf: gpd.GeoDataFrame,
    *,
    distance_metric: Literal["euclidean", "manhattan", "network"] = "euclidean",
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    predicate: str = "covered_by",
    node_geom_col: str | None = None,
    set_point_nodes: bool = False,
    as_nx: bool | None = None,
) -> tuple[dict[str, gpd.GeoDataFrame], dict[tuple[str, str, str], gpd.GeoDataFrame]] | nx.Graph:
    r"""
    Create a heterogeneous graph linking polygon zones to contained points.

    This function builds a bipartite relation between polygon and point features by
    connecting each polygon to the points that satisfy a spatial containment
    predicate (default: "covered_by" so boundary points are included). It follows
    city2graph heterogeneous graph conventions and reuses the proximity helpers for
    computing edge weights and geometries according to the chosen distance metric.

    Parameters
    ----------
    polygons_gdf : geopandas.GeoDataFrame
        GeoDataFrame of polygonal features representing zones. CRS must match
        `points_gdf`. Original attributes and geometries are preserved in the resulting
        polygon nodes.
    points_gdf : geopandas.GeoDataFrame
        GeoDataFrame of point features to be associated with the polygons. CRS must
        match `polygons_gdf`. Original attributes and geometries are preserved in the
        resulting point nodes.
    distance_metric : {"euclidean", "manhattan", "network"}, default "euclidean"
        Metric used for edge weights and geometries. Euclidean produces straight
        line segments, Manhattan produces L-shaped polylines, and Network traces polylines
        along the provided `network_gdf` and uses shortest-path distances.
    network_gdf : geopandas.GeoDataFrame, optional
        Required when `distance_metric="network"`. Must share the same CRS as the inputs.
    network_weight : str, optional
        Edge attribute in `network_gdf` supplying network path weights. Defaults to
        geometry length when omitted.
    predicate : str, default "covered_by"
        Spatial predicate used to determine containment in a vectorized spatial join
        (e.g., "covered_by", "within", "contains", "intersects"). The default includes
        points on polygon boundaries.
    node_geom_col : str, optional
        Column in ``polygons_gdf`` containing point geometries to use instead of polygon
        centroids when computing weights and edge geometries.
    set_point_nodes : bool, default False
        When True, set polygon node geometries to points (``node_geom_col`` when provided,
        otherwise centroids) and store original polygon geometries in ``original_geometry``.
    as_nx : bool, optional
        If False, return heterogeneous GeoDataFrame dictionaries. If True, return a
        typed heterogeneous NetworkX graph built with `gdf_to_nx`. If not
        explicitly set, defaults to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.

    Returns
    -------
    tuple[dict[str, GeoDataFrame], dict[tuple[str, str, str], GeoDataFrame]] or Graph
        (nodes_dict, edges_dict) (tuple of dicts)
            Returned when `as_nx=False`. `nodes_dict` is {"polygon": polygons_gdf, "point":
            points_gdf} with original indices, attributes, and geometries. `edges_dict` maps a
            typed edge key to an edges GeoDataFrame whose index is a MultiIndex of
            (polygon_id, point_id) and includes at least weight and geometry columns. The edge key
            has the form ("polygon", relation, "point"), where relation is derived from
            predicate (e.g., covered_by -> "covers", within -> "contains").
        G (networkx.Graph)
            Returned when `as_nx=True`. A heterogeneous graph with node_type in nodes and
            a typed edge_type reflecting the relation derived from predicate. Graph metadata
            includes crs and is_hetero=True.

    Notes
    -----
    - CRS must be present and identical for both inputs. For network metric, the
      network's CRS must also match.
    - Boundary points are included by default via `predicate="covered_by"`.
    - Distance calculations and edge geometries reuse internal helpers
      (_prepare_nodes, _distance_matrix, _add_edges) to ensure consistency with other
      proximity functions.
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    relation = _relation_from_predicate(predicate)
    metric = DistanceMetric(distance_metric, network_gdf, network_weight)

    # Validate CRS
    poly_crs = polygons_gdf.crs
    pt_crs = points_gdf.crs
    if not poly_crs or not pt_crs:
        msg = f"Both inputs must have a CRS (got polygons_gdf.crs={poly_crs}, points_gdf.crs={pt_crs})"
        raise ValueError(msg)

    validate_gdf({"polygon": polygons_gdf, "point": points_gdf}, None, allow_empty=True)

    if poly_crs != pt_crs:
        msg = f"CRS mismatch between inputs: {poly_crs} != {pt_crs}"
        raise ValueError(msg)

    metric.validate(poly_crs)

    poly_point_geom = None
    if node_geom_col is not None:
        if node_geom_col not in polygons_gdf.columns:
            msg = f"node_geom_col '{node_geom_col}' not found in polygons_gdf"
            raise ValueError(msg)
        poly_point_geom = gpd.GeoSeries(
            polygons_gdf[node_geom_col], index=polygons_gdf.index, crs=poly_crs
        )

    poly_positions = (
        poly_point_geom if poly_point_geom is not None else polygons_gdf.geometry.centroid
    )
    polygon_nodes = polygons_gdf
    if set_point_nodes:
        polygon_nodes = polygons_gdf.copy()
        polygon_nodes["original_geometry"] = gpd.GeoSeries(
            polygons_gdf.geometry, index=polygons_gdf.index, crs=polygons_gdf.crs
        )
        polygon_nodes["geometry"] = poly_positions
        polygon_nodes = polygon_nodes.set_geometry("geometry")

    if polygons_gdf.empty or points_gdf.empty:
        return _group_nodes_empty_result(polygon_nodes, points_gdf, relation, poly_crs, as_nx)

    pairs = _containment_pairs(points_gdf, polygons_gdf, predicate)
    if not pairs:
        return _group_nodes_empty_result(polygon_nodes, points_gdf, relation, poly_crs, as_nx)

    edges_gdf = _edges_gdf_from_pairs(
        polygon_nodes, points_gdf, pairs, metric, polygon_positions=poly_positions
    )

    nodes_dict = {"polygon": polygon_nodes, "point": points_gdf}
    edges_dict = {("polygon", relation, "point"): edges_gdf}

    return (
        gdf_to_nx(nodes=nodes_dict, edges=edges_dict, directed=True)
        if as_nx
        else (nodes_dict, edges_dict)
    )


def contiguity_graph(
    gdf: gpd.GeoDataFrame,
    contiguity: str = "queen",
    *,
    distance_metric: str = "euclidean",
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    node_geom_col: str | None = None,
    set_point_nodes: bool = False,
    as_nx: bool | None = None,
    duplicate_edges: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    r"""
    Generate a contiguity-based spatial graph from polygon geometries.

    This function creates a spatial graph where nodes represent polygons and edges
    connect spatially contiguous (adjacent) polygons based on Queen or Rook
    contiguity rules. It leverages libpysal's robust spatial weights functionality to
    accurately determine adjacency relationships, making it ideal for spatial analysis of
    administrative boundaries, urban morphology studies, land use patterns, and
    geographic network analysis.

    The function supports both Queen contiguity (polygons sharing edges or vertices)
    and Rook contiguity (polygons sharing only edges), providing flexibility for
    different spatial analysis requirements. Edge weights are calculated as
    distances between polygon centroids using the selected `distance_metric`. Supported metrics:

    - `euclidean` (default): straight-line distance; edge geometry is a direct
      centroid-to-centroid LineString.
    - `manhattan`: L1 distance; edge geometry is an L-shaped polyline (two segments)
      following an axis-aligned path between centroids.
    - `network`: shortest-path distance over `network_gdf` (a line network in the
      same CRS); edge geometry is the polyline path traced along the network.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Input GeoDataFrame containing polygon geometries. Must contain valid polygon
        geometries in the 'geometry' column. The index of this GeoDataFrame will be
        preserved as node identifiers in the output graph. All original attributes are
        maintained in the nodes output.
    contiguity : {"queen", "rook"}, default "queen"
        Type of spatial contiguity rule to apply for determining adjacency:

        - "queen": Polygons are considered adjacent if they share any boundary (edges or
          vertices). This is more inclusive and typically results in more connections.
        - "rook": Polygons are considered adjacent only if they share an edge (not just
          vertices). This is more restrictive and results in fewer connections.
    distance_metric : {"euclidean", "manhattan", "network"}, default "euclidean"
        Metric used to compute edge weights and geometries.
    network_gdf : geopandas.GeoDataFrame, optional
        Required when `distance_metric='network'`. A line-based network whose CRS matches `gdf`.
    network_weight : str, optional
        Edge attribute in `network_gdf` to use for shortest-path weights. Defaults to
        geometry length when omitted.
    node_geom_col : str, optional
        Column name containing per-node point geometries to use instead of polygon
        centroids when computing node positions and edge weights.
    set_point_nodes : bool, default False
        If True, set node geometries as points (using ``node_geom_col`` when provided,
        otherwise polygon centroids) and store the original geometries as ``original_geometry``
        in the returned nodes GeoDataFrame and NetworkX graph metadata.
    as_nx : bool, optional
        Output format control. If True, returns a NetworkX Graph object with spatial
        attributes. If False, returns a tuple of GeoDataFrames for nodes and edges,
        compatible with other city2graph functions. If not explicitly set, defaults
        to False.

        .. deprecated::
            ``as_nx`` is deprecated and will be removed in a future release.
            Use :func:`gdf_to_nx` on the returned GeoDataFrames instead to
            obtain a NetworkX graph.
    duplicate_edges : bool, default False
        If True, the edges GeoDataFrame contains both (u, v) and (v, u) rows
        for every undirected edge (roughly doubling the row count), so
        neighbourhood queries on the MultiIndex are complete, e.g.
        ``edges_gdf.xs(node_id, level=0)`` returns every contiguity neighbour.
        Incompatible with ``as_nx=True``.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        When `as_nx=False` (default), returns `(nodes_gdf, edges_gdf)` as GeoDataFrames.
        When `as_nx=True`, returns a NetworkX Graph with spatial attributes and metadata.

    Raises
    ------
    TypeError
        If `gdf` is not a geopandas.GeoDataFrame instance.
    ValueError
        If `contiguity` is not one of {"queen", "rook"}.
        If `gdf` contains geometries that are not polygons (Point, LineString, etc.).
        If `gdf` contains invalid or corrupt polygon geometries.
        If libpysal fails to create spatial weights matrix.
        If `duplicate_edges` is True together with `as_nx=True`.

    See Also
    --------
    libpysal.weights.Queen : Spatial weights based on Queen contiguity.
    libpysal.weights.Rook : Spatial weights based on Rook contiguity.
    knn_graph : Generate k-nearest neighbor graphs from point data.
    delaunay_graph : Generate Delaunay triangulation graphs from point data.
    fixed_radius_graph : Generate fixed-radius proximity graphs.
    gabriel_graph : Generate Gabriel graphs from point data.
    relative_neighborhood_graph : Generate relative neighborhood graphs.
    waxman_graph : Generate probabilistic Waxman graphs.
    """
    if as_nx is not None:
        warnings.warn(
            "`as_nx` is deprecated and will be removed in a future release. "
            "Use `gdf_to_nx()` on the returned GeoDataFrames instead to "
            "obtain a NetworkX graph.",
            DeprecationWarning,
            stacklevel=2,
        )
    as_nx = bool(as_nx)

    _validate_duplicate_edges(duplicate_edges, as_nx)
    _validate_contiguity_input(gdf, contiguity)
    metric = DistanceMetric(distance_metric, network_gdf, network_weight)
    metric.validate(gdf.crs)

    nodes_gdf = gdf
    node_geom = None
    if node_geom_col is not None:
        if node_geom_col not in gdf.columns:
            msg = f"node_geom_col '{node_geom_col}' not found in GeoDataFrame"
            raise ValueError(msg)
        node_geom = gpd.GeoSeries(gdf[node_geom_col], index=gdf.index, crs=gdf.crs)

    if gdf.empty:
        return _empty_contiguity_result(gdf, contiguity, distance_metric=metric.name, as_nx=as_nx)

    weights = _create_spatial_weights(gdf, contiguity)
    edges = _generate_contiguity_edges(weights)

    if set_point_nodes:
        point_geom = node_geom if node_geom is not None else gdf.geometry.centroid
        nodes_gdf = gdf.copy()
        nodes_gdf["original_geometry"] = gpd.GeoSeries(gdf.geometry, index=gdf.index, crs=gdf.crs)
        nodes_gdf["geometry"] = point_geom
        nodes_gdf = nodes_gdf.set_geometry("geometry")

    # Build graph using GraphBuilder
    builder = GraphBuilder(nodes_gdf, metric)
    builder.prepare_nodes(None if set_point_nodes else node_geom)

    # Convert edges from indices to node IDs
    # _generate_contiguity_edges returns indices (from gdf.index)
    # GraphBuilder expects node IDs which are also from gdf.index
    # So we can pass them directly
    builder.add_edges(edges)

    builder.G.graph["contiguity"] = contiguity
    builder.G.graph["distance_metric"] = metric.name

    return builder.to_output(as_nx, duplicate_edges=duplicate_edges)


# ============================================================================
# INTERNAL HELPERS (Heterogeneous / Directed)
# ============================================================================


@dataclass(slots=True)
class DirectedGraphContext:
    """
    Container for precomputed artefacts required by directed builders.

    Packing the intermediate data keeps downstream helper signatures small and
    ensures that repeated operations derive from a consistent snapshot.
    """

    src_gdf: gpd.GeoDataFrame
    dst_gdf: gpd.GeoDataFrame
    src_coords: npt.NDArray[np.floating]
    dst_coords: npt.NDArray[np.floating]
    src_ids: list[Any]
    dst_ids: list[Any]
    unique_src_ids: list[tuple[str, Any]]
    unique_dst_ids: list[tuple[str, Any]]
    edges: list[tuple[Any, Any]]
    network_cutoff: float | None
    metric: DistanceMetric


def _directed_graph(
    *,
    src_gdf: gpd.GeoDataFrame,
    dst_gdf: gpd.GeoDataFrame,
    distance_metric: str,
    method: str,
    param: float,
    as_nx: bool,
    network_gdf: gpd.GeoDataFrame | None = None,
    network_weight: str | None = None,
    return_nodes: bool = True,
    shared_metric: DistanceMetric | None = None,
    selected_edges: list[EdgePair] | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    """
    Build source-to-target proximity edges between two GeoDataFrames.

    The helper centralises CRS validation, computes the directed edges via the
    requested method, and then produces either GeoDataFrame or NetworkX outputs.

    Parameters
    ----------
    src_gdf, dst_gdf : geopandas.GeoDataFrame
        Source and destination layers to be connected.
    distance_metric : str
        Metric name as understood by :class:`DistanceMetric`.
    method : str
        ``"knn"`` or ``"radius"`` depending on the proximity strategy.
    param : float
        Method-specific parameter (``k`` or distance threshold).
    as_nx : bool
        If True, return a NetworkX graph instead of GeoDataFrames.
    network_gdf : geopandas.GeoDataFrame, optional
        Supporting network data required for ``network`` metric.
    network_weight : str, optional
        Edge attribute used as weight when ``distance_metric`` equals ``"network"``.
        Defaults to geometry-derived lengths.
    return_nodes : bool, default True
        When False, only the edge GeoDataFrame is produced.

    shared_metric : DistanceMetric or None, optional
        Call-local network and spatial-index context shared across layer pairs.
    selected_edges : list[tuple] or None, optional
        Previously selected edges, in the original source and target order.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        Directed graph representation matching the requested format.
    """
    source, _, _ = validate_gdf(nodes_gdf=src_gdf)
    target, _, _ = validate_gdf(nodes_gdf=dst_gdf)
    src_gdf = cast("gpd.GeoDataFrame", source)
    dst_gdf = cast("gpd.GeoDataFrame", target)
    if src_gdf.crs != dst_gdf.crs:
        msg = "CRS mismatch between source and target GeoDataFrames"
        raise ValueError(msg)

    metric = shared_metric or DistanceMetric(distance_metric, network_gdf, network_weight)
    metric.validate(src_gdf.crs)

    src_coords = np.column_stack([src_gdf.geometry.centroid.x, src_gdf.geometry.centroid.y])
    dst_coords = np.column_stack([dst_gdf.geometry.centroid.x, dst_gdf.geometry.centroid.y])
    src_ids = list(src_gdf.index)
    dst_ids = list(dst_gdf.index)

    edges = (
        selected_edges
        if selected_edges is not None
        else _directed_edges(
            src_coords, dst_coords, src_ids, dst_ids, metric=metric, method=method, param=param
        )
    )

    # Prepare namespaced IDs
    unique_src_ids = GeoDataProcessor.wrap_layer_ids(src_ids, "src")
    unique_dst_ids = GeoDataProcessor.wrap_layer_ids(dst_ids, "dst")

    context = DirectedGraphContext(
        src_gdf=src_gdf,
        dst_gdf=dst_gdf,
        src_coords=src_coords,
        dst_coords=dst_coords,
        src_ids=src_ids,
        dst_ids=dst_ids,
        unique_src_ids=unique_src_ids,
        unique_dst_ids=unique_dst_ids,
        edges=edges,
        network_cutoff=None if method == "knn" else param,
        metric=metric,
    )

    if not as_nx:
        return _directed_graph_gdf(context, return_nodes=return_nodes)

    return _directed_graph_nx(context)


def _directed_graph_gdf(
    context: DirectedGraphContext, *, return_nodes: bool
) -> tuple[gpd.GeoDataFrame | None, gpd.GeoDataFrame]:
    """
    Build directed graph outputs expressed as GeoDataFrames.

    The helper mirrors the tuple-of-GeoDataFrames contract used by the public
    API so that heterogeneous flows can reuse the same downstream consumers.

    Parameters
    ----------
    context : DirectedGraphContext
        Precomputed values shared across heterogeneous builders.
    return_nodes : bool
        If False, only the edge GeoDataFrame is produced.

    Returns
    -------
    tuple[geopandas.GeoDataFrame | None, geopandas.GeoDataFrame]
        Directed node and edge layers, or ``(None, edges)`` when nodes are skipped.
    """
    combined_coords = np.vstack([context.src_coords, context.dst_coords])
    combined_ids = context.unique_src_ids + context.unique_dst_ids

    # Map edges to namespaced IDs
    src_map = dict(zip(context.src_ids, context.unique_src_ids, strict=False))
    dst_map = dict(zip(context.dst_ids, context.unique_dst_ids, strict=False))
    namespaced_edges = [(src_map[u], dst_map[v]) for u, v in context.edges]

    # Construct a dummy builder to use its _compute_edge_data
    dummy_builder = GraphBuilder(context.src_gdf, context.metric)
    dummy_builder.coords = combined_coords
    dummy_builder.node_ids = combined_ids
    dummy_builder.network_cutoff = context.network_cutoff

    weights, geoms = dummy_builder._compute_edge_data(namespaced_edges)

    edges_gdf = gpd.GeoDataFrame(
        {"weight": weights},
        geometry=geoms,
        crs=context.src_gdf.crs,
        index=pd.MultiIndex.from_tuples(namespaced_edges, names=["source", "target"]),
    )

    if not return_nodes:
        return None, edges_gdf

    # Construct nodes GDF
    src_nodes = context.src_gdf.copy()
    src_nodes.index = GeoDataProcessor.wrap_layer_index(src_nodes.index, "src")
    src_nodes["node_type"] = "src"
    src_nodes["_original_index"] = context.src_gdf.index

    dst_nodes = context.dst_gdf.copy()
    dst_nodes.index = GeoDataProcessor.wrap_layer_index(dst_nodes.index, "dst")
    dst_nodes["node_type"] = "dst"
    dst_nodes["_original_index"] = context.dst_gdf.index

    nodes_gdf = pd.concat([src_nodes, dst_nodes])
    return nodes_gdf, edges_gdf


def _directed_graph_nx(context: DirectedGraphContext) -> nx.Graph:
    """
    Build directed graph outputs expressed as a NetworkX graph.

    This variant shares the same context as :func:`_directed_graph_gdf` but
    keeps the richer NetworkX representation intact for graph analytics.

    Parameters
    ----------
    context : DirectedGraphContext
        Precomputed values shared across heterogeneous builders.

    Returns
    -------
    networkx.Graph
        Directed NetworkX graph with node metadata and geometry-aware edges.
    """
    src_builder = GraphBuilder(context.src_gdf, context.metric, directed=True)
    src_builder.prepare_nodes()
    dst_builder = GraphBuilder(context.dst_gdf, context.metric, directed=True)
    dst_builder.prepare_nodes()

    src_relabel = dict(zip(context.src_ids, context.unique_src_ids, strict=False))
    dst_relabel = dict(zip(context.dst_ids, context.unique_dst_ids, strict=False))

    src_G = nx.relabel_nodes(src_builder.G, src_relabel, copy=False)
    dst_G = nx.relabel_nodes(dst_builder.G, dst_relabel, copy=False)

    nx.set_node_attributes(
        src_G, dict(zip(context.unique_src_ids, context.src_ids, strict=False)), "_original_index"
    )
    nx.set_node_attributes(src_G, "src", "node_type")
    nx.set_node_attributes(
        dst_G, dict(zip(context.unique_dst_ids, context.dst_ids, strict=False)), "_original_index"
    )
    nx.set_node_attributes(dst_G, "dst", "node_type")

    G = nx.compose(src_G, dst_G)

    relabeled_edges = [(src_relabel[u], dst_relabel[v]) for u, v in context.edges]

    # Compute edge data
    combined_coords = np.vstack([context.src_coords, context.dst_coords])
    combined_ids = context.unique_src_ids + context.unique_dst_ids

    dummy_builder = GraphBuilder(context.src_gdf, context.metric)
    dummy_builder.coords = combined_coords
    dummy_builder.node_ids = combined_ids
    dummy_builder.network_cutoff = context.network_cutoff
    dummy_builder.G = G

    dummy_builder.add_edges(relabeled_edges)

    orig_edge_index = {
        (u, v): (G.nodes[u]["_original_index"], G.nodes[v]["_original_index"]) for u, v in G.edges()
    }
    nx.set_edge_attributes(G, orig_edge_index, "_original_edge_index")

    return G


def _directed_edges(
    src_coords: npt.NDArray[np.floating],
    dst_coords: npt.NDArray[np.floating],
    src_ids: list[int],
    dst_ids: list[int],
    *,
    metric: DistanceMetric,
    method: str,
    param: float,
) -> list[tuple[int, int]]:
    """
    Generate directed edges from source to destination nodes.

    Supports both k-nearest neighbour and fixed-radius strategies while also
    accommodating Euclidean, Manhattan, and network distances.

    Parameters
    ----------
    src_coords, dst_coords : numpy.typing.NDArray[np.floating]
        Coordinate arrays for source and destination geometries.
    src_ids, dst_ids : list[int]
        Identifiers aligned with ``src_coords`` and ``dst_coords`` rows.
    metric : DistanceMetric
        Prepared metric wrapper that decides how distances are computed.
    method : str
        Either ``"knn"`` or ``"radius"`` to choose the selection logic.
    param : float
        Number of neighbours (``knn``) or distance threshold (``radius``).

    Returns
    -------
    list[tuple[int, int]]
        Selected directed edges from source to destination identifiers.
    """
    if len(src_coords) == 0 or len(dst_coords) == 0 or (method == "knn" and param <= 0):
        return []

    if metric.name == "network":
        # Per-source network distance rows instead of a dense (src+dst)^2 matrix
        src_n = len(src_coords)
        selections: list[npt.NDArray[np.intp]] = [np.empty(0, dtype=np.intp)] * src_n
        row_cutoff = None if method == "knn" else param
        for indices, row in metric._iter_network_rows(src_coords, dst_coords, cutoff=row_cutoff):
            if method == "knn":
                top = np.argsort(row)[: int(param)]
                sel = np.sort(top[row[top] < np.inf])
            else:  # radius
                sel = np.where(row <= param)[0]
            metric._remember_targets(dst_coords[sel])
            for i in indices:
                selections[i] = sel
        return [(src_ids[i], dst_ids[j]) for i in range(src_n) for j in selections[i]]

    # Euclidean / Manhattan
    p_norm = 1 if metric.name == "manhattan" else 2
    tree = cKDTree(dst_coords)
    if method == "knn":
        k = int(param)
        n_neigh = min(k, len(dst_coords))
        _, idxs = tree.query(src_coords, k=n_neigh, p=p_norm)
        idxs = idxs.reshape(len(src_coords), -1)
        edges = [(src_ids[i], dst_ids[j]) for i, neigh in enumerate(idxs) for j in neigh]
    else:  # radius
        neighbor_lists = tree.query_ball_point(src_coords, r=param, p=p_norm)
        edges = [(src_ids[i], dst_ids[j]) for i, neigh in enumerate(neighbor_lists) for j in neigh]

    return edges


def _relation_from_predicate(predicate: str | None) -> str:
    """
    Map a spatial predicate to a canonical relation label.

    This keeps downstream heterogeneous graphs consistent regardless of the
    specific predicate wording used by the caller.

    Parameters
    ----------
    predicate : str or None
        Spatial predicate such as ``"within"`` or ``"covered_by"``.

    Returns
    -------
    str
        Canonicalised relation label used as the edge key.
    """
    pred = (predicate or "covered_by").lower()
    return {"covered_by": "covers", "within": "contains", "contains": "contains"}.get(pred, pred)


def _group_nodes_empty_result(
    polygons_gdf: gpd.GeoDataFrame,
    points_gdf: gpd.GeoDataFrame,
    relation: str,
    crs: object,
    as_nx: bool,
) -> tuple[dict[str, gpd.GeoDataFrame], dict[tuple[str, str, str], gpd.GeoDataFrame]] | nx.Graph:
    """
    Return an empty heterogeneous structure.

    The helper ensures that callers always receive correctly typed containers
    even when no polygon-to-point relations satisfy the predicate.

    Parameters
    ----------
    polygons_gdf, points_gdf : geopandas.GeoDataFrame
        Polygon and point layers that would normally be connected.
    relation : str
        Canonical relation label (e.g., ``"contains"``).
    crs : object
        Coordinate reference system shared by both layers.
    as_nx : bool
        If True, convert the empty structure into a NetworkX graph.

    Returns
    -------
    tuple[dict[str, geopandas.GeoDataFrame], dict[tuple[str, str, str], geopandas.GeoDataFrame]] or networkx.DiGraph
        Either ``(nodes_dict, edges_dict)`` or an empty directed NetworkX graph.
    """
    edge_key = ("polygon", relation, "point")
    idx = pd.MultiIndex.from_tuples([], names=[polygons_gdf.index.name, points_gdf.index.name])
    empty_edges = gpd.GeoDataFrame(
        {"weight": pd.Series(dtype=float)},
        geometry=gpd.GeoSeries(dtype="geometry"),
        crs=crs,
        index=idx,
    )
    nodes_dict: dict[str, gpd.GeoDataFrame] = {"polygon": polygons_gdf, "point": points_gdf}
    edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame] = {edge_key: empty_edges}
    return (
        gdf_to_nx(nodes=nodes_dict, edges=edges_dict, directed=True)
        if as_nx
        else (nodes_dict, edges_dict)
    )


def _edges_gdf_from_pairs(
    polygons_gdf: gpd.GeoDataFrame,
    points_gdf: gpd.GeoDataFrame,
    pairs: list[tuple[Any, Any]],
    metric: DistanceMetric,
    *,
    polygon_positions: gpd.GeoSeries | None = None,
) -> gpd.GeoDataFrame:
    """
    Build an edges GeoDataFrame from ``(polygon_id, point_id)`` pairs.

    The function reuses :class:`GraphBuilder` to guarantee consistent weight
    and geometry calculations regardless of the metric configuration.

    Parameters
    ----------
    polygons_gdf, points_gdf : geopandas.GeoDataFrame
        Input layers that produced the candidate pairs.
    pairs : list[tuple[Any, Any]]
        Iterable of polygon/point index pairs that should form edges.
    metric : DistanceMetric
        Metric wrapper used to derive weights and geometries.
    polygon_positions : geopandas.GeoSeries, optional
        Optional point geometries to represent polygon nodes when computing distances.

    Returns
    -------
    geopandas.GeoDataFrame
        Edge GeoDataFrame with ``weight`` and ``geometry`` columns. The frame is
        empty when ``pairs`` does not contain any matches.
    """
    # Build a unified temporary nodes GeoDataFrame using polygon positions and point coordinates
    poly_geom = (
        polygon_positions if polygon_positions is not None else polygons_gdf.geometry.centroid
    )
    poly_nodes = gpd.GeoDataFrame(
        {"geometry": poly_geom}, geometry="geometry", crs=polygons_gdf.crs
    )
    pt_nodes = gpd.GeoDataFrame(
        {"geometry": points_gdf.geometry}, geometry="geometry", crs=points_gdf.crs
    )

    # Namespace node IDs
    poly_index = pd.MultiIndex.from_tuples([("poly", i) for i in polygons_gdf.index])
    pt_index = pd.MultiIndex.from_tuples([("pt", i) for i in points_gdf.index])
    poly_nodes.index = poly_index
    pt_nodes.index = pt_index
    temp_nodes = pd.concat([poly_nodes, pt_nodes])

    builder = GraphBuilder(temp_nodes, metric, directed=True)
    validate_gdf(nodes_gdf=temp_nodes)
    metric.validate(temp_nodes.crs)
    centroids = temp_nodes.geometry.centroid
    builder.coords = np.column_stack([centroids.x, centroids.y])
    builder.node_ids = list(temp_nodes.index)
    grouped: dict[Any, dict[Any, None]] = {}
    for u, v in pairs:
        grouped.setdefault(u, {})[v] = None
    ordered = [(u, v) for u in dict.fromkeys(polygons_gdf.index) for v in grouped.get(u, {})]
    namespaced = [(("poly", u), ("pt", v)) for u, v in ordered]
    weights, geometries = builder._compute_edge_data(namespaced)
    return gpd.GeoDataFrame(
        {"weight": weights},
        geometry=geometries,
        index=pd.MultiIndex.from_tuples(
            ordered, names=[polygons_gdf.index.name, points_gdf.index.name]
        ),
        crs=polygons_gdf.crs,
    )


def _containment_pairs(
    points_gdf: gpd.GeoDataFrame,
    polygons_gdf: gpd.GeoDataFrame,
    predicate: str,
) -> list[tuple[Any, Any]]:
    """
    Return ``(polygon_id, point_id)`` pairs using a robust spatial join.

    The extra handling preserves stable indices even when GeoDataFrames have
    custom names or when ``geopandas.sjoin`` introduces helper columns.

    Parameters
    ----------
    points_gdf : geopandas.GeoDataFrame
        Point layer that provides candidate members.
    polygons_gdf : geopandas.GeoDataFrame
        Polygon layer tested for containment relations.
    predicate : str
        Spatial predicate understood by :func:`geopandas.sjoin`.

    Returns
    -------
    list[tuple[Any, Any]]
        Matched polygon/point index pairs.
    """
    predicate_lc = (predicate or "covered_by").lower()
    id_col = polygons_gdf.index.name or "index"
    polys = polygons_gdf.reset_index()

    joined = gpd.sjoin(points_gdf, polys, how="inner", predicate=predicate_lc)
    if joined.empty:
        return []

    poly_ids_series = (
        polys.loc[joined["index_right"], id_col]
        if "index_right" in joined.columns
        else joined[id_col]
    )

    point_ids = joined.index.to_list()
    poly_ids = poly_ids_series.to_list()
    return list(zip(poly_ids, point_ids, strict=False))


def _validate_contiguity_input(gdf: gpd.GeoDataFrame, contiguity: str) -> None:
    """
    Lightweight validation for the contiguity graph public API.

    It guards expensive contiguity operations with fast, descriptive feedback
    so callers can correct their inputs before computations begin.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Input polygon layer expected by :func:`contiguity_graph`.
    contiguity : str
        Contiguity type, restricted to ``"queen"`` or ``"rook"``.

    Raises
    ------
    TypeError
        If ``gdf`` is not a GeoDataFrame instance.
    ValueError
        If ``contiguity`` is not an accepted keyword.
    """
    if not isinstance(gdf, gpd.GeoDataFrame):
        msg = (
            f"Input must be a GeoDataFrame, got {type(gdf).__name__}. "
            "Please provide a valid GeoDataFrame with polygon geometries."
        )
        raise TypeError(msg)
    if contiguity not in {"queen", "rook"}:
        msg = "Invalid contiguity type: must be 'queen' or 'rook'"
        raise ValueError(msg)


def _create_spatial_weights(
    gdf: gpd.GeoDataFrame,
    contiguity: str,
) -> libpysal.weights.W:
    """
    Create a libpysal spatial weights matrix for polygon contiguity.

    The wrapper keeps all libpysal-specific details in one place and provides
    early validation of supported contiguity keywords.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Polygon layer defining adjacency.
    contiguity : str
        Either ``"queen"`` or ``"rook"``.

    Returns
    -------
    libpysal.weights.W
        Spatial weights object keyed by polygon indices.
    """
    # Validation handled by _validate_contiguity_input

    ids = list(gdf.index)
    if contiguity.lower() == "queen":
        return libpysal.weights.Queen.from_dataframe(gdf, ids=ids)
    return libpysal.weights.Rook.from_dataframe(gdf, ids=ids)


def _generate_contiguity_edges(
    weights: libpysal.weights.W,
) -> list[EdgePair]:
    """
    Extract adjacency relationships from a spatial weights matrix.

    Converting the libpysal neighbour mapping into a deduplicated edge list
    keeps the rest of the pipeline agnostic to libpysal internals.

    Parameters
    ----------
    weights : libpysal.weights.W
        Spatial weights whose neighbours will be converted into edges.

    Returns
    -------
    list[EdgePair]
        Unique undirected edge tuples implied by the weights object.
    """
    # libpysal lists neighbours in set order, which depends on how the ids are hashed.
    # Follow the input order instead, so that results are the same in every run.
    position = {polygon_id: i for i, polygon_id in enumerate(weights.id_order)}
    return list(
        dict.fromkeys(
            tuple(sorted((src, nbr)))
            for src in weights.id_order
            for nbr in sorted(weights.neighbors[src], key=position.__getitem__)
        )
    )


def _empty_contiguity_result(
    gdf: gpd.GeoDataFrame,
    contiguity: str,
    *,
    distance_metric: str = "euclidean",
    as_nx: bool,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame] | nx.Graph:
    """
    Create an empty-but-typed result matching :func:`contiguity_graph` outputs.

    Returning typed empties simplifies downstream consumers that expect CRS,
    metadata, and column consistency even when no polygons remain.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Template polygon GeoDataFrame.
    contiguity : str
        Requested contiguity type.
    distance_metric : str, default "euclidean"
        Metric recorded on the returned graph metadata.
    as_nx : bool
        If True, return an empty NetworkX graph; otherwise return GeoDataFrames.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame] or networkx.Graph
        Empty structure that mirrors the public API contract.
    """
    if as_nx:
        empty_graph = nx.Graph()
        empty_graph.graph["crs"] = gdf.crs
        empty_graph.graph["contiguity"] = contiguity
        empty_graph.graph["distance_metric"] = distance_metric
        return empty_graph

    empty_nodes = gpd.GeoDataFrame(
        columns=gdf.columns.tolist(),
        crs=gdf.crs,
        index=gdf.index[:0],
    )
    empty_edges = gpd.GeoDataFrame(
        columns=["weight", "geometry"],
        crs=gdf.crs,
    )
    return empty_nodes, empty_edges
