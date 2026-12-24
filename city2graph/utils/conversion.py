"""Graph conversion, metadata, and validation utilities."""

# Standard library imports
import itertools
import logging
import typing
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from enum import Enum
from typing import Any

# Third-party imports
import geopandas as gpd
import networkx as nx
import pandas as pd
import rustworkx as rx
from shapely.geometry import LineString
from shapely.geometry import Point

from city2graph.base import BaseGraphConverter
from city2graph.base import GeoDataProcessor
from city2graph.base import GraphMetadata
from city2graph.base import frame_records
from city2graph.base import geometry_column_crs

__all__ = [
    "gdf_to_nx",
    "nx_to_gdf",
    "nx_to_rx",
    "rx_to_nx",
    "validate_gdf",
    "validate_nx",
]

logger = logging.getLogger("city2graph.utils")


class NxConverter(BaseGraphConverter):
    """
    Unified graph conversion engine for both homogeneous and heterogeneous graphs.

    This class provides methods to convert between GeoDataFrames and NetworkX graphs,
    supporting both homogeneous and heterogeneous graph structures. Inherits from
    BaseGraphConverter to leverage common conversion logic and validation.

    See Also
    --------
    gdf_to_nx : Convert GeoDataFrames to NetworkX graph.
    BaseGraphConverter : Base class for graph conversion.

    Examples
    --------
    >>> # Basic usage example
    >>> pass
    """

    def gdf_to_nx(
        self,
        nodes: gpd.GeoDataFrame | dict[str, gpd.GeoDataFrame] | None = None,
        edges: gpd.GeoDataFrame | dict[tuple[str, str, str], gpd.GeoDataFrame] | None = None,
    ) -> nx.Graph | nx.MultiGraph:
        """
        Convert GeoDataFrames to a NetworkX graph.

        This method serves as the main entry point for converting geospatial data,
        represented as GeoDataFrames, into a NetworkX graph. It automatically
        detects whether to create a homogeneous or heterogeneous graph based on the
        input types and dispatches to the appropriate conversion method.

        Parameters
        ----------
        nodes : geopandas.GeoDataFrame or dict[str, geopandas.GeoDataFrame], optional
            Node data. For homogeneous graphs, a single GeoDataFrame. For
            heterogeneous graphs, a dictionary mapping node type names to
            GeoDataFrames.
        edges : geopandas.GeoDataFrame or dict, optional
            Edge data. For homogeneous graphs, a single GeoDataFrame. For
            heterogeneous graphs, a dictionary mapping edge type tuples to
            GeoDataFrames.

        Returns
        -------
        networkx.Graph or networkx.MultiGraph
            A NetworkX graph object representing the spatial network.

        Raises
        ------
        ValueError
            If both nodes and edges are None.

        See Also
        --------
        nx_to_gdf : Convert a NetworkX graph back to GeoDataFrames.

        Examples
        --------
        >>> converter = NxConverter()
        >>> G_homo = converter.gdf_to_nx(nodes=nodes_gdf, edges=edges_gdf)
        >>> H_hetero = converter.gdf_to_nx(nodes=nodes_dict, edges=edges_dict)
        """
        return self.convert(nodes, edges)

    def nx_to_gdf(
        self,
        graph: nx.Graph | nx.MultiGraph,
        nodes: bool = True,
        edges: bool = True,
    ) -> (
        tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]
        | tuple[dict[str, gpd.GeoDataFrame], dict[tuple[str, str, str], gpd.GeoDataFrame]]
    ):
        """
        Convert a NetworkX graph to GeoDataFrames.

        This method reconstructs GeoDataFrames from a NetworkX graph, effectively
        reversing the `gdf_to_nx` conversion. It uses metadata stored within the
        graph to determine whether to reconstruct a homogeneous or heterogeneous
        set of GeoDataFrames and preserves spatial information by converting node
        positions back to geometries.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The NetworkX graph to convert. Expected to have metadata in `graph.graph`.
        nodes : bool, default True
            If True, reconstructs the nodes GeoDataFrame.
        edges : bool, default True
            If True, reconstructs the edges GeoDataFrame.

        Returns
        -------
        geopandas.GeoDataFrame or tuple
            The reconstructed GeoDataFrames. The return type depends on the graph structure
            (homogeneous vs heterogeneous) and the requested components (`nodes`, `edges`).

            **Homogeneous Graphs:**

            *   If ``nodes=True`` and ``edges=True``: Returns ``(nodes_gdf, edges_gdf)``
                where both are :class:`geopandas.GeoDataFrame`.
            *   If only ``nodes=True``: Returns ``nodes_gdf`` (:class:`geopandas.GeoDataFrame`).
            *   If only ``edges=True``: Returns ``edges_gdf`` (:class:`geopandas.GeoDataFrame`).

            **Heterogeneous Graphs:**

            *   Returns ``(nodes_dict, edges_dict)`` where:

                *   ``nodes_dict`` is ``dict[str, geopandas.GeoDataFrame]`` mapping node types to GeoDataFrames.
                *   ``edges_dict`` is ``dict[tuple[str, str, str], geopandas.GeoDataFrame]`` mapping edge types to GeoDataFrames.

            Note: For heterogeneous graphs, the return value is always a tuple of dictionaries,
            even if only one component is requested (the other will be an empty dict).

        See Also
        --------
        gdf_to_nx : Convert GeoDataFrames to a NetworkX graph.

        Examples
        --------
        >>> converter = NxConverter()
        >>> nodes_gdf, edges_gdf = converter.nx_to_gdf(G_homo)
        >>> nodes_dict, edges_dict = converter.nx_to_gdf(H_hetero)
        """
        return self.reconstruct(graph, nodes, edges)

    def _extract_metadata(self, graph: nx.Graph | nx.MultiGraph) -> GraphMetadata:
        """
        Extract metadata from NetworkX graph.

        This method retrieves the `GraphMetadata` object stored within the
        `graph.graph` attribute of a NetworkX graph. This metadata is crucial
        for understanding the graph's structure (e.g., homogeneous/heterogeneous,
        CRS, original node/edge types) and for reconstructing GeoDataFrames.

        Parameters
        ----------
        graph : nx.Graph or nx.MultiGraph
            The NetworkX graph from which to extract metadata. The graph is
            expected to have a `graph` attribute containing a dictionary
            from which `GraphMetadata` can be constructed.

        Returns
        -------
        GraphMetadata
            An instance of `GraphMetadata` containing the structural and
            geospatial metadata of the graph.
        """
        return GraphMetadata.from_dict(graph.graph)

    def _convert_homogeneous(
        self,
        nodes: gpd.GeoDataFrame | None,
        edges: gpd.GeoDataFrame | None,
    ) -> nx.Graph | nx.MultiGraph:
        """
        Convert homogeneous GeoDataFrames to a NetworkX graph.

        This internal method handles the specific logic for converting a single set of
        node and edge GeoDataFrames into a homogeneous NetworkX graph. It validates
        the inputs, creates the graph structure, adds nodes and edges with their
        attributes, and stores the necessary metadata for potential reconstruction.

        Parameters
        ----------
        nodes : geopandas.GeoDataFrame or None
            The GeoDataFrame containing node data.
        edges : geopandas.GeoDataFrame or None
            The GeoDataFrame containing edge data.

        Returns
        -------
        networkx.Graph or networkx.MultiGraph
            The resulting homogeneous NetworkX graph.

        Raises
        ------
        ValueError
            If the edges GeoDataFrame is None.

        See Also
        --------
        _convert_heterogeneous : Convert heterogeneous GeoDataFrames to NetworkX graph.
        gdf_to_nx : Public interface for converting GeoDataFrames to NetworkX.

        Examples
        --------
        >>> import geopandas as gpd
        >>> from shapely.geometry import Point, LineString
        >>> nodes = gpd.GeoDataFrame({'geometry': [Point(0, 0), Point(1, 1)]})
        >>> edges = gpd.GeoDataFrame({'geometry': [LineString([(0, 0), (1, 1)])]})
        >>> converter = NxConverter()
        >>> graph = converter._convert_homogeneous(nodes, edges)
        >>> graph.number_of_nodes()
        2
        """
        # Validate inputs
        nodes, edges = self._validate_homo_inputs(nodes, edges)

        # Create graph and metadata
        graph = self._create_graph()
        metadata = GraphMetadata(crs=edges.crs, is_hetero=False)

        # Add nodes
        node_lookup = None
        if nodes is not None:
            node_lookup = self._add_nodes(graph, nodes)
            metadata.node_geom_cols = geometry_column_crs(nodes)
            metadata.node_index_names = typing.cast(
                "list[str | None] | None", self._get_node_index_names(nodes)
            )

        # Add edges
        self._add_homogeneous_edges(graph, edges, node_lookup)
        metadata.edge_geom_cols = geometry_column_crs(edges)
        metadata.edge_index_names = _coerce_name_sequence(edges.index.names)

        # Store metadata
        graph.graph.update(metadata.to_dict())
        return graph

    def _validate_homo_inputs(
        self,
        nodes: gpd.GeoDataFrame | None,
        edges: gpd.GeoDataFrame | None,
    ) -> tuple[gpd.GeoDataFrame | None, gpd.GeoDataFrame]:
        """
        Validate inputs for homogeneous graph conversion.

        Checks that input GeoDataFrames are valid and consistent with each other,
        ensuring they share the same CRS and that edges are not None.

        Parameters
        ----------
        nodes : geopandas.GeoDataFrame or None
            The nodes GeoDataFrame to validate.
        edges : geopandas.GeoDataFrame or None
            The edges GeoDataFrame to validate.

        Returns
        -------
        tuple[geopandas.GeoDataFrame | None, geopandas.GeoDataFrame]
            The validated nodes and edges GeoDataFrames.
        """
        nodes = self.processor.validate_gdf(nodes, allow_empty=True)
        edges = _validate_edge_frame(self.processor, edges, allow_empty=True)
        # mypy: ensure edges is GeoDataFrame
        if edges is None:
            msg = "Edges GeoDataFrame cannot be None"
            raise ValueError(msg)

        self.processor.ensure_crs_consistency(nodes, edges)
        return nodes, edges

    def _create_graph(self) -> nx.Graph | nx.MultiGraph:
        """
        Create an empty graph of the configured type.

        The ``multigraph`` and ``directed`` options select one of the four
        NetworkX graph classes.

        Returns
        -------
        networkx.Graph or networkx.MultiGraph
            The empty graph.
        """
        if self.multigraph:
            return nx.MultiDiGraph() if self.directed else nx.MultiGraph()
        return nx.DiGraph() if self.directed else nx.Graph()

    def _get_node_index_names(self, nodes: gpd.GeoDataFrame) -> list[str | None]:
        """
        Get node index names as a list of strings.

        Extracts index names from the GeoDataFrame, handling both MultiIndex
        and standard Index cases.

        Parameters
        ----------
        nodes : geopandas.GeoDataFrame
            The nodes GeoDataFrame.

        Returns
        -------
        list[str | None]
            A list of index names.
        """
        if isinstance(nodes.index, pd.MultiIndex):
            return [str(name) for name in nodes.index.names]
        return [str(nodes.index.name) if nodes.index.name is not None else "index"]

    def _convert_heterogeneous(
        self,
        nodes_dict: dict[str, gpd.GeoDataFrame] | None,
        edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame] | None,
    ) -> nx.Graph | nx.MultiGraph:
        """
        Convert heterogeneous GeoDataFrames to a NetworkX graph.

        This internal method handles the logic for converting dictionaries of typed
        node and edge GeoDataFrames into a single, unified NetworkX graph. It adds
        nodes and edges with type information as attributes and stores comprehensive
        metadata to support reconstruction of the typed structure.

        Parameters
        ----------
        nodes_dict : dict[str, geopandas.GeoDataFrame] or None
            A dictionary mapping node type names to their GeoDataFrames.
        edges_dict : dict[tuple[str, str, str], geopandas.GeoDataFrame] or None
            A dictionary mapping edge type tuples to their GeoDataFrames.

        Returns
        -------
        networkx.Graph or networkx.MultiGraph
            The resulting heterogeneous NetworkX graph with typed nodes and edges.

        See Also
        --------
        _convert_homogeneous : Convert homogeneous GeoDataFrames to NetworkX graph.
        gdf_to_nx : Public interface for converting GeoDataFrames to NetworkX.

        Examples
        --------
        >>> import geopandas as gpd
        >>> import pandas as pd
        >>> from shapely.geometry import Point, LineString
        >>> nodes_dict = {
        ...     'building': gpd.GeoDataFrame({'geometry': [Point(0, 0)]}),
        ...     'street': gpd.GeoDataFrame({'geometry': [Point(1, 1)]}),
        ... }
        >>> edges_dict = {('building', 'connects', 'street'): gpd.GeoDataFrame(
        ...     {'geometry': [LineString([(0, 0), (1, 1)])]},
        ...     index=pd.MultiIndex.from_tuples([(0, 0)]),
        ... )}
        >>> converter = NxConverter()
        >>> graph = converter._convert_heterogeneous(nodes_dict, edges_dict)
        >>> graph.number_of_nodes()
        2
        """
        # Validate inputs
        self._validate_hetero_inputs(nodes_dict, edges_dict)

        nodes_dict = nodes_dict or {}
        edges_dict = edges_dict or {}

        # Create graph and metadata
        graph = self._create_graph()
        metadata = GraphMetadata(is_hetero=True)

        if nodes_dict:
            metadata.crs = next(iter(nodes_dict.values())).crs
            metadata.node_types = list(nodes_dict)
            metadata.node_geom_cols = {
                node_type: geometry_column_crs(gdf) for node_type, gdf in nodes_dict.items()
            }
            metadata.node_index_names = {
                node_type: self._get_node_index_names(gdf) for node_type, gdf in nodes_dict.items()
            }

        if edges_dict:
            if not metadata.crs:
                metadata.crs = next(iter(edges_dict.values())).crs
            metadata.edge_types = list(edges_dict)
            metadata.edge_geom_cols = {
                edge_type: geometry_column_crs(gdf) for edge_type, gdf in edges_dict.items()
            }
            metadata.edge_index_names = {
                edge_type: _coerce_name_sequence(gdf.index.names)
                for edge_type, gdf in edges_dict.items()
            }

        # Add nodes and edges
        node_lookups = {
            node_type: self._add_nodes(graph, gdf, node_type)
            for node_type, gdf in nodes_dict.items()
        }
        for edge_type, gdf in edges_dict.items():
            self._add_heterogeneous_edges(graph, gdf, edge_type, node_lookups)

        # Store metadata
        graph.graph.update(metadata.to_dict())
        return graph

    def _validate_hetero_inputs(
        self,
        nodes_dict: dict[str, gpd.GeoDataFrame] | None,
        edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame] | None,
    ) -> None:
        """
        Validate inputs for heterogeneous graph conversion.

        Ensures that all provided node and edge GeoDataFrames are valid and
        contain the expected geometry types.

        Parameters
        ----------
        nodes_dict : dict[str, geopandas.GeoDataFrame] or None
            Dictionary of node GeoDataFrames.
        edges_dict : dict[tuple[str, str, str], geopandas.GeoDataFrame] or None
            Dictionary of edge GeoDataFrames.
        """
        if nodes_dict is not None:
            for node_type, node_gdf in nodes_dict.items():
                nodes_dict[node_type] = self.processor.validate_gdf(node_gdf, allow_empty=True)

        if edges_dict is not None:
            for edge_type, edge_gdf in edges_dict.items():
                edges_dict[edge_type] = _validate_edge_frame(
                    self.processor, edge_gdf, allow_empty=True
                )

    def _add_nodes(
        self,
        graph: nx.Graph | nx.MultiGraph,
        nodes_gdf: gpd.GeoDataFrame,
        node_type: str | None = None,
    ) -> dict[Any, int]:
        """
        Add the nodes of one GeoDataFrame to the graph.

        Nodes are numbered consecutively after those already in the graph, which
        keeps identifiers unique across the types of a heterogeneous graph. The
        centroid gives the position, and the original index is kept as an attribute.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The NetworkX graph to which the nodes will be added.
        nodes_gdf : geopandas.GeoDataFrame
            The GeoDataFrame containing the node data to add.
        node_type : str, optional
            The type of the nodes being added, for heterogeneous graphs.

        Returns
        -------
        dict[Any, int]
            Graph node identifier for each original index value.
        """
        centroids = self.processor.compute_centroids(nodes_gdf)
        node_data = nodes_gdf if self.keep_geom else nodes_gdf.drop(columns=nodes_gdf.geometry.name)
        type_attr = {} if node_type is None else {"node_type": node_type}
        offset = graph.number_of_nodes()

        nodes_to_add = (
            (
                node_id,
                {
                    **attrs,
                    **type_attr,
                    "_original_index": orig_idx,
                    "pos": (centroid.x, centroid.y),
                },
            )
            for node_id, (orig_idx, attrs, centroid) in enumerate(
                zip(nodes_gdf.index, frame_records(node_data), centroids, strict=False),
                start=offset,
            )
        )
        graph.add_nodes_from(nodes_to_add)

        return {
            orig_idx: node_id
            for node_id, orig_idx in enumerate(nodes_gdf.index, start=offset)
            if orig_idx is not None
        }

    def _add_homogeneous_edges(
        self,
        graph: nx.Graph | nx.MultiGraph,
        edges_gdf: gpd.GeoDataFrame,
        node_lookup: dict[Any, int] | None,
    ) -> None:
        """
        Add homogeneous edges to the graph.

        This method adds edges from a GeoDataFrame to the NetworkX graph. It maps
        the edge geometries to the corresponding nodes in the graph, either by using
        a pre-existing node-to-coordinate mapping or by creating nodes from the edge
        endpoints if no nodes GeoDataFrame is provided. All attributes from the
        edges GeoDataFrame are carried over to the graph edges.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The NetworkX graph to which the edges will be added.
        edges_gdf : geopandas.GeoDataFrame
            The GeoDataFrame containing the edge data.
        node_lookup : dict[Any, int] or None
            Graph node identifier for each original node index value, or None
            when no nodes GeoDataFrame is provided.
        """
        if edges_gdf.empty:
            return

        # Explicit endpoint IDs define connectivity when nodes are supplied.
        # Geometry is a fallback only when an endpoint index is unavailable.
        has_endpoint_ids = (
            node_lookup is not None
            and isinstance(edges_gdf.index, pd.MultiIndex)
            and edges_gdf.index.nlevels >= 2
        )
        if has_endpoint_ids or _edges_lack_geometry(edges_gdf):
            self._add_homogeneous_edges_by_index(graph, edges_gdf, node_lookup or {})
            return

        # Create node mapping (either from existing nodes or from edge coordinates)
        if graph.number_of_nodes() > 0:
            coord_to_node = {
                node_data["pos"]: node_id for node_id, node_data in graph.nodes(data=True)
            }
        else:
            # Extract unique coordinates from edges and add them as nodes
            start_coords = self.processor.extract_coordinates(edges_gdf, start=True)
            end_coords = self.processor.extract_coordinates(edges_gdf, start=False)
            all_coords = pd.concat([start_coords, end_coords]).unique()

            nodes_to_add = ((coord, {"pos": coord}) for coord in all_coords)
            graph.add_nodes_from(nodes_to_add)

            # For implicit nodes, the ID is the coordinate itself
            coord_to_node = {coord: coord for coord in all_coords}

        # Map edge endpoints to node IDs
        start_coords = self.processor.extract_coordinates(edges_gdf, start=True)
        end_coords = self.processor.extract_coordinates(edges_gdf, start=False)

        u_nodes = start_coords.map(coord_to_node)
        v_nodes = end_coords.map(coord_to_node)

        self._create_edge_list(graph, u_nodes, v_nodes, edges_gdf)

    def _add_homogeneous_edges_by_index(
        self,
        graph: nx.Graph | nx.MultiGraph,
        edges_gdf: gpd.GeoDataFrame,
        node_lookup: dict[Any, int],
    ) -> None:
        """
        Add homogeneous edges by mapping the edge index to node identifiers.

        Used when the edges GeoDataFrame carries no geometry (e.g. built with
        ``compute_edge_geometry=False``), so endpoints cannot be matched by
        coordinates. The first two levels of the edge index are matched
        against the original index of the nodes already in the graph,
        mirroring the heterogeneous conversion path.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The NetworkX graph to which the edges will be added.
        edges_gdf : geopandas.GeoDataFrame
            The GeoDataFrame containing the edge data, indexed by a
            ``(source, target)`` MultiIndex of node identifiers.
        node_lookup : dict[Any, int]
            Graph node identifier for each original node index value.
        """
        if not isinstance(edges_gdf.index, pd.MultiIndex) or edges_gdf.index.nlevels < 2:
            logger.warning(
                "Could not map %d edges without geometry: a (source, target) "
                "MultiIndex is required",
                len(edges_gdf),
            )
            return

        src_indices = edges_gdf.index.get_level_values(0)
        dst_indices = edges_gdf.index.get_level_values(1)
        u_nodes = pd.Series(src_indices, index=edges_gdf.index).map(node_lookup)
        v_nodes = pd.Series(dst_indices, index=edges_gdf.index).map(node_lookup)

        unmapped = self._create_edge_list(graph, u_nodes, v_nodes, edges_gdf)
        if unmapped:
            logger.warning("Could not find nodes for %d edges by endpoint ID", unmapped)

    def _add_heterogeneous_edges(
        self,
        graph: nx.Graph | nx.MultiGraph,
        edges_gdf: gpd.GeoDataFrame,
        edge_type: tuple[str, str, str],
        node_lookups: dict[str, dict[Any, int]],
    ) -> None:
        """
        Add the edges of one type to a heterogeneous graph.

        The first two levels of the edge index are matched against the original
        index of the source and target node types. Edges with an unknown endpoint
        are skipped with a warning.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The graph to add edges to.
        edges_gdf : geopandas.GeoDataFrame
            The GeoDataFrame containing the edge data.
        edge_type : tuple[str, str, str]
            The type of the edges (source_type, relation_type, target_type).
        node_lookups : dict[str, dict[Any, int]]
            Graph node identifier for each original index value, by node type.
        """
        src_type, _, dst_type = edge_type

        # Map edge indices to node IDs
        src_indices = edges_gdf.index.get_level_values(0)
        dst_indices = edges_gdf.index.get_level_values(1)
        u_nodes = pd.Series(src_indices, index=edges_gdf.index).map(
            node_lookups.get(src_type, {}),
        )
        v_nodes = pd.Series(dst_indices, index=edges_gdf.index).map(
            node_lookups.get(dst_type, {}),
        )

        unmapped = self._create_edge_list(graph, u_nodes, v_nodes, edges_gdf, edge_type)
        if unmapped:
            logger.warning(
                "Could not find nodes for %d edges of type %s",
                unmapped,
                edge_type,
            )

    def _create_edge_list(
        self,
        graph: nx.Graph | nx.MultiGraph,
        u_nodes: pd.Series,
        v_nodes: pd.Series,
        edges_gdf: gpd.GeoDataFrame,
        edge_type: str | tuple[str, str, str] | None = None,
    ) -> int:
        """
        Create and add a list of edges to the graph.

        This helper function constructs a list of edges with their attributes and adds
        them to the graph in a single, efficient operation. It handles both regular
        graphs and multigraphs by including edge keys where appropriate. It also
        attaches the original edge index and type information as attributes.
        Edges with a missing endpoint are skipped.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The graph to which the edges will be added.
        u_nodes : pandas.Series
            A Series of source node identifiers, missing where unknown.
        v_nodes : pandas.Series
            A Series of target node identifiers, missing where unknown.
        edges_gdf : geopandas.GeoDataFrame
            The GeoDataFrame containing the edge data and attributes.
        edge_type : str or tuple, optional
            The type of the edges being added, for heterogeneous graphs.

        Returns
        -------
        int
            The number of skipped edges.
        """
        valid_mask = u_nodes.notna() & v_nodes.notna()
        u_nodes = u_nodes[valid_mask]
        v_nodes = v_nodes[valid_mask]
        edges_gdf = edges_gdf[valid_mask]

        attrs_df = edges_gdf if self.keep_geom else edges_gdf.drop(columns=edges_gdf.geometry.name)
        edge_attrs = frame_records(attrs_df)

        if (
            isinstance(graph, nx.MultiGraph)
            and isinstance(edges_gdf.index, pd.MultiIndex)
            and edges_gdf.index.nlevels >= 2  # Check for at least u, v
        ):
            self._add_multigraph_edges(
                graph,
                u_nodes,
                v_nodes,
                edges_gdf,
                edge_attrs,
                edge_type,
            )
        else:
            self._add_simple_graph_edges(
                graph,
                u_nodes,
                v_nodes,
                edges_gdf,
                edge_attrs,
                edge_type,
            )

        return int((~valid_mask).sum())

    def _add_multigraph_edges(
        self,
        graph: nx.MultiGraph,
        u_nodes: pd.Series,
        v_nodes: pd.Series,
        edges_gdf: gpd.GeoDataFrame,
        edge_attrs: Iterable[dict[str, Any]],
        edge_type: str | tuple[str, str, str] | None,
    ) -> None:
        """
        Add edges to a MultiGraph with keys.

        This helper iterates through the edge data and adds edges to the MultiGraph,
        ensuring that edge keys are preserved or generated correctly.

        Parameters
        ----------
        graph : networkx.MultiGraph
            The MultiGraph to add edges to.
        u_nodes : pandas.Series
            Series of source node identifiers.
        v_nodes : pandas.Series
            Series of target node identifiers.
        edges_gdf : geopandas.GeoDataFrame
            The GeoDataFrame containing edge data.
        edge_attrs : list[dict[str, Any]]
            List of dictionaries containing edge attributes.
        edge_type : str or tuple, optional
            The type of the edges being added.
        """
        keys: Iterable[Any] = (
            edges_gdf.index.get_level_values(2)
            if edges_gdf.index.nlevels == 3
            else range(len(edges_gdf))
        )
        if graph.number_of_edges() > 0:
            keys = self._replace_taken_keys(graph, u_nodes, v_nodes, list(keys))
        edges_to_add_multi = (
            (
                u,
                v,
                k,
                {
                    **attrs,
                    "_original_edge_index": orig_idx,
                    **({"edge_type": edge_type} if edge_type else {}),
                },
            )
            for u, v, k, orig_idx, attrs in zip(
                u_nodes,
                v_nodes,
                keys,
                edges_gdf.index,
                edge_attrs,
                strict=True,
            )
        )
        graph.add_edges_from(edges_to_add_multi)

    @staticmethod
    def _replace_taken_keys(
        graph: nx.MultiGraph, u_nodes: pd.Series, v_nodes: pd.Series, keys: list[Any]
    ) -> list[Any]:
        """
        Replace the keys that edges of other types already use.

        Keys only identify edges within their own type, so edges of two types
        between the same nodes can share one. NetworkX would then overwrite
        the first edge with the second. Other keys are kept.

        Parameters
        ----------
        graph : networkx.MultiGraph
            Graph that holds the edges of the types added before.
        u_nodes : pandas.Series
            Series of source node identifiers.
        v_nodes : pandas.Series
            Series of target node identifiers.
        keys : list[Any]
            Key of each edge within its type.

        Returns
        -------
        list[Any]
            Key of each edge in the graph.
        """
        own_keys = set(keys)
        unused = (key for key in itertools.count(len(keys)) if key not in own_keys)
        replaced: dict[tuple[Any, Any], int] = {}
        result = []
        for u, v, key in zip(u_nodes, v_nodes, keys, strict=True):
            # NetworkX itself chooses a new key for None.
            if key is None or not graph.has_edge(u, v, key):
                result.append(key)
                continue
            # Rows with the same key and nodes remain one edge, as within a single type.
            edge = ((u, v) if graph.is_directed() else frozenset((u, v)), key)
            if edge not in replaced:
                replaced[edge] = next(new for new in unused if not graph.has_edge(u, v, new))
            result.append(replaced[edge])
        return result

    def _add_simple_graph_edges(
        self,
        graph: nx.Graph | nx.MultiGraph,
        u_nodes: pd.Series,
        v_nodes: pd.Series,
        edges_gdf: gpd.GeoDataFrame,
        edge_attrs: Iterable[dict[str, Any]],
        edge_type: str | tuple[str, str, str] | None,
    ) -> None:
        """
        Add edges to a Graph or MultiGraph without explicit keys.

        This helper iterates through the edge data and adds edges to the graph.
        It handles the assignment of attributes and the original edge index.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The graph to add edges to.
        u_nodes : pandas.Series
            Series of source node identifiers.
        v_nodes : pandas.Series
            Series of target node identifiers.
        edges_gdf : geopandas.GeoDataFrame
            The GeoDataFrame containing edge data.
        edge_attrs : list[dict[str, Any]]
            List of dictionaries containing edge attributes.
        edge_type : str or tuple, optional
            The type of the edges being added.
        """
        edges_to_add_simple = (
            (
                u,
                v,
                {
                    **attrs,
                    "_original_edge_index": orig_idx,
                    **({"edge_type": edge_type} if edge_type else {}),
                },
            )
            for u, v, orig_idx, attrs in zip(
                u_nodes,
                v_nodes,
                edges_gdf.index,
                edge_attrs,
                strict=True,
            )
        )
        graph.add_edges_from(edges_to_add_simple)

    def _reconstruct_homogeneous(
        self,
        graph: nx.Graph | nx.MultiGraph,
        metadata: "GraphMetadata",
        nodes: bool = True,
        edges: bool = True,
        additional_node_cols: list[str] | None = None,  # noqa: ARG002
        additional_edge_cols: list[str] | None = None,  # noqa: ARG002
    ) -> tuple[gpd.GeoDataFrame | None, gpd.GeoDataFrame | None] | gpd.GeoDataFrame:
        """
        Reconstruct homogeneous GeoDataFrames from a NetworkX graph.

        This internal method handles the logic for converting a homogeneous NetworkX
        graph back into node and edge GeoDataFrames. It uses the graph's metadata
        to correctly reconstruct geometries, attributes, and indices.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The homogeneous NetworkX graph to reconstruct.
        metadata : GraphMetadata
            The metadata object containing information for reconstruction.
        nodes : bool, default True
            Whether to reconstruct the nodes GeoDataFrame.
        edges : bool, default True
            Whether to reconstruct the edges GeoDataFrame.
        additional_node_cols : list[str] or None, optional
            Additional columns to extract. Not used in this implementation.
        additional_edge_cols : list[str] or None, optional
            Additional columns to extract. Not used in this implementation.

        Returns
        -------
        tuple[geopandas.GeoDataFrame | None, geopandas.GeoDataFrame | None] or geopandas.GeoDataFrame
            A tuple of (nodes_gdf, edges_gdf), or a single GeoDataFrame if only one
            is requested.
        """
        result: list[gpd.GeoDataFrame] = []

        if nodes:
            nodes_gdf = self._create_nodes_gdf(graph, metadata)
            result.append(nodes_gdf)

        if edges:
            edges_gdf = self._create_edges_gdf(graph, metadata)
            result.append(edges_gdf)

        if len(result) == 1:
            return result[0]
        return (result[0], result[1])

    def _reconstruct_heterogeneous(
        self,
        graph: nx.Graph | nx.MultiGraph,
        metadata: "GraphMetadata",
        nodes: bool = True,
        edges: bool = True,
        additional_node_cols: dict[str, list[str]] | None = None,  # noqa: ARG002
        additional_edge_cols: dict[str, list[str]] | None = None,  # noqa: ARG002
    ) -> tuple[dict[str, gpd.GeoDataFrame], dict[tuple[str, str, str], gpd.GeoDataFrame]]:
        """
        Reconstruct heterogeneous GeoDataFrames from a NetworkX graph.

        This internal method handles the complex logic of converting a NetworkX graph
        with typed nodes and edges back into separate, typed GeoDataFrames. It uses
        the graph's extensive metadata to split the nodes and edges by their type
        and reconstruct each GeoDataFrame with its correct attributes, geometry,
        and index.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The heterogeneous NetworkX graph to reconstruct.
        metadata : GraphMetadata
            The metadata object containing type and index information.
        nodes : bool, default True
            Whether to reconstruct the node GeoDataFrames.
        edges : bool, default True
            Whether to reconstruct the edge GeoDataFrames.
        additional_node_cols : dict[str, list[str]] or None, optional
            Additional columns to extract. Not used in this implementation.
        additional_edge_cols : dict[str, list[str]] or None, optional
            Additional columns to extract. Not used in this implementation.

        Returns
        -------
        tuple[dict[str, gpd.GeoDataFrame], dict[tuple[str, str, str], gpd.GeoDataFrame]]
            A tuple containing a dictionary of node GeoDataFrames and a dictionary
            of edge GeoDataFrames.
        """
        nodes_dict = {}
        edges_dict = {}

        # Names that are not recorded by type do not apply to any single type
        if not isinstance(metadata.node_index_names, dict):
            metadata.node_index_names = None
        if not isinstance(metadata.edge_index_names, dict):
            metadata.edge_index_names = None

        if nodes:
            nodes_dict = {
                node_type: self._create_nodes_gdf(graph, metadata, node_type)
                for node_type in metadata.node_types
            }

        if edges:
            edges_dict = {
                edge_type: self._create_edges_gdf(graph, metadata, edge_type)
                for edge_type in metadata.edge_types
            }

        return nodes_dict, edges_dict

    def _create_nodes_gdf(
        self,
        graph: nx.Graph | nx.MultiGraph,
        metadata: "GraphMetadata",
        node_type: str | None = None,
    ) -> gpd.GeoDataFrame:
        """
        Create a nodes GeoDataFrame from a NetworkX graph.

        Covers all nodes of a homogeneous graph, or the nodes of one type of a
        heterogeneous graph. Geometries, attributes and the original index are
        restored from the node attributes and the metadata.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The NetworkX graph.
        metadata : GraphMetadata
            The metadata for reconstruction.
        node_type : str, optional
            The node type to extract from a heterogeneous graph.

        Returns
        -------
        geopandas.GeoDataFrame
            The reconstructed nodes GeoDataFrame.
        """
        node_data = {
            node: attrs
            for node, attrs in graph.nodes(data=True)
            if node_type is None or attrs.get("node_type") == node_type
        }
        records, original_indices = self._create_node_records(node_data)

        # The type is implicit in the dictionary key of a heterogeneous result
        if node_type is not None:
            for record in records:
                record.pop("node_type", None)

        index_names = _resolve_index_names(typing.cast("Any", metadata.node_index_names), node_type)
        index = self._build_node_index(original_indices, index_names)
        return _records_to_gdf(records, index, metadata.node_geom_cols, metadata.crs, node_type)

    def _create_node_records(
        self,
        node_data: dict[object, dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[Any]]:
        """
        Create node records and extract original indices.

        Iterates through node data to separate attributes for the GeoDataFrame
        from the original indices needed for reconstruction.

        Parameters
        ----------
        node_data : dict[object, dict[str, Any]]
            Dictionary mapping node IDs to their attributes.

        Returns
        -------
        tuple[list[dict[str, Any]], list[Any]]
            A tuple containing a list of attribute dictionaries and a list of
            original indices.
        """
        original_indices = [attrs.get("_original_index", nid) for nid, attrs in node_data.items()]

        records = [
            {
                **{k: v for k, v in attrs.items() if k not in ["pos", "_original_index"]},
                "geometry": attrs["geometry"]
                if "geometry" in attrs and attrs["geometry"] is not None
                else (Point(attrs["pos"]) if "pos" in attrs else None),
            }
            for nid, attrs in node_data.items()
        ]
        return records, original_indices

    def _build_node_index(
        self,
        original_indices: list[object],
        index_names: Sequence[str | None] | None,
    ) -> pd.Index | pd.MultiIndex:
        """
        Build pandas Index or MultiIndex for nodes.

        Constructs the appropriate pandas Index based on the original indices
        and provided index names, handling MultiIndex creation if necessary.

        Parameters
        ----------
        original_indices : list[object]
            List of original node indices.
        index_names : Sequence[str | None] or None
            Names for the index levels.

        Returns
        -------
        pandas.Index or pandas.MultiIndex
            The reconstructed index.
        """
        if index_names and len(index_names) > 1:
            tuple_indices = [
                tuple(idx) if isinstance(idx, (list, tuple)) else (idx,) for idx in original_indices
            ]
            return pd.MultiIndex.from_tuples(tuple_indices, names=list(index_names))

        name = index_names[0] if index_names else None
        return pd.Index(original_indices, name=name)

    def _create_edges_gdf(
        self,
        graph: nx.Graph | nx.MultiGraph,
        metadata: "GraphMetadata",
        edge_type: tuple[str, str, str] | None = None,
    ) -> gpd.GeoDataFrame:
        """
        Create an edges GeoDataFrame from a NetworkX graph.

        Covers all edges of a homogeneous graph, or the edges of one type of a
        heterogeneous graph. Missing geometries are drawn as straight lines
        between node positions, and the original index is restored.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The NetworkX graph.
        metadata : GraphMetadata
            The metadata for reconstruction.
        edge_type : tuple[str, str, str], optional
            The edge type to extract from a heterogeneous graph.

        Returns
        -------
        geopandas.GeoDataFrame
            The reconstructed edges GeoDataFrame.
        """
        records, original_indices = self._create_edge_records(graph, edge_type)
        if not records:
            return gpd.GeoDataFrame({"geometry": []}, crs=metadata.crs)

        index_names = _resolve_index_names(typing.cast("Any", metadata.edge_index_names), edge_type)
        index = self._build_edge_index(original_indices, index_names)
        return _records_to_gdf(records, index, metadata.edge_geom_cols, metadata.crs, edge_type)

    def _create_edge_records(
        self,
        graph: nx.Graph | nx.MultiGraph,
        edge_type: tuple[str, str, str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[Any]]:
        """
        Create edge records and extract original indices.

        Iterates through graph edges to extract attributes and geometries,
        handling both simple and multi-graphs, and filtering by edge type if specified.

        Parameters
        ----------
        graph : networkx.Graph or networkx.MultiGraph
            The graph to extract edges from.
        edge_type : tuple[str, str, str], optional
            The specific edge type to filter for in heterogeneous graphs.

        Returns
        -------
        tuple[list[dict[str, Any]], list[Any]]
            A tuple containing:
            - A list of dictionaries representing edge attributes.
            - A list of original edge indices.
        """
        edge_view = (
            graph.edges(data=True, keys=True)
            if isinstance(graph, nx.MultiGraph)
            else graph.edges(data=True)
        )

        records = []
        original_indices = []
        for *edge_id, attrs in edge_view:
            if edge_type and attrs.get("edge_type") != edge_type:
                continue

            u, v = edge_id[:2]
            original_indices.append(attrs.get("_original_edge_index", tuple(edge_id)))

            geom = attrs.get("geometry")
            if geom is None and "pos" in graph.nodes[u] and "pos" in graph.nodes[v]:
                geom = LineString([graph.nodes[u]["pos"], graph.nodes[v]["pos"]])

            records.append(
                {
                    **{
                        k: v
                        for k, v in attrs.items()
                        if k not in ["_original_edge_index", "full_edge_type"]
                    },
                    "geometry": geom,
                },
            )
        return records, original_indices

    def _build_edge_index(
        self,
        original_indices: list[object],
        index_names: Sequence[str | None] | None,
    ) -> pd.Index | pd.MultiIndex:
        """
        Build pandas Index or MultiIndex for edges.

        Constructs the appropriate pandas Index for edges, handling MultiIndex
        tuples and assigning names from metadata.

        Parameters
        ----------
        original_indices : list[Any]
            List of original edge indices.
        index_names : list[str] or dict or None
            Names for the index levels.

        Returns
        -------
        pandas.Index or pandas.MultiIndex
            The reconstructed index.
        """
        if not original_indices:
            return pd.Index([])

        index: pd.Index | pd.MultiIndex

        # Handle MultiIndex
        if isinstance(original_indices[0], (tuple, list)):
            # Ensure all elements are properly converted to tuples
            tuple_indices = [
                tuple(idx) if isinstance(idx, list) else idx for idx in original_indices
            ]
            index = pd.MultiIndex.from_tuples(typing.cast("list[tuple[Any, ...]]", tuple_indices))
        else:
            index = pd.Index(original_indices)

        # Restore index names
        if index_names and hasattr(index, "names"):
            index.names = list(index_names)

        return index


def _records_to_gdf(
    records: list[dict[str, Any]],
    index: pd.Index | pd.MultiIndex,
    columns: dict[Any, Any] | list[str],
    crs: Any,  # noqa: ANN401
    graph_type: str | tuple[str, str, str] | None = None,
) -> gpd.GeoDataFrame:
    """
    Build the GeoDataFrame of one node or edge type from attribute records.

    Graph attributes hold plain shapely objects, so the type and CRS of the
    recorded geometry columns are lost until they are converted back.

    Parameters
    ----------
    records : list[dict[str, Any]]
        Attributes of each row.
    index : pandas.Index or pandas.MultiIndex
        Index of the rows.
    columns : dict or list[str]
        CRS keyed by geometry column name, or a list of names that all use
        ``crs``. Heterogeneous graphs nest the dictionary by type; those from
        earlier versions carry no such record.
    crs : Any
        CRS of the active ``geometry`` column.
    graph_type : str or tuple[str, str, str], optional
        Node or edge type of the records, for heterogeneous graphs.

    Returns
    -------
    geopandas.GeoDataFrame
        The rebuilt GeoDataFrame.
    """
    # Naming the geometry column rejects values that are not geometries, which
    # homogeneous graphs without a CRS may hold under that name.
    gdf = gpd.GeoDataFrame(
        records or {"geometry": []},
        geometry=None if graph_type is None else "geometry",
        index=index,
        crs=crs,
    )
    if graph_type is not None:
        columns = columns.get(graph_type, {}) if isinstance(columns, dict) else {}
    for col in columns:
        if col in gdf.columns:
            own_crs = columns[col] if isinstance(columns, dict) and col != "geometry" else crs
            gdf[col] = gpd.GeoSeries(gdf[col], crs=own_crs)
    return gdf


def _edges_lack_geometry(edges: gpd.GeoDataFrame | None) -> bool:
    """
    Check whether an edges GeoDataFrame carries no geometry at all.

    Edge frames built without geometry (e.g. with
    ``compute_edge_geometry=False``) hold ``None`` in every row of the
    geometry column. Such frames must bypass geometry validation and have
    their endpoints resolved from the edge index instead.

    Parameters
    ----------
    edges : geopandas.GeoDataFrame or None
        The edges GeoDataFrame to inspect.

    Returns
    -------
    bool
        True if ``edges`` is a non-empty GeoDataFrame whose geometry values
        are all missing.
    """
    return (
        isinstance(edges, gpd.GeoDataFrame)
        and not edges.empty
        and bool(edges.geometry.isna().all())
    )


def _validate_edge_frame(
    processor: GeoDataProcessor,
    edges: gpd.GeoDataFrame | None,
    allow_empty: bool = True,
) -> gpd.GeoDataFrame | None:
    """
    Validate a homogeneous edges GeoDataFrame, tolerating absent geometry.

    Edges without any geometry (e.g. built with
    ``compute_edge_geometry=False``) skip geometry validation, which would
    drop every row; their endpoints are resolved from the edge index instead.

    Parameters
    ----------
    processor : GeoDataProcessor
        The processor performing the geometry validation.
    edges : geopandas.GeoDataFrame or None
        The edges GeoDataFrame to validate.
    allow_empty : bool, default True
        Whether to allow an empty GeoDataFrame.

    Returns
    -------
    geopandas.GeoDataFrame or None
        The validated edges GeoDataFrame, or None if input was None.
    """
    if _edges_lack_geometry(edges):
        return edges
    return processor.validate_gdf(
        edges,
        ["LineString", "MultiLineString"],
        allow_empty=allow_empty,
    )


def _normalize_index_name(name: object) -> str | None:
    """
    Normalize an index name to a string or None.

    Ensures that index names are consistently represented as strings, converting
    None to None and other types to their string representation.

    Parameters
    ----------
    name : object
        The index name to normalize.

    Returns
    -------
    str or None
        The normalized index name.
    """
    return None if name is None else str(name)


def _coerce_name_sequence(
    names: Sequence[str | None] | str | None,
) -> list[str | None] | None:
    """
    Convert various index name formats into a normalized list.

    Handles single strings, lists of strings, or None, ensuring the output is
    always a list of normalized strings or None.

    Parameters
    ----------
    names : Sequence[str | None] | str | None
        The index names to coerce.

    Returns
    -------
    list[str | None] or None
        A list of normalized index names.
    """
    if names is None:
        return None
    if isinstance(names, str):
        return [_normalize_index_name(names)]
    return [_normalize_index_name(name) for name in names]


def _resolve_index_names(
    names: Sequence[str | None] | dict[object, Sequence[str | None] | None] | str | None,
    key: object | None = None,
) -> list[str | None] | None:
    """
    Resolve index names from metadata, handling dict/list/str inputs uniformly.

    Retrieves the appropriate index names based on the provided key if the input
    is a dictionary, or processes the input directly if it's a sequence or string.

    Parameters
    ----------
    names : Sequence | dict | str | None
        The index names or metadata structure.
    key : object, optional
        The key to look up if names is a dictionary.

    Returns
    -------
    list[str | None] or None
        The resolved list of index names.
    """
    if names is None:
        return None
    if isinstance(names, dict):
        target = names.get(key) if key is not None else next(iter(names.values()), None)
        return _coerce_name_sequence(target)
    return _coerce_name_sequence(names)


def gdf_to_nx(
    nodes: gpd.GeoDataFrame | dict[str, gpd.GeoDataFrame] | None = None,
    edges: gpd.GeoDataFrame | dict[tuple[str, str, str], gpd.GeoDataFrame] | None = None,
    keep_geom: bool = True,
    multigraph: bool = False,
    directed: bool = False,
) -> nx.Graph | nx.MultiGraph | nx.DiGraph | nx.MultiDiGraph:
    """
    Convert GeoDataFrames of nodes and edges to a NetworkX graph.

    This function provides a high-level interface to convert geospatial data,
    represented as GeoDataFrames, into a NetworkX graph. It supports both
    homogeneous and heterogeneous graphs.

    For homogeneous graphs, provide a single GeoDataFrame for nodes and edges.
    For heterogeneous graphs, provide dictionaries mapping type names to
    GeoDataFrames.

    Parameters
    ----------
    nodes : geopandas.GeoDataFrame or dict[str, geopandas.GeoDataFrame], optional
        Node data. For homogeneous graphs, a single GeoDataFrame. For
        heterogeneous graphs, a dictionary mapping node type names to
        GeoDataFrames. Node IDs are taken from the GeoDataFrame index.
    edges : geopandas.GeoDataFrame or dict[tuple[str, str, str], geopandas.GeoDataFrame], optional
        Edge data. For homogeneous graphs, a single GeoDataFrame. For
        heterogeneous graphs, a dictionary mapping edge type tuples
        (source_type, relation_type, target_type) to GeoDataFrames.
        Edge relationships are defined by a MultiIndex on the edge
        GeoDataFrame (source ID, target ID). For MultiGraphs, a third level
        in the index can be used for edge keys. With an explicit node frame,
        these IDs take precedence over geometry coordinates. Unknown endpoint
        IDs are skipped with a warning. Without endpoint IDs, homogeneous
        conversion infers connectivity from geometry coordinates.
    keep_geom : bool, default True
        If True, the geometry of the nodes and edges GeoDataFrames will be
        preserved as attributes in the NetworkX graph.
    multigraph : bool, default False
        If True, a `networkx.MultiGraph` is created, which can store multiple
        edges between the same two nodes. An edge receives a new integer key
        when an edge of another type between the same nodes already uses its
        own. Without this option, the graph holds one edge per pair of nodes,
        so edges of different types replace each other.
    directed : bool, default False
        If True, a directed graph (`networkx.DiGraph` or `networkx.MultiDiGraph`)
        is created. Otherwise, an undirected graph is created.

    Returns
    -------
    networkx.Graph or networkx.MultiGraph or networkx.DiGraph or networkx.MultiDiGraph
        A NetworkX graph object representing the spatial network. Graph-level
        metadata, such as CRS and heterogeneity information, is stored in
        `graph.graph`.

    See Also
    --------
    nx_to_gdf : Convert a NetworkX graph back to GeoDataFrames.

    Examples
    --------
    >>> # Homogeneous graph
    >>> import geopandas as gpd
    >>> import pandas as pd
    >>> from shapely.geometry import Point, LineString
    >>> nodes_gdf = gpd.GeoDataFrame(
    ...     geometry=[Point(0, 0), Point(1, 1)],
    ...     index=pd.Index([10, 20], name="node_id")
    ... )
    >>> edges_gdf = gpd.GeoDataFrame(
    ...     {"length": [1.414]},
    ...     geometry=[LineString([(0, 0), (1, 1)])],
    ...     index=pd.MultiIndex.from_tuples([(10, 20)], names=["u", "v"])
    ... )
    >>> G = gdf_to_nx(nodes=nodes_gdf, edges=edges_gdf)
    >>> print(G.nodes(data=True))  # doctest: +NORMALIZE_WHITESPACE
    [(0, {'geometry': <POINT (0 0)>, '_original_index': 10, 'pos': (0.0, 0.0)}),
     (1, {'geometry': <POINT (1 1)>, '_original_index': 20, 'pos': (1.0, 1.0)})]
    >>> print(G.edges(data=True))  # doctest: +NORMALIZE_WHITESPACE
    [(0, 1, {'length': 1.414, 'geometry': <LINESTRING (0 0, 1 1)>,
             '_original_edge_index': (10, 20)})]

    >>> # Heterogeneous graph
    >>> buildings_gdf = gpd.GeoDataFrame(geometry=[Point(0, 0)], index=pd.Index(['b1'], name="b_id"))
    >>> streets_gdf = gpd.GeoDataFrame(geometry=[Point(1, 1)], index=pd.Index(['s1'], name="s_id"))
    >>> connections_gdf = gpd.GeoDataFrame(
    ...     geometry=[LineString([(0,0), (1,1)])],
    ...     index=pd.MultiIndex.from_tuples([('b1', 's1')])
    ... )
    >>> nodes_dict = {"building": buildings_gdf, "street": streets_gdf}
    >>> edges_dict = {("building", "connects_to", "street"): connections_gdf}
    >>> H = gdf_to_nx(nodes=nodes_dict, edges=edges_dict)
    >>> print(H.nodes(data=True))  # doctest: +NORMALIZE_WHITESPACE
    [(0, {'geometry': <POINT (0 0)>, 'node_type': 'building',
          '_original_index': 'b1', 'pos': (0.0, 0.0)}),
     (1, {'geometry': <POINT (1 1)>, 'node_type': 'street',
          '_original_index': 's1', 'pos': (1.0, 1.0)})]
    >>> print(H.edges(data=True))  # doctest: +NORMALIZE_WHITESPACE
    [(0, 1, {'geometry': <LINESTRING (0 0, 1 1)>,
             '_original_edge_index': ('b1', 's1'),
             'edge_type': ('building', 'connects_to', 'street')})]
    """
    # Validate inputs using enhanced validation with type detection
    validated_nodes, validated_edges, _ = validate_gdf(
        nodes_gdf=nodes,
        edges_gdf=edges,
        allow_empty=True,
    )

    converter = NxConverter(keep_geom=keep_geom, multigraph=multigraph, directed=directed)
    return converter.gdf_to_nx(validated_nodes, validated_edges)


def nx_to_gdf(
    G: nx.Graph | nx.MultiGraph,
    nodes: bool = True,
    edges: bool = True,
    set_missing_pos_from: tuple[str, ...] | None = ("x", "y"),
) -> (
    gpd.GeoDataFrame
    | tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]
    | tuple[dict[str, gpd.GeoDataFrame], dict[tuple[str, str, str], gpd.GeoDataFrame]]
):
    """
    Convert a NetworkX graph to GeoDataFrames for nodes and/or edges.

    This function reconstructs GeoDataFrames from a NetworkX graph that was
    created by `gdf_to_nx` or follows a similar structure. It can handle both
    homogeneous and heterogeneous graphs, extracting node and edge attributes
    and reconstructing geometries from position data.

    Parameters
    ----------
    G : networkx.Graph or networkx.MultiGraph
        The NetworkX graph to convert. It is expected to have metadata stored
        in `G.graph` to guide the conversion, including CRS and heterogeneity
        information. Node positions are expected in a 'pos' attribute.
    nodes : bool, default True
        If True, a GeoDataFrame for nodes will be created and returned.
    edges : bool, default True
        If True, a GeoDataFrame for edges will be created and returned.
    set_missing_pos_from : tuple[str, ...] | None, default ("x", "y")
        If provided (or None implies ("x", "y")) set missing node 'pos' from
        the given attribute name(s). With two names use them as x/y; with one
        name expect a 2-length coordinate.

    Returns
    -------
    geopandas.GeoDataFrame or tuple
        The reconstructed GeoDataFrames. The return type depends on the graph structure
        (homogeneous vs heterogeneous) and the requested components (`nodes`, `edges`).

        **Homogeneous Graphs:**

        *   If nodes=True and edges=True: Returns (nodes_gdf, edges_gdf)
            where both are geopandas.GeoDataFrame.
        *   If only nodes=True: Returns nodes_gdf (geopandas.GeoDataFrame).
        *   If only edges=True: Returns edges_gdf (geopandas.GeoDataFrame).

        **Heterogeneous Graphs:**

        *   Returns (nodes_dict, edges_dict) where:

            *   nodes_dict is dict[str, geopandas.GeoDataFrame] mapping node types to GeoDataFrames.
            *   edges_dict is dict[tuple[str, str, str], geopandas.GeoDataFrame] mapping edge types to GeoDataFrames.

        Note: For heterogeneous graphs, the return value is always a tuple of dictionaries,
        even if only one component is requested (the other will be an empty dict).

    Raises
    ------
    ValueError
        If both `nodes` and `edges` are False.

    See Also
    --------
    gdf_to_nx : Convert GeoDataFrames to a NetworkX graph.

    Examples
    --------
    >>> import networkx as nx
    >>> # Create a simple graph with spatial attributes
    >>> G = nx.Graph(is_hetero=False, crs="EPSG:4326")
    >>> G.add_node(0, pos=(0, 0), population=100, geometry=Point(0,0))
    >>> G.add_node(1, pos=(1, 1), population=200, geometry=Point(1,1))
    >>> G.add_edge(0, 1, weight=1.5, geometry=LineString([(0, 0), (1, 1)]))
    >>> # Convert back to GeoDataFrames
    >>> nodes_gdf, edges_gdf = nx_to_gdf(G)
    >>> print(nodes_gdf)  # doctest: +NORMALIZE_WHITESPACE
       population     geometry
    0         100  POINT (0 0)
    1         200  POINT (1 1)
    >>> print(edges_gdf)  # doctest: +NORMALIZE_WHITESPACE
         weight               geometry
    0 1     1.5  LINESTRING (0 0, 1 1)
    """
    if not (nodes or edges):
        msg = "Must request at least one of nodes or edges"
        raise ValueError(msg)

    # Minimal pre-processing to set missing 'pos' from provided attribute names
    existing_pos = nx.get_node_attributes(G, "pos")

    if not existing_pos and set_missing_pos_from is not None:
        if len(set_missing_pos_from) == 2:
            x_name, y_name = set_missing_pos_from[0], set_missing_pos_from[1]
            x_attr = nx.get_node_attributes(G, x_name)
            y_attr = nx.get_node_attributes(G, y_name)
            eligible = x_attr.keys() & y_attr.keys()
            to_set = {
                n: (x_attr[n], y_attr[n])
                for n in eligible
                if x_attr[n] is not None and y_attr[n] is not None
            }
            if to_set:
                nx.set_node_attributes(G, to_set, "pos")

        elif len(set_missing_pos_from) == 1:
            coord_name = set_missing_pos_from[0]
            coord_attr = nx.get_node_attributes(G, coord_name)
            to_set = {
                n: (v[0], v[1]) if not isinstance(v, tuple) else v
                for n, v in coord_attr.items()
                if isinstance(v, (list, tuple)) and len(v) == 2
            }
            if to_set:
                nx.set_node_attributes(G, to_set, "pos")

    converter = NxConverter()
    return converter.nx_to_gdf(G, nodes, edges)


def validate_gdf(
    nodes_gdf: gpd.GeoDataFrame | dict[str, gpd.GeoDataFrame] | None = None,
    edges_gdf: gpd.GeoDataFrame | dict[tuple[str, str, str], gpd.GeoDataFrame] | None = None,
    allow_empty: bool = True,
) -> tuple[
    gpd.GeoDataFrame | dict[str, gpd.GeoDataFrame] | None,
    gpd.GeoDataFrame | dict[tuple[str, str, str], gpd.GeoDataFrame] | None,
    bool,
]:
    """
    Validate node and edge GeoDataFrames with type detection.

    This function validates both homogeneous and heterogeneous GeoDataFrame inputs,
    performs type checking, and determines whether the input represents a
    heterogeneous graph structure.

    Parameters
    ----------
    nodes_gdf : geopandas.GeoDataFrame or dict[str, geopandas.GeoDataFrame], optional
        The GeoDataFrame containing node data to validate, or a dictionary mapping
        node type names to GeoDataFrames for heterogeneous graphs.
    edges_gdf : geopandas.GeoDataFrame or dict[tuple[str, str, str], geopandas.GeoDataFrame], optional
        The GeoDataFrame containing edge data to validate, or a dictionary mapping
        edge type tuples to GeoDataFrames for heterogeneous graphs.
    allow_empty : bool, default True
        If True, allows the GeoDataFrames to be empty. If False, raises an error.

    Returns
    -------
    tuple
        A tuple containing:

        - validated nodes_gdf (same type as input)
        - validated edges_gdf (same type as input)
        - is_hetero: boolean indicating if this is a heterogeneous graph

    Raises
    ------
    TypeError
        If an input is not a GeoDataFrame or appropriate dictionary type.
    ValueError
        If the input types are inconsistent or invalid.

    See Also
    --------
    validate_nx : Validate a NetworkX graph.

    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely.geometry import Point, LineString
    >>> nodes = gpd.GeoDataFrame(geometry=[Point(0, 0)])
    >>> edges = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])])
    >>> try:
    ...     validated_nodes, validated_edges, is_hetero = validate_gdf(nodes, edges)
    ...     print(f"Validation successful. Heterogeneous: {is_hetero}")
    ... except (TypeError, ValueError) as e:
    ...     print(f"Validation failed: {e}")
    Validation successful. Heterogeneous: False
    """
    processor = GeoDataProcessor()

    # Type detection and validation
    is_nodes_dict = isinstance(nodes_gdf, dict)
    is_edges_dict = isinstance(edges_gdf, dict)

    # Check for type consistency
    if is_nodes_dict and edges_gdf is not None and not is_edges_dict:
        msg = "If nodes is a dict, edges must also be a dict or None."
        raise TypeError(msg)
    if not is_nodes_dict and is_edges_dict and nodes_gdf is not None:
        msg = "If edges is a dict, nodes must also be a dict or None."
        raise TypeError(msg)

    is_hetero = is_nodes_dict or is_edges_dict

    validated_nodes: dict[str, gpd.GeoDataFrame] | gpd.GeoDataFrame | None = None
    validated_edges: dict[tuple[str, str, str], gpd.GeoDataFrame] | gpd.GeoDataFrame | None = None

    if is_hetero:
        # Validate heterogeneous inputs
        if nodes_gdf is not None:
            validated_nodes = {}
            for node_type, node_gdf in nodes_gdf.items():
                if not isinstance(node_type, str):
                    msg = "Node type keys must be strings"
                    raise TypeError(msg)
                validated_nodes[node_type] = processor.validate_gdf(node_gdf, allow_empty=True)

        if edges_gdf is not None:
            validated_edges = {}
            for edge_type, edge_gdf in edges_gdf.items():
                if not isinstance(edge_type, tuple) or len(edge_type) != 3:
                    msg = (
                        "Edge type keys must be tuples of (source_type, relation_type, target_type)"
                    )
                    raise TypeError(msg)
                if not all(isinstance(t, str) for t in edge_type):
                    msg = "All elements in edge type tuples must be strings"
                    raise TypeError(msg)
                validated_edges[edge_type] = _validate_edge_frame(
                    processor, edge_gdf, allow_empty=allow_empty
                )
    else:
        # Validate homogeneous inputs
        if nodes_gdf is not None:
            validated_nodes = processor.validate_gdf(
                nodes_gdf,
                allow_empty=allow_empty,
            )

        if edges_gdf is not None:
            validated_edges = _validate_edge_frame(processor, edges_gdf, allow_empty=allow_empty)

    # Ensure CRS consistency
    all_gdfs_to_check: list[gpd.GeoDataFrame] = []
    if validated_nodes is not None:
        all_gdfs_to_check.extend(
            validated_nodes.values() if is_hetero else [validated_nodes],
        )
    if validated_edges is not None:
        all_gdfs_to_check.extend(
            validated_edges.values() if is_hetero else [validated_edges],
        )

    processor.ensure_crs_consistency(*all_gdfs_to_check)

    return validated_nodes, validated_edges, is_hetero


def validate_nx(graph: nx.Graph | nx.MultiGraph) -> None:
    """
    Validate a NetworkX graph with comprehensive type checking.

    Checks if the input is a NetworkX graph, ensures it is not empty
    (i.e., it has both nodes and edges), and verifies that it contains the
    necessary metadata for conversion back to GeoDataFrames or PyG objects.

    Parameters
    ----------
    graph : networkx.Graph or networkx.MultiGraph
        The NetworkX graph to validate.

    Returns
    -------
    None
        This function does not return a value.

    Raises
    ------
    TypeError
        If the input is not a NetworkX graph.
    ValueError
        If the graph has no nodes, no edges, or is missing essential metadata.

    See Also
    --------
    validate_gdf : Validate GeoDataFrames for graph conversion.

    Examples
    --------
    >>> import networkx as nx
    >>> from shapely.geometry import Point
    >>> G = nx.Graph(is_hetero=False, crs="EPSG:4326")
    >>> G.add_node(0, pos=(0, 0))
    >>> G.add_node(1, pos=(1, 1))
    >>> G.add_edge(0, 1)
    >>> try:
    ...     validate_nx(G)
    ...     print("Validation successful.")
    ... except (TypeError, ValueError) as e:
    ...     print(f"Validation failed: {e}")
    Validation successful.
    """
    # Type validation
    if not isinstance(graph, (nx.Graph, nx.MultiGraph)):
        msg = "Input must be a NetworkX Graph or MultiGraph"
        raise TypeError(msg)

    processor = GeoDataProcessor()
    processor.validate_nx(graph)


class _ReservedPayloadKey(Enum):
    """
    Sentinel keys backing up user attributes that match internal metadata keys.

    These non-string enum members allow :func:`nx_to_rx` and :func:`rx_to_nx`
    to preserve caller-supplied ``__nx_node_id__`` and ``__nx_edge_key__``
    attributes without colliding with normal string or numeric keys.
    """

    NODE_ID = "__nx_node_id__"
    EDGE_KEY = "__nx_edge_key__"


def _iter_rx_nodes(
    graph: rx.PyGraph | rx.PyDiGraph,
    rx_to_nx_mapping: dict[int, Any],
) -> Iterator[tuple[Any, dict[Any, Any]]]:
    """
    Yield restored NetworkX node entries while recording the index mapping.

    Streams ``(node_id, node_data)`` pairs directly into
    ``Graph.add_nodes_from`` without materialising an intermediate list.

    Parameters
    ----------
    graph : rustworkx.PyGraph or rustworkx.PyDiGraph
        Source rustworkx graph.
    rx_to_nx_mapping : dict[int, Any]
        Mapping populated in place from rustworkx node indices to NetworkX IDs.

    Yields
    ------
    tuple[Any, dict[Any, Any]]
        Pair of ``(node_id, node_attributes)`` for each rustworkx node.
    """
    node_id_backup = _ReservedPayloadKey.NODE_ID
    for rx_idx in graph.node_indices():
        payload = graph[rx_idx]
        if isinstance(payload, dict):
            node_data = payload.copy()
            nx_id = node_data.pop("__nx_node_id__", rx_idx)
            if node_id_backup in node_data:
                node_data["__nx_node_id__"] = node_data.pop(node_id_backup)
        else:
            nx_id = rx_idx
            node_data = {"payload": payload} if payload is not None else {}
        rx_to_nx_mapping[rx_idx] = nx_id
        yield (nx_id, node_data)


def nx_to_rx(graph: nx.Graph | nx.MultiGraph) -> rx.PyGraph | rx.PyDiGraph:
    """
    Convert a NetworkX graph to a rustworkx graph.

    This function converts a NetworkX graph object into a rustworkx graph object,
    preserving node, edge, and graph attributes. It handles both directed and
    undirected graphs, as well as multigraphs.

    Parameters
    ----------
    graph : networkx.Graph or networkx.MultiGraph
        The NetworkX graph to convert.

    Returns
    -------
    rustworkx.PyGraph or rustworkx.PyDiGraph
        The converted rustworkx graph.

    See Also
    --------
    rx_to_nx : Convert a rustworkx graph back to NetworkX.

    Examples
    --------
    >>> rx_G = nx_to_rx(G)
    """
    is_directed = graph.is_directed()
    is_multigraph = graph.is_multigraph()

    out_graph = (
        rx.PyDiGraph(multigraph=is_multigraph)
        if is_directed
        else rx.PyGraph(multigraph=is_multigraph)
    )

    # Copy graph attributes
    out_graph.attrs = graph.graph.copy()

    # Add nodes and attributes
    node_id_backup = _ReservedPayloadKey.NODE_ID
    add_node = out_graph.add_node
    node_mapping = {}
    for node, data in graph.nodes(data=True):
        payload = data.copy()
        if "__nx_node_id__" in payload:
            payload[node_id_backup] = payload["__nx_node_id__"]
        payload["__nx_node_id__"] = node
        node_mapping[node] = add_node(payload)

    # Add edges and attributes
    edges_to_add = []
    if is_multigraph:
        edge_key_backup = _ReservedPayloadKey.EDGE_KEY
        for u, v, k, data in graph.edges(data=True, keys=True):
            payload = data.copy()
            if "__nx_edge_key__" in payload:
                payload[edge_key_backup] = payload["__nx_edge_key__"]
            payload["__nx_edge_key__"] = k
            edges_to_add.append((node_mapping[u], node_mapping[v], payload))
    else:
        for u, v, data in graph.edges(data=True):
            edges_to_add.append((node_mapping[u], node_mapping[v], data.copy()))

    out_graph.add_edges_from(edges_to_add)

    return out_graph


def rx_to_nx(graph: rx.PyGraph | rx.PyDiGraph) -> nx.Graph | nx.MultiGraph:
    """
    Convert a rustworkx graph to a NetworkX graph.

    This function converts a rustworkx graph object into a NetworkX graph object,
    restoring node, edge, and graph attributes without colliding with NetworkX
    constructor keyword arguments or internal metadata keys.

    Parameters
    ----------
    graph : rustworkx.PyGraph or rustworkx.PyDiGraph
        The rustworkx graph to convert.

    Returns
    -------
    networkx.Graph or networkx.MultiGraph
        The converted NetworkX graph.

    See Also
    --------
    nx_to_rx : Convert a NetworkX graph to rustworkx.

    Examples
    --------
    >>> # Assuming rx_G is a rustworkx graph
    >>> nx_G = rx_to_nx(rx_G)
    """
    is_directed = isinstance(graph, rx.PyDiGraph)
    is_multigraph = graph.multigraph

    out_graph: nx.Graph | nx.MultiGraph = (
        (nx.MultiDiGraph() if is_multigraph else nx.DiGraph())
        if is_directed
        else nx.MultiGraph()
        if is_multigraph
        else nx.Graph()
    )

    # Restore graph attributes
    if isinstance(graph.attrs, dict):
        out_graph.graph.update(graph.attrs)

    # Restore nodes and attributes via a single streaming batch call
    rx_to_nx_mapping: dict[int, Any] = {}
    out_graph.add_nodes_from(_iter_rx_nodes(graph, rx_to_nx_mapping))

    # Restore edges and attributes
    # edge_index_map returns {edge_idx: (u_idx, v_idx, data)}
    if isinstance(out_graph, nx.MultiGraph):
        add_edge = out_graph.add_edge
        edges_view = out_graph.edges
        edge_key_backup = _ReservedPayloadKey.EDGE_KEY
        for u_rx, v_rx, data in graph.edge_index_map().values():
            u_nx = rx_to_nx_mapping[u_rx]
            v_nx = rx_to_nx_mapping[v_rx]
            if isinstance(data, dict):
                edge_data = data.copy()
                key = edge_data.pop("__nx_edge_key__", None)
                if edge_key_backup in edge_data:
                    edge_data["__nx_edge_key__"] = edge_data.pop(edge_key_backup)
            else:
                key = None
                edge_data = {"payload": data} if data is not None else {}
            assigned_key = add_edge(u_nx, v_nx, key=key)
            if edge_data:
                edges_view[u_nx, v_nx, assigned_key].update(edge_data)
    else:
        out_graph.add_edges_from(
            (
                rx_to_nx_mapping[u_rx],
                rx_to_nx_mapping[v_rx],
                data.copy()
                if isinstance(data, dict)
                else ({"payload": data} if data is not None else {}),
            )
            for u_rx, v_rx, data in graph.edge_index_map().values()
        )

    return out_graph
