# City2Graph v1.2.0 Public API Reference

All public functions are re-exported at the top level (`import city2graph as c2g`). Signatures below were verified against City2Graph v1.2.0.

## Contents

1. [`city2graph.data`](#1-city2graphdata-open-data-loading-and-overture-preprocessing)
2. [`city2graph.morphology`](#2-city2graphmorphology-urban-form-and-street-graphs)
3. [`city2graph.transportation`](#3-city2graphtransportation-gtfs-synthetic-osm-gtfs-and-gbfs)
4. [`city2graph.mobility`](#4-city2graphmobility-origin-destination-flows)
5. [`city2graph.proximity`](#5-city2graphproximity-proximity-contiguity-bridging-and-grouping)
6. [`city2graph.metapath`](#6-city2graphmetapath-composite-typed-relations)
7. [`city2graph.graph`](#7-city2graphgraph-optional-pytorch-geometric-bridge)
8. [`city2graph.utils`](#8-city2graphutils-routing-isochrones-conversions-topology-and-plotting)

## 1. `city2graph.data` (Open Data Loading and Overture Preprocessing)

| Function | Key Parameters | Returns | Notes |
| :--- | :--- | :--- | :--- |
| `get_boundaries` | `place_name: str`, `user_agent="city2graph"` | `GeoDataFrame` | Geocodes a place polygon via Nominatim (WGS84). |
| `load_overture_data` | `area=None`, `place_name=None`, `types=None`, `output_dir="."`, `prefix=""`, `save_to_file=True`, `return_data=True`, `release=None`, `connect_timeout=None`, `request_timeout=None`, `use_stac=True` | `dict[str, GeoDataFrame]` | Downloads Overture Maps layers (`"building"`, `"segment"`, `"connector"`, `"place"`, `"division_area"`, etc.) via STAC/CLI. |
| `process_overture_segments` | `segments_gdf`, `get_barriers=True`, `connectors_gdf=None`, `threshold=1.0`, `*, travel_mode=None`, `get_speed=False` | `GeoDataFrame` | Splits segments at connectors. Pass `travel_mode` (`"car"`, `"bicycle"`, `"foot"`, `"bus"`, `"truck"`, `"motorcycle"`, `"hgv"`, `"hov"`, `"emergency"`, `"motor_vehicle"`, `"vehicle"`, `"all"`) to evaluate `access_restrictions`/`road_flags` and add `oneway` (`"both"`, `"forward"`, `"backward"`). Pass `get_speed=True` for `max_speed_kph`. Keep `travel_mode=None, get_barriers=True` for `morphological_graph`. |

## 2. `city2graph.morphology` (Urban Form and Street Graphs)

| Function | Key Parameters | Returns | Notes |
| :--- | :--- | :--- | :--- |
| `morphological_graph` | `buildings_gdf`, `segments_gdf`, `center_point=None`, `distance=None`, `clipping_buffer=inf`, `extent_buffer=100.0`, `limit=None`, `primary_barrier_col="barrier_geometry"`, `contiguity="queen"`, `keep_buildings=False`, `keep_segments=True`, `tolerance=1e-6`, `include_unenclosed_buildings=False`, `as_nx=None`, `duplicate_edges=False`, `non_movement_barrier_col=None`, `tessellation_fallback=False`, `tessellation_n_jobs=-1` | `(nodes_dict, edges_dict)` or `nx.Graph` | Heterogeneous graph with node types `"place"` and `"movement"` and edge types `("place", "touched_to", "place")`, `("movement", "connected_to", "movement")`, `("place", "faced_to", "movement")`. Set `primary_barrier_col=None` when street segments lack a barrier column. |
| `morphological_graphs` | `buildings_gdf`, `segments_gdf`, `distances: list[float] \| tuple[float, ...]`, same options as `morphological_graph` | `dict[float, graph]` | Builds morphological graphs for multiple radial distances in one shared tessellation pass. |
| `segments_to_graph` | `segments_gdf`, `multigraph=True`, `directed=True`, `as_nx=None`, `*, oneway_col=None` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Converts LineString segments to an intersection-node / segment-edge graph. With `directed=True` and `oneway_col="oneway"`, expands `"both"` into forward and geometry-reversed (`reversed=True`) edges, emits single arcs for `"forward"`/`"backward"`, and omits `"none"`/`"closed"`. Also accepts OSM-style oneway tags (`"yes"`, `"-1"`, `True`, `False`). |
| `place_to_place_graph` | `place_gdf`, `group_col=None`, `contiguity="queen"`, `as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Polygon contiguity graph across place cells. |
| `place_to_movement_graph` | `place_gdf`, `movement_gdf`, `primary_barrier_col=None`, `tolerance=1e-6`, `as_nx=None`, `max_connection_distance=inf`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Links place polygons to nearby street segments. |
| `movement_to_movement_graph` | `movement_gdf`, `as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Dual-like topological connectivity between touching movement segments. |

## 3. `city2graph.transportation` (GTFS, Synthetic OSM GTFS, and GBFS)

| Function / Class | Key Parameters | Returns | Notes |
| :--- | :--- | :--- | :--- |
| `load_gtfs` | `path`, `*, include_metadata=True` | `duckdb.DuckDBPyConnection` | Loads a GTFS ZIP archive directly into in-memory DuckDB tables. |
| `load_osm_transport` | `services=None`, `*, agency=None`, `area=None`, `place_name=None`, `route_name=None`, `route_ref=None`, `relation_ids=None`, `modes=None`, `pattern_ids=None`, `stop_level="station"`, `on_invalid="skip"`, `data=None`, `overwrite_source=False`, `endpoint="https://overpass-api.de/api/interpreter"`, `timeout=180.0`, `use_source_tags=True`, `**gtfs_options` | `duckdb.DuckDBPyConnection` | Fetches OSM public transport route relations and builds a synthetic GTFS feed in DuckDB. Supported `modes`: `"tram"`, `"light_rail"`, `"subway"`, `"train"`, `"bus"`, `"trolleybus"`, `"ferry"`, `"monorail"`, `"funicular"`. Precedence per operating field: user setting -> OSM tag -> documented default. |
| `create_gtfs` | `data: TransportData`, `services=None`, `*, agency=None`, `calendar=None`, `calendar_dates=None`, `speed_kph=None`, `dwell_time_secs=None`, `distance_method=None`, `start_time=None`, `end_time=None`, `headway_secs=None`, `group_headway_secs=None`, `pattern_ids=None`, `service_date=None`, `optional_tables=None` | `duckdb.DuckDBPyConnection` | Builds a GTFS feed from explicit `routes`, `stops`, `patterns`, and `stop_sequences` tables (no OSM download required). |
| `get_gtfs_summary` | `con` | `dict[str, pd.DataFrame]` | Returns summary counts, per-service operating parameters, and recorded assumptions / excluded OSM relations. |
| `save_gtfs` | `con`, `path`, `*, include_metadata=True`, `overwrite=False` | `Path` | Validates and exports supported GTFS tables as a standard `.zip` archive. |
| `travel_summary_graph` | `con`, `start_time=None`, `end_time=None`, `calendar_start=None`, `calendar_end=None`, `as_nx=None`, `directed=False`, `use_frequencies=True`, `*, interpolate_stop_times=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` / `nx.DiGraph` | Aggregates GTFS service into stop nodes and consecutive stop-to-stop edges with `travel_time_sec` and `frequency`. |
| `get_od_pairs` | `con`, `start_date=None`, `end_date=None`, `include_geometry=True`, `directed=False`, `*, interpolate_stop_times=False` | `pd.DataFrame \| GeoDataFrame` | Extracts stop-to-stop OD pairs from GTFS trip sequences. |
| `load_gbfs` | `path` | `duckdb.DuckDBPyConnection` | Loads GBFS shared-mobility JSON feeds from a directory into DuckDB with point geometries. |
| `TransportData` / `GTFSGenerationWarning` | Typed container and warning class | N/A | Input contract for `create_gtfs` and warning raised when synthetic defaults or exclusions are used. |

## 4. `city2graph.mobility` (Origin-Destination Flows)

| Function | Key Parameters | Returns | Notes |
| :--- | :--- | :--- | :--- |
| `od_matrix_to_graph` | `od_data: DataFrame \| ndarray`, `zones_gdf`, `zone_id_col=None`, `*, matrix_type="edgelist"`, `source_col="source"`, `target_col="target"`, `weight_cols=None`, `threshold=None`, `threshold_col=None`, `include_self_loops=False`, `compute_edge_geometry=True`, `directed=True`, `as_nx=None` | `(nodes_gdf, edges_gdf)` or `nx.Graph` / `nx.DiGraph` | Accepts either an edge list (`matrix_type="edgelist"`) or a square adjacency matrix (`matrix_type="adjacency"`). Preserves zone polygons on nodes and builds centroid-to-centroid edge LineStrings when `compute_edge_geometry=True`. |

## 5. `city2graph.proximity` (Proximity, Contiguity, Bridging, and Grouping)

Every proximity and contiguity builder accepts `distance_metric` in `{"euclidean", "manhattan", "network"}` plus `network_gdf=None` and `network_weight=None` (required when `distance_metric="network"`).

| Function | Key Parameters | Returns | Notes |
| :--- | :--- | :--- | :--- |
| `knn_graph` | `gdf`, `k=5`, `distance_metric="euclidean"`, `network_gdf=None`, `network_weight=None`, `*, target_gdf=None`, `as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Supports bipartite `gdf -> target_gdf` connections when `target_gdf` is passed. |
| `fixed_radius_graph` | `gdf`, `radius: float`, `distance_metric="euclidean"`, `network_gdf=None`, `network_weight=None`, `*, target_gdf=None`, `as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Connects pairs within `radius` (Gilbert / unit-disc graph in CRS or network weight units). |
| `delaunay_graph` | `gdf`, `distance_metric="euclidean"`, `network_gdf=None`, `network_weight=None`, `*, as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Delaunay triangulation graph over points. |
| `gabriel_graph` | `gdf`, `distance_metric="euclidean"`, `network_gdf=None`, `network_weight=None`, `*, as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Gabriel graph (empty-circle subgraph of Delaunay). |
| `relative_neighborhood_graph` | `gdf`, `distance_metric="euclidean"`, `network_gdf=None`, `network_weight=None`, `*, as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Relative Neighbourhood Graph (RNG). |
| `euclidean_minimum_spanning_tree` | `gdf`, `distance_metric="euclidean"`, `network_gdf=None`, `network_weight=None`, `*, as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Minimum spanning tree over spatial points (generalised to Manhattan or network distance). |
| `waxman_graph` | `gdf`, `beta: float`, `r0: float`, `seed=None`, `distance_metric="euclidean"`, `network_gdf=None`, `network_weight=None`, `*, as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | Probabilistic distance-decay graph: $P(u, v) = \beta \exp(-d(u, v) / r_0)$. |
| `contiguity_graph` | `gdf`, `contiguity="queen"`, `*, distance_metric="euclidean"`, `network_gdf=None`, `network_weight=None`, `node_geom_col=None`, `set_point_nodes=False`, `as_nx=None`, `duplicate_edges=False` | `(nodes_gdf, edges_gdf)` or `nx.Graph` | `"queen"` or `"rook"` spatial contiguity over polygons with optional network-distance weights. |
| `bridge_nodes` | `nodes_dict: dict[str, GeoDataFrame]`, `proximity_method="knn"`, `*, source_node_types=None`, `target_node_types=None`, `multigraph=False`, `as_nx=None`, `**kwargs` | `(nodes_dict, edges_dict)` or `nx.Graph` | Builds directed proximity edges (`(src, "is_nearby", dst)`) between ordered pairs of node layers using `"knn"` (`k=...`) or `"fixed_radius"` (`radius=...`). Edge distances are stored in `"weight"`. |
| `group_nodes` | `polygons_gdf`, `points_gdf`, `*, distance_metric="euclidean"`, `network_gdf=None`, `network_weight=None`, `predicate="covered_by"`, `node_geom_col=None`, `set_point_nodes=False`, `as_nx=None` | `(nodes_dict, edges_dict)` or `nx.Graph` | Heterogeneous containment graph linking polygon zones to points satisfying `predicate`. |

## 6. `city2graph.metapath` (Composite Typed Relations)

| Function | Key Parameters | Returns | Notes |
| :--- | :--- | :--- | :--- |
| `add_metapaths` | `graph=None`, `nodes=None`, `edges=None`, `sequence: list[tuple[str, str, str]] \| None = None`, `new_relation_name=None`, `edge_attr=None`, `edge_attr_agg="sum"`, `directed=False`, `trace_path=False`, `multigraph=False`, `as_nx=False` | `(nodes_dict, edges_dict)` or `nx.Graph` | Materialises composite edges following an explicit sequence of edge-type triplets, optionally aggregating edge attributes (`"sum"`, `"mean"`, etc.) and tracing traversed geometries (`trace_path=True`). |
| `add_metapaths_by_weight` | `graph=None`, `nodes=None`, `edges=None`, `weight=None`, `threshold=None`, `new_relation_name=None`, `min_threshold=0.0`, `edge_types=None`, `endpoint_type=None`, `directed=False`, `multigraph=False`, `as_nx=False` | `(nodes_dict, edges_dict)` or `nx.Graph` | Connects nodes of `endpoint_type` reachable within `[min_threshold, threshold]` total edge `weight` across the heterogeneous graph. |

## 7. `city2graph.graph` (Optional PyTorch Geometric Bridge)

Requires PyTorch and PyTorch Geometric (`pip install "city2graph[cpu]"` or CUDA extra).

| Function | Key Parameters | Returns | Notes |
| :--- | :--- | :--- | :--- |
| `is_torch_available` | *(none)* | `bool` | Returns `True` when PyTorch Geometric is importable. |
| `gdf_to_pyg` | `nodes`, `edges=None`, `node_feature_cols=None`, `node_label_cols=None`, `edge_feature_cols=None`, `device=None`, `dtype=None`, `keep_geom=True`, `directed=False`, `reverse_edge_types="auto"`, `multigraph=False` | `Data \| HeteroData` | Automatically produces `Data` (homogeneous) or `HeteroData` (heterogeneous). Preserves original IDs, CRS, and geometries when `keep_geom=True`. |
| `pyg_to_gdf` | `data`, `node_types=None`, `edge_types=None`, `keep_geom=True`, `additional_node_cols=None`, `additional_edge_cols=None` | `(nodes, edges)` | Round-trips PyG tensors (and newly attached prediction/embedding attributes) back to GeoDataFrames for GIS analysis and plotting. |
| `nx_to_pyg` | `graph`, `node_feature_cols=None`, `node_label_cols=None`, `edge_feature_cols=None`, `device=None`, `dtype=None`, `keep_geom=True`, `directed=None` | `Data \| HeteroData` | Direct NetworkX to PyG conversion. |
| `pyg_to_nx` | `data`, `keep_geom=True`, `additional_node_cols=None`, `additional_edge_cols=None` | `nx.Graph` | Direct PyG to NetworkX conversion. |
| `validate_pyg` | `data` | `GraphMetadata` | Validates a `Data` or `HeteroData` object and returns structured metadata. |

## 8. `city2graph.utils` (Routing, Isochrones, Conversions, Topology, and Plotting)

| Function | Key Parameters | Returns | Notes |
| :--- | :--- | :--- | :--- |
| `network_costs` | `origins`, `destinations=None`, `graph=None`, `*, weight=None`, `directed=None`, `threshold=None`, `k=None`, `connect_to="node"`, `max_connection_distance=inf`, `connect_node_types=None`, `include_connection_distance=False` | `pd.DataFrame` | Fast shortest-path OD costs for reachable point pairs on any homogeneous or heterogeneous graph. Supports snapping to `"node"` or `"edge"` (with proportional split cost) and restricting snapping to `connect_node_types`. |
| `network_cost_matrix` | Same parameters as `network_costs` (without `include_connection_distance`) | `scipy.sparse.csr_matrix` | Sparse OD matrix aligned to input row/column positions, keeping explicit stored zeros for reachable zero-cost pairs. |
| `create_isochrone` | `graph=None`, `nodes=None`, `edges=None`, `center_point=None`, `threshold=None`, `edge_attr=None`, `cut_edge_types=None`, `method="concave_hull_knn"`, `**kwargs` | `GeoDataFrame` | Accepts scalar or sequence `threshold` (computed in one shared pass). `method="buffer"` accepts `buffer_distance=100` (in CRS units) and `fill_holes=True`. `cut_edge_types` retains edges for reachability while omitting them from polygon geometry. |
| `gdf_to_nx` | `nodes=None`, `edges=None`, `keep_geom=True`, `multigraph=False`, `directed=False` | `nx.Graph` / `DiGraph` / `MultiGraph` / `MultiDiGraph` | Supports homogeneous and heterogeneous GeoDataFrame inputs. |
| `nx_to_gdf` | `G`, `nodes=True`, `edges=True`, `set_missing_pos_from=("x", "y")` | `GeoDataFrame` or `(nodes, edges)` | Restores homogeneous or heterogeneous GeoDataFrames from NetworkX graphs (including spatial graphs storing `x`/`y` node coordinates). |
| `nx_to_rx` / `rx_to_nx` | `graph` | `rustworkx.PyGraph \| PyDiGraph` / `nx.Graph` | Round-trip conversion to rustworkx for high-speed shortest paths and centrality on large graphs. |
| `dual_graph` | `graph`, `edge_id_col=None`, `keep_original_geom=False`, `source_col=None`, `target_col=None`, `as_nx=False` | `(dual_nodes, dual_edges)` or `nx.Graph` | Primal-to-dual conversion (edges become nodes, shared intersections become edges). |
| `create_tessellation` | `geometry`, `primary_barriers=None`, `shrink=0.4`, `segment=0.5`, `threshold=0.05`, `n_jobs=-1`, `limit=None` | `GeoDataFrame` | Generates morphological tessellation cells with optional barrier constraints. |
| `clip_graph` | `graph`, `area`, `keep_outer_neighbors=False`, `as_nx=False` | Graph | Clips nodes and edges to a study area polygon. |
| `filter_graph_by_distance` | `graph`, `center_point`, `threshold`, `edge_attr="length"`, `node_id_col=None` | Graph | Extracts the subgraph reachable within `threshold` from `center_point`. |
| `remove_isolated_components` | `graph`, `as_nx=False`, `*, directed=None`, `connectivity="weak"` | Graph | Keeps the largest weakly or strongly (`connectivity="strong"`) connected component. |
| `canonicalize_edges` | `edges`, `duplicates="first"` | `GeoDataFrame` | Deduplicates undirected edges to one deterministic row per unordered pair. |
| `symmetrize_edges` | `edges` | `GeoDataFrame` | Appends reverse rows for every edge in an edge GeoDataFrame. |
| `plot_graph` | `graph=None`, `nodes=None`, `edges=None`, `ax=None`, `bgcolor="#000000"`, `figsize=(12, 12)`, `subplots=True`, `...` | `Axes \| ndarray \| None` | Unified Matplotlib plotter supporting homogeneous and heterogeneous graphs with per-type style dicts. |
| `validate_gdf` / `validate_nx` | `nodes_gdf, edges_gdf` / `graph` | Validated tuple / `None` | Detects homogeneous vs heterogeneous structure and checks index/type invariants. |
