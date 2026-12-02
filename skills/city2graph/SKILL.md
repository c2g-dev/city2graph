---
name: city2graph
description: Builds and analyses urban, transport, and spatial networks in pure Python with City2Graph (city2graph) from custom GIS/tabular data (Shapefile, GeoPackage, GeoJSON, GeoDataFrames, CSV OD tables, custom transit routes) or open data (Overture Maps, OpenStreetMap, GTFS, GBFS), with no Java, routing server, database server, or PyTorch required. Use when turning custom or Overture roads into directed routable graphs with speeds and one-way rules; computing walking, driving, or multimodal transit catchments (isochrones), fast OD travel-time matrices, or k-nearest facility access; generating synthetic GTFS from OpenStreetMap when no feed exists or testing proposed transit lines; analysing OD mobility/migration flows, urban morphology (buildings, plots, streets, dual networks), road-distance spatial weights (KNN, radius, Delaunay, Gabriel, RNG, Waxman, contiguity), centrality, disruption simulations, or multi-layer metapaths; or converting across GeoPandas, NetworkX, rustworkx, and optional PyTorch Geometric.
license: BSD-3-Clause
compatibility: Requires Python 3.12-3.14 and city2graph (pip install city2graph). PyTorch and PyTorch Geometric (city2graph[cpu] or CUDA extras) are optional and needed only for PyG tensor conversion. No credentials; network access is needed only when fetching Overture Maps or OpenStreetMap data.
metadata:
  version: "1.0"
  last-reviewed: "2026-12-02"
  upstream-version: "1.2.0"
  skill-author: Yuta Sato
  homepage: https://city2graph.net
  repository: https://github.com/c2g-dev/city2graph
  paper-doi: 10.1016/j.compenvurbsys.2026.102492
---

# City2Graph

City2Graph (`import city2graph as c2g`) turns geospatial and tabular urban data into ready-to-analyse graphs in pure Python, with no Java runtime, routing server, database server, or PyTorch required for core workflows. Every graph stays editable and moves cleanly between **GeoPandas** (mapping), **NetworkX** (network analysis), **rustworkx** (fast large-scale shortest paths and centrality), and optionally **PyTorch Geometric** (GNNs).

## Works With Both Custom Local Data and Open Data

City2Graph accepts **your own local datasets** directly as GeoDataFrames or DataFrames, alongside built-in open-data loaders:

- **Custom local vector files** (GeoPackage, Shapefile, GeoJSON, GeoParquet, or database query results read with `gpd.read_file`): private or municipal road networks (including campus, pedestrian, or proposed streets), building footprints, land parcels, census zones, hexagons/grids, and facility or POI points.
- **Custom transit & scenario tables**: define proposed bus, tram, or rail lines, express/local stop patterns, and headways in plain DataFrames with `create_gtfs`, then compare accessibility before and after an intervention.
- **Custom OD tables & existing graphs**: edge-list CSVs or square adjacency matrices (`od_matrix_to_graph`), plus existing NetworkX graphs (`nx_to_gdf`).
- **Built-in open-data loaders**: Overture Maps (`load_overture_data`, `process_overture_segments`, `get_boundaries`), OpenStreetMap public transport (`load_osm_transport`), agency GTFS ZIP archives (`load_gtfs`), and shared-mobility GBFS feeds (`load_gbfs`).

## Real-World Use Cases -> Start Here

| What the User Wants to Do | City2Graph Functions |
| :--- | :--- |
| Turn my own road Shapefile/GeoPackage into a routable directed graph (with one-way rules and custom speeds/costs) | `segments_to_graph`, `remove_isolated_components`, `clip_graph`, `filter_graph_by_distance` |
| Download Overture Maps roads and buildings and build a car, bicycle, or walking routing network with speed limits | `load_overture_data`, `process_overture_segments`, `segments_to_graph`, `remove_isolated_components` |
| Compute 5/10/15-minute walking, driving, or multimodal transit catchments (isochrones), optionally with clean hole-filled footprints | `create_isochrone` (with `threshold=[...]`, `method="buffer"`, `fill_holes=True`, `cut_edge_types`) |
| Measure travel times or road distances between origins and facilities (e.g. homes to k nearest hospitals/schools) | `network_costs` (DataFrame), `network_cost_matrix` (sparse CSR matrix), both with `connect_to="edge"` |
| Analyse public transport in a city with **no GTFS feed** (or compare cities under uniform assumptions) | `load_osm_transport`, `get_gtfs_summary`, `travel_summary_graph`, `save_gtfs` |
| Load a large agency GTFS ZIP (including peak-hour / date filtering) or shared-mobility GBFS bike/scooter feed | `load_gtfs`, `travel_summary_graph`, `get_od_pairs`, `load_gbfs` |
| Test a proposed bus/rail line, timetable, or frequency change ("what-if" transport planning) | `create_gtfs`, `get_gtfs_summary`, `travel_summary_graph`, `save_gtfs` |
| Simulate closing a road, bridge, or transit station and measure network disruption or stop/street centrality | `gdf_to_nx`, `nx_to_rx`, `rx_to_nx`, `nx_to_gdf`, `network_costs`, `plot_graph` |
| Build spatial weights or point/zone proximity graphs using **real road-network distance** (or Euclidean / Manhattan) | `knn_graph`, `fixed_radius_graph`, `delaunay_graph`, `gabriel_graph`, `relative_neighborhood_graph`, `euclidean_minimum_spanning_tree`, `waxman_graph`, `contiguity_graph` |
| Connect multiple urban layers (e.g. buildings, streets, bus stops, POIs, census tracts) into one graph | `bridge_nodes`, `group_nodes`, `place_to_movement_graph` |
| Analyse urban form (buildings, enclosed plots/tessellations, streets) at multiple scales, or build dual (street-as-node) graphs | `morphological_graph`, `morphological_graphs`, `create_tessellation`, `dual_graph`, `place_to_place_graph`, `movement_to_movement_graph` |
| Turn commuting, migration, or bike-share OD tables into weighted spatial flow networks | `od_matrix_to_graph` |
| Find indirect multi-layer connections (e.g. shops within 5 minutes via streets or transit) | `add_metapaths`, `add_metapaths_by_weight` |
| Train Graph Neural Networks on the same urban graph and map predictions back to GIS layers (optional) | `is_torch_available`, `gdf_to_pyg`, `pyg_to_gdf`, `nx_to_pyg`, `pyg_to_nx` |

## Installation

Core installation (Python 3.12-3.14; includes GeoPandas, NetworkX, rustworkx, and DuckDB, without PyTorch):

```bash
pip install city2graph
# or
conda install -c conda-forge city2graph
```

Optional PyTorch Geometric support (only when exporting `Data` / `HeteroData` tensors):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "city2graph[cpu]"
```

For GPU builds (`cu126`, `cu128`, `cu130`, `cu132`), install `torch` and `torchvision` from the matching PyTorch CUDA index before `pip install "city2graph[<extra>]"`. Check availability with `c2g.is_torch_available()`.

## Essential Rules Before Writing Code

1. **Use a projected metric CRS (metres).** Lengths, buffers, search radii, tessellations, and distance thresholds use the CRS units of the input GeoDataFrames. Always call `.to_crs(...)` on WGS84 (`EPSG:4326`) inputs before building graphs or measuring distances.
2. **Know the two graph formats:**
   - **Single-layer (homogeneous):** `(nodes_gdf, edges_gdf)` where `nodes_gdf.index` holds node IDs and `edges_gdf.index` is a MultiIndex `(source_id, target_id)` (or `(source_id, target_id, key)` for multigraphs).
   - **Multi-layer (heterogeneous):** `(nodes_dict, edges_dict)` where `nodes_dict[node_type]` is a GeoDataFrame and `edges_dict[(src_type, relation, dst_type)]` is an edge GeoDataFrame.
3. **Choose GeoDataFrames or NetworkX at creation time:** builders return GeoDataFrames by default (`as_nx=False` or `None`) and return a NetworkX graph when `as_nx=True`. Validate custom inputs early with `c2g.validate_gdf(nodes, edges)`.

## Quick Recipes for Common Use Cases

### 1. Custom Local Roads & Facilities -> Routing, Catchments, and Closure Simulation

Works with any local Shapefile, GeoPackage, or GeoJSON of streets, paths, or corridors:

```python
import geopandas as gpd
import city2graph as c2g

roads = gpd.read_file("my_roads.gpkg").to_crs(epsg=27700)  # projected metres
homes = gpd.read_file("homes.gpkg").to_crs(epsg=27700)
clinics = gpd.read_file("clinics.gpkg").to_crs(epsg=27700)

# Build directed road graph (omit oneway_col if all segments are two-way)
nodes, edges = c2g.segments_to_graph(roads, directed=True, oneway_col="oneway")
edges["travel_time_sec"] = edges.geometry.length / (edges["speed_kph"].fillna(40.0) / 3.6)

# Keep the largest mutually reachable component so one-way stubs do not break routing
nodes, edges = c2g.remove_isolated_components((nodes, edges), directed=True, connectivity="strong")

# Travel time from every home to its 3 nearest clinics within 15 min, snapping onto road edges
access = c2g.network_costs(
    origins=homes,
    destinations=clinics,
    graph=(nodes, edges),
    weight="travel_time_sec",
    directed=True,
    k=3,
    threshold=900,
    connect_to="edge",
    max_connection_distance=250,
    include_connection_distance=True,
)

# 5-, 10-, and 15-minute driving catchments around clinics in one pass
catchments = c2g.create_isochrone(
    nodes=nodes,
    edges=edges,
    center_point=clinics.geometry,
    threshold=[300, 600, 900],
    edge_attr="travel_time_sec",
    method="buffer",
    buffer_distance=30,
    fill_holes=True,
)

# Disruption test: drop a closed bridge/segment and recompute immediately
open_edges = edges.loc[edges["road_id"] != "bridge_01"]
after_closure = c2g.network_costs(
    homes, clinics, graph=(nodes, open_edges), weight="travel_time_sec", directed=True, k=1
)
```

### 2. Overture Maps -> Directed Car, Bike, or Walk Graph

```python
import city2graph as c2g

raw = c2g.load_overture_data(
    place_name="Liverpool, UK",
    types=["segment", "connector"],
    save_to_file=False,
    return_data=True,
)
car_segs = c2g.process_overture_segments(
    segments_gdf=raw["segment"].to_crs(epsg=27700),
    connectors_gdf=raw["connector"].to_crs(epsg=27700),
    travel_mode="car",  # also "bicycle", "foot", "bus", "truck", "all", etc.
    get_speed=True,  # adds max_speed_kph (converts mph automatically)
    get_barriers=False,
)
nodes, edges = c2g.segments_to_graph(car_segs, directed=True, oneway_col="oneway")
edges["travel_time_sec"] = edges.geometry.length / (edges["max_speed_kph"].fillna(50.0) / 3.6)
nodes, edges = c2g.remove_isolated_components((nodes, edges), directed=True, connectivity="strong")
```

### 3. Public Transport: Agency GTFS, Synthetic OSM GTFS (No Feed Needed), or Custom Scenario

```python
import city2graph as c2g

# A) Official GTFS ZIP (handles large multi-million-row feeds in DuckDB)
# con = c2g.load_gtfs("agency_gtfs.zip")

# B) Synthetic GTFS from OpenStreetMap when no agency feed exists
con = c2g.load_osm_transport(
    place_name="Tokyo 23 wards, Japan",
    modes=["subway", "train", "light_rail"],
)
report = c2g.get_gtfs_summary(con)  # inspect generated assumptions and skipped relations

# Stop-to-stop graph (edges include travel_time_sec and frequency)
stop_nodes, transit_edges = c2g.travel_summary_graph(con, directed=True)

# Export as a standard GTFS ZIP if needed elsewhere
c2g.save_gtfs(con, "tokyo_synthetic_gtfs.zip", overwrite=True)
```

To test a **proposed transit line or schedule** from your own tables, call `c2g.create_gtfs(data, services=..., service_date=...)` with `routes`, `stops`, `patterns`, and `stop_sequences` DataFrames (full example in [Workflows and Patterns](references/workflows-and-patterns.md)). Load bike/scooter GBFS directories with `c2g.load_gbfs(path)`.

### 4. Road-Network Spatial Weights, Layer Bridging, and OD Flows

```python
import city2graph as c2g

# Spatial graphs measured along real streets (also supports "euclidean" and "manhattan")
poi_nodes, poi_edges = c2g.knn_graph(pois, k=5, distance_metric="network", network_gdf=road_edges)
zone_nodes, zone_edges = c2g.contiguity_graph(
    zones, contiguity="queen", distance_metric="network", network_gdf=road_edges
)

# Connect custom layers: streets <-> stations within 250 m, and zones -> contained POIs
_, access_edges = c2g.bridge_nodes(
    {"street": walk_nodes, "station": stop_nodes}, proximity_method="fixed_radius", radius=250
)
grouped_nodes, grouped_edges = c2g.group_nodes(zones, pois)

# Commuting / migration / bike-share OD table -> weighted spatial flow graph
flow_nodes, flow_edges = c2g.od_matrix_to_graph(
    od_df,
    zones,
    zone_id_col="zone_id",
    source_col="origin",
    target_col="destination",
    weight_cols=["flow"],
    directed=True,
)
```

### 5. Urban Morphology, Dual Street Networks, Metapaths, and Fast / Optional GNN Backends

```python
import rustworkx as rx
import city2graph as c2g

# Multi-scale urban morphology from custom or Overture buildings + streets
# (For Overture streets, run process_overture_segments with travel_mode=None, get_barriers=True)
by_radius = c2g.morphological_graphs(
    buildings_gdf=buildings,
    segments_gdf=streets,
    center_point=center_pt,
    distances=[300, 600],
    primary_barrier_col=None,  # use "barrier_geometry" for Overture processed segments
)

# Dual (street-segment-as-node) graph for street hierarchy / space-syntax workflows
dual_nodes, dual_edges = c2g.dual_graph((road_nodes, road_edges))

# Indirect connections across a multi-layer graph within a 5-minute travel-time budget
mp_nodes, mp_edges = c2g.add_metapaths_by_weight(
    nodes=node_layers,
    edges=edge_layers,
    weight="travel_time_sec",
    threshold=300,
    new_relation_name="within_5min",
    endpoint_type="amenity",
)

# Fast Rust-backed centrality and back to GeoDataFrames for mapping
G_rx = c2g.nx_to_rx(c2g.gdf_to_nx(road_nodes, road_edges, directed=True))
for idx, score in rx.betweenness_centrality(G_rx).items():
    G_rx[idx]["betweenness"] = score
scored_nodes, _ = c2g.nx_to_gdf(c2g.rx_to_nx(G_rx))

# Optional PyTorch Geometric export and GIS round-trip
if c2g.is_torch_available():
    pyg_graph = c2g.gdf_to_pyg(
        scored_nodes, road_edges, node_feature_cols=["betweenness"], directed=True, keep_geom=True
    )
    mapped_nodes, mapped_edges = c2g.pyg_to_gdf(pyg_graph, keep_geom=True)
```

## Key Guardrails

- **Always reproject to metres first:** geometric buffers, radii, tessellations, and network distances follow the input CRS units.
- **Separate Overture routing and morphology passes:** pass `travel_mode="car"|"bicycle"|"foot"` for directed routing, and keep `travel_mode=None, get_barriers=True` for `morphological_graph`.
- **Use `connectivity="strong"` on directed road networks** before OD routing to remove one-way dead ends.
- **Use `directed=True` or `canonicalize_edges(edges)` before `gdf_to_pyg`** when edges come from a directed source storing both `(u, v)` and `(v, u)` rows.
- **Inspect `get_gtfs_summary(con)` on synthetic GTFS feeds** and state that OSM-generated timetables are modelled schedules unvalidated against agency timetables.
- **Clip water bodies after `create_isochrone(..., method="buffer", fill_holes=True)`** because hole filling removes all interior rings.
- **Cite the paper in academic work:** Sato, Y., Pietrostefani, E., Mahabir, R., & Arribas-Bel, D. (2026), *Computers, Environment and Urban Systems*, 130, 102492 (`https://doi.org/10.1016/j.compenvurbsys.2026.102492`).

## Bundled References

Read these files only when detailed parameter tables or full end-to-end scripts are needed:

- [API Reference](references/api-reference.md): Verified v1.2.0 signatures, parameters, and return types across all eight modules.
- [Workflows and Patterns](references/workflows-and-patterns.md): Complete recipes for custom local GIS data, multimodal walk-plus-transit catchments, proposed transit scenarios, Overture routing and morphology, rustworkx centrality, metapaths, optional PyG round-trips, and troubleshooting.
