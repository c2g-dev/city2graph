# City2Graph End-to-End Workflows and Patterns

Complete recipes for applied spatial analysis, transport planning, custom GIS datasets, urban morphology, network resilience, and optional GeoAI using City2Graph v1.2.0.

## Contents

- [Pattern 1: Custom Local GIS Data (Roads, Buildings, Facilities, and Closure Simulation)](#pattern-1-custom-local-gis-data-roads-buildings-facilities-and-closure-simulation)
- [Pattern 2: Multimodal Walk + Public Transport Accessibility](#pattern-2-multimodal-walk--public-transport-accessibility-real-gtfs-synthetic-osm-gtfs-or-proposed-lines)
- [Pattern 3: Overture Maps Directed Routing vs Multi-Scale Urban Morphology](#pattern-3-overture-maps-directed-routing-vs-multi-scale-urban-morphology)
- [Pattern 4: Fast Centrality and Network-Distance Spatial Weights via rustworkx](#pattern-4-fast-centrality-and-network-distance-spatial-weights-via-rustworkx)
- [Pattern 5: Multi-Layer Metapaths and Optional PyTorch Geometric Round-Trip](#pattern-5-multi-layer-metapaths-and-optional-pytorch-geometric-round-trip)
- [Troubleshooting Checklist](#troubleshooting-checklist)
- [Citation](#citation)

## Pattern 1: Custom Local GIS Data (Roads, Buildings, Facilities, and Closure Simulation)

Use your own municipal, commercial, or project Shapefiles/GeoPackages directly without depending on external map downloads:

```python
import geopandas as gpd
import city2graph as c2g

crs = "EPSG:27700"  # Metric CRS for the study area

# 1. Load custom vector layers
roads = gpd.read_file("roads.gpkg").to_crs(crs)
buildings = gpd.read_file("buildings.gpkg").to_crs(crs)
homes = gpd.read_file("homes.gpkg").to_crs(crs)
hospitals = gpd.read_file("hospitals.gpkg").to_crs(crs)

# 2. Build a directed road graph with custom speeds and one-way tags
road_nodes, road_edges = c2g.segments_to_graph(
    roads,
    directed=True,
    oneway_col="oneway",  # omit if all roads are two-way
)
road_edges["travel_time_sec"] = road_edges.geometry.length / (
    road_edges["speed_kph"].fillna(40.0) / 3.6
)
road_nodes, road_edges = c2g.remove_isolated_components(
    (road_nodes, road_edges),
    directed=True,
    connectivity="strong",
)

# 3. Sparse OD travel times (homes -> nearest 2 hospitals within 20 min, snapped onto road edges)
baseline_access = c2g.network_costs(
    origins=homes,
    destinations=hospitals,
    graph=(road_nodes, road_edges),
    weight="travel_time_sec",
    directed=True,
    k=2,
    threshold=1200,
    connect_to="edge",
    max_connection_distance=250,
    include_connection_distance=True,
)

# 4. Simulate closing specific road segments (e.g. flood or bridge closure) and compare impact
open_edges = road_edges.loc[~road_edges["segment_id"].isin(["bridge_north", "tunnel_east"])]
disrupted_access = c2g.network_costs(
    origins=homes,
    destinations=hospitals,
    graph=(road_nodes, open_edges),
    weight="travel_time_sec",
    directed=True,
    k=2,
    threshold=1200,
    connect_to="edge",
)

# 5. Build a custom urban morphology graph from the same local buildings and roads
morph_nodes, morph_edges = c2g.morphological_graph(
    buildings_gdf=buildings,
    segments_gdf=roads,
    primary_barrier_col=None,
)
```

---

## Pattern 2: Multimodal Walk + Public Transport Accessibility (Real GTFS, Synthetic OSM GTFS, or Proposed Lines)

Build a combined walking and public transport graph to compute street-hugging multimodal isochrones and OD travel times, whether an official GTFS ZIP exists or not.

```python
import geopandas as gpd
from shapely.geometry import Point
import city2graph as c2g

crs = "EPSG:6677"  # Metric CRS for Tokyo
walking_speed = 1.25  # m/s (~4.5 km/h)

# 1. Synthetic GTFS from OpenStreetMap (swap with c2g.load_gtfs("feed.zip") when an official feed exists)
con = c2g.load_osm_transport(
    place_name="Tokyo 23 wards, Japan",
    modes=["subway", "train", "light_rail"],
)
summary = c2g.get_gtfs_summary(con)["summary"]
print(summary[["pattern_count", "stop_count", "service_days", "excluded_relation_count"]])

rail_nodes, rail_edges = c2g.travel_summary_graph(con, directed=True)
rail_nodes = rail_nodes.to_crs(crs)
rail_edges = rail_edges.to_crs(crs)

# 2. Walking street network from Overture Maps (or load your own projected street file)
area = c2g.get_boundaries("Tokyo 23 wards, Japan")
street_data = c2g.load_overture_data(
    area=area,
    types=["segment", "connector"],
    save_to_file=False,
    return_data=True,
)
walk_segs = c2g.process_overture_segments(
    segments_gdf=street_data["segment"].to_crs(crs),
    connectors_gdf=street_data["connector"].to_crs(crs),
    travel_mode="foot",
    get_barriers=False,
)
walk_nodes, walk_edges = c2g.segments_to_graph(walk_segs, directed=True, oneway_col="oneway")
walk_edges["travel_time_sec"] = walk_edges.geometry.length / walking_speed

# 3. Connect streets and stations within 250 m walking access
node_layers = {
    "street": walk_nodes[["geometry"]],
    "station": rail_nodes[["geometry"]],
}
_, access_edges = c2g.bridge_nodes(
    node_layers,
    proximity_method="fixed_radius",
    radius=250,
)

# 4. Assemble multimodal graph with a 3-minute boarding penalty when entering a station
rail_type = ("station", "ride", "station")
edge_layers = {
    ("street", "walk", "street"): walk_edges[["geometry", "travel_time_sec"]],
    rail_type: rail_edges[["geometry", "travel_time_sec"]],
}
for edge_type, conn in access_edges.items():
    boarding_penalty = 180.0 if edge_type[2] == "station" else 0.0
    edge_layers[edge_type] = conn.assign(
        geometry=None,
        travel_time_sec=conn["weight"] / walking_speed + boarding_penalty,
    )

multimodal = c2g.gdf_to_nx(
    nodes=node_layers,
    edges=edge_layers,
    directed=True,
    multigraph=True,
)

# 5. 10-, 20-, and 30-minute multimodal isochrones in one pass
# cut_edge_types uses rail and access links for reachability while drawing only reachable streets
origin_pt = gpd.GeoSeries([Point(139.7671, 35.6812)], crs=4326).to_crs(crs).iloc[0]
origin_node = walk_nodes.distance(origin_pt).idxmin()

isochrones = c2g.create_isochrone(
    graph=multimodal,
    center_point=walk_nodes.geometry.loc[origin_node],
    threshold=[600, 1200, 1800],
    edge_attr="travel_time_sec",
    cut_edge_types=[rail_type, *access_edges],
    method="buffer",
    buffer_distance=20,
    fill_holes=True,
)

# 6. Multimodal OD travel times snapping origins/destinations only onto the street layer
# od_df = c2g.network_costs(
#     origins=origins_gdf,
#     destinations=destinations_gdf,
#     graph=(node_layers, edge_layers),
#     weight="travel_time_sec",
#     directed=True,
#     threshold=1800,
#     connect_node_types="street",
# )
```

### Testing a Proposed Transit Line ("What-If" Scenario From Custom Tables)

Create a GTFS feed from your own routes, stops, stop orders, and service intervals, inspect assumptions, build the transit graph, and optionally export a standard `.zip`:

```python
import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point
import city2graph as c2g

routes = pd.DataFrame([{"route_id": "BRT1", "route_short_name": "BRT1", "route_type": 3}])
stops = gpd.GeoDataFrame(
    {"stop_id": ["A", "B", "C"], "stop_name": ["West", "Central", "East"]},
    geometry=[Point(-2.99, 53.40), Point(-2.98, 53.40), Point(-2.97, 53.40)],
    crs=4326,
)
patterns = gpd.GeoDataFrame(
    {"pattern_id": ["local"], "route_id": ["BRT1"], "direction_id": [0]},
    geometry=[LineString([(-2.99, 53.40), (-2.98, 53.40), (-2.97, 53.40)])],
    crs=4326,
)
stop_sequences = pd.DataFrame(
    {"pattern_id": ["local"] * 3, "stop_sequence": [0, 1, 2], "stop_id": ["A", "B", "C"]}
)

con = c2g.create_gtfs(
    {"routes": routes, "stops": stops, "patterns": patterns, "stop_sequences": stop_sequences},
    service_date="20261104",
    start_time="07:00:00",
    end_time="09:00:00",
    headway_secs=600,
)
stop_nodes, transit_edges = c2g.travel_summary_graph(con, directed=True)
c2g.save_gtfs(con, "proposed_brt_gtfs.zip", overwrite=True)
```

---

## Pattern 3: Overture Maps Directed Routing vs Multi-Scale Urban Morphology

One Overture Maps download feeds both a mode-filtered directed road network and a multi-scale urban morphology graph:

```python
import geopandas as gpd
from shapely.geometry import Point
import city2graph as c2g

raw = c2g.load_overture_data(
    place_name="Liverpool, UK",
    types=["segment", "connector", "building"],
    save_to_file=False,
    return_data=True,
)
segments = raw["segment"].to_crs(epsg=27700)
connectors = raw["connector"].to_crs(epsg=27700)
buildings = raw["building"].to_crs(epsg=27700)

# Branch A: Strongly connected directed car network with speed limits
car_segs = c2g.process_overture_segments(
    segments_gdf=segments,
    connectors_gdf=connectors,
    travel_mode="car",
    get_speed=True,
    get_barriers=False,
)
car_nodes, car_edges = c2g.segments_to_graph(car_segs, directed=True, oneway_col="oneway")
car_edges["travel_time_sec"] = car_edges.geometry.length / (
    car_edges["max_speed_kph"].fillna(50.0) / 3.6
)
car_nodes, car_edges = c2g.remove_isolated_components(
    (car_nodes, car_edges), directed=True, connectivity="strong"
)

# Branch B: Multi-scale urban morphology graphs (keep travel_mode=None, get_barriers=True)
morph_segs = c2g.process_overture_segments(
    segments_gdf=segments,
    connectors_gdf=connectors,
    get_barriers=True,
)
center = gpd.GeoSeries([Point(-2.9879, 53.4063)], crs=4326).to_crs(epsg=27700)
graphs_by_radius = c2g.morphological_graphs(
    buildings_gdf=buildings,
    segments_gdf=morph_segs,
    center_point=center,
    distances=[300, 600],
    primary_barrier_col="barrier_geometry",
)
nodes_600, edges_600 = graphs_by_radius[600]
```

---

## Pattern 4: Fast Centrality and Network-Distance Spatial Weights via rustworkx

Compute street-network spatial graphs or run fast Rust-backed centrality on large graphs, then return results to GeoDataFrames for mapping:

```python
import rustworkx as rx
import city2graph as c2g

# Network-distance KNN over POIs (use network_weight="travel_time_sec" for travel-time weights)
poi_nodes, poi_edges = c2g.knn_graph(
    pois_gdf,
    k=5,
    distance_metric="network",
    network_gdf=road_edges,
)

# Run fast betweenness centrality in rustworkx and round-trip back to GeoDataFrames
G_nx = c2g.gdf_to_nx(road_nodes, road_edges, directed=True)
G_rx = c2g.nx_to_rx(G_nx)
for rx_idx, score in rx.betweenness_centrality(G_rx).items():
    G_rx[rx_idx]["betweenness"] = score

nodes_with_bc, edges_out = c2g.nx_to_gdf(c2g.rx_to_nx(G_rx))
```

For sparse OD matrices suitable for gravity models or spatial econometrics, call `c2g.network_cost_matrix(origins, destinations, graph=(road_nodes, road_edges), weight="travel_time_sec", threshold=900)`.

---

## Pattern 5: Multi-Layer Metapaths and Optional PyTorch Geometric Round-Trip

Convert a street network to its dual (street-segment-as-node) representation, attach POIs, derive multi-hop or travel-time connections, and optionally export to PyG `HeteroData` and back to GeoDataFrames:

```python
import city2graph as c2g

# 1. Dual street graph (segments become nodes; shared intersections become edges)
dual_nodes, dual_edges = c2g.dual_graph((road_nodes, road_edges))

# 2. Bridge amenities to their nearest street segment
node_layers = {"amenity": amenities_gdf, "segment": dual_nodes}
edge_layers = {("segment", "connects_to", "segment"): dual_edges}
_, bridged = c2g.bridge_nodes(
    nodes_dict=node_layers,
    proximity_method="knn",
    source_node_types=["amenity"],
    target_node_types=["segment"],
    k=1,
)
edge_layers.update(bridged)

# 3. Materialise explicit 2-hop street metapath: amenity -> segment -> segment -> amenity
sequence = [
    ("amenity", "is_nearby", "segment"),
    ("segment", "connects_to", "segment"),
    ("segment", "is_nearby", "amenity"),
]
mp_nodes, mp_edges = c2g.add_metapaths(
    nodes=node_layers,
    edges=edge_layers,
    sequence=sequence,
    new_relation_name="is_2_hop_nearby",
)

# 4. Optional PyTorch Geometric export and GIS round-trip
if c2g.is_torch_available():
    hetero = c2g.gdf_to_pyg(
        nodes=mp_nodes,
        edges=mp_edges,
        node_feature_cols={"amenity": ["feature_a"], "segment": ["length"]},
        keep_geom=True,
    )
    # Attach model predictions or cluster labels to hetero["amenity"], then map back
    mapped_nodes, mapped_edges = c2g.pyg_to_gdf(hetero, keep_geom=True)
```

---

## Troubleshooting Checklist

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Distances, radii, or buffers look absurdly large or cover the entire city | Input GeoDataFrames are still in `EPSG:4326` (degrees) | Reproject every input layer to a shared projected metric CRS via `.to_crs(...)`. |
| `morphological_graph` drops footways or fails to enclose blocks cleanly | Overture segments were filtered with `travel_mode="car"` | Run a separate `process_overture_segments(..., travel_mode=None, get_barriers=True)` pass for morphology. |
| `network_costs` returns missing pairs on a directed road extract | One-way boundary stubs create unreachable dead ends | Run `remove_isolated_components((nodes, edges), directed=True, connectivity="strong")` first. |
| `gdf_to_nx` or `gdf_to_pyg` raises an index error on edges | Edge GeoDataFrame lacks a `(source_id, target_id)` MultiIndex matching node IDs | Set `edges.set_index(["source", "target"])` and verify with `c2g.validate_gdf(nodes, edges)`. |
| `create_isochrone(method="buffer", fill_holes=True)` fills over a lake or river | `fill_holes=True` removes every interior ring unconditionally | Clip the returned isochrone GeoDataFrame against a land-area polygon after generation. |
| `gdf_to_pyg` raises `Ambiguous undirected input` | Edges come from a directed source with reciprocal `(u, v)` and `(v, u)` rows while `directed=False` | Pass `directed=True` to `gdf_to_pyg`, or collapse edges with `c2g.canonicalize_edges(edges)` before conversion. |
| Undirected graph has duplicate `(u, v)` and `(v, u)` edge rows | Input contains both directions | Deduplicate with `c2g.canonicalize_edges(edges)`, or explicitly double edges with `c2g.symmetrize_edges(edges)`. |
| `ImportError` when calling `gdf_to_pyg` | Core `city2graph` was installed without PyTorch Geometric | Install `torch` + `torchvision` from the matching wheel index, then install `"city2graph[cpu]"` or a CUDA extra; gate optional paths with `c2g.is_torch_available()`. |

## Citation

Any research or software using City2Graph should cite:

```bibtex
@article{sato2026city2graph,
  title = {City2Graph: A Python library for Heterogeneous Graph Neural Networks and spatial analysis in urban systems},
  author = {Sato, Yuta and Pietrostefani, Elisabetta and Mahabir, Ron and Arribas-Bel, Daniel},
  journal = {Computers, Environment and Urban Systems},
  volume = {130},
  pages = {102492},
  year = {2026},
  issn = {0198-9715},
  doi = {10.1016/j.compenvurbsys.2026.102492},
  url = {https://www.sciencedirect.com/science/article/pii/S0198971526000943}
}
```
