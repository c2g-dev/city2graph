---
seo_title: "Morphological & Directed Road Graphs from Overture Maps"
description: "Process Overture Maps roads into directed graphs and strongly connected components, build morphological graphs of Liverpool, and export to NetworkX and PyG."
social_image: assets/examples/morphology_overture_graph.png
social_image_alt: "Heterogeneous morphological graph of Liverpool city centre built from Overture Maps buildings, tessellation cells and street segments"
social_image_width: 1123
social_image_height: 1090
date_published: "2025-12-09"
date_modified: "2026-11-29"
about:
  - "Urban morphology"
  - "Overture Maps"
  - "Directed road networks"
  - "OpenStreetMap"
  - "Heterogeneous graphs"
faq:
  - question: "What is a morphological graph in City2Graph?"
    answer: "A morphological graph is a heterogeneous graph with two node types, place (enclosed tessellation cells around buildings) and movement (street segments), linked by three edge types: place-to-place contiguity (touched_to), movement-to-movement street connectivity (connected_to) and place-to-movement street frontage (faced_to)."
  - question: "How does process_overture_segments handle one-way streets and speed limits?"
    answer: "Passing travel_mode evaluates Overture access_restrictions, road_flags and default road-class access at the midpoint of each split segment, drops segments impassable in both directions, and adds a oneway column with values both, forward or backward. Passing get_speed=True adds max_speed_kph in km/h, converting mph limits automatically."
  - question: "What does oneway_col do in segments_to_graph?"
    answer: "When directed=True and oneway_col is specified, segments_to_graph expands each physical road row into permitted directed edges. Bidirectional segments emit both a forward edge and a geometry-reversed backward edge marked reversed=True; one-way segments emit a single directed edge in their permitted direction, and closed segments are omitted."
  - question: "When should I use strong connectivity in remove_isolated_components?"
    answer: "Use connectivity='strong' with directed=True on directed vehicle or cycling graphs before shortest-path or origin-destination routing. Weak connectivity retains dead-end one-way sources and sinks that are unreachable in one direction; strong connectivity keeps only the largest set of mutually reachable nodes."
  - question: "Why does morphological_graph use travel_mode=None on Overture segments?"
    answer: "Enclosed tessellation relies on every physical road segment as a spatial partition, with bridges and tunnels excluded via barrier_geometry. Leaving travel_mode=None with get_barriers=True preserves all physical road segments and keeps one row per segment for morphological_graph, whereas travel_mode='car' filters out pedestrian ways and adds directed routing metadata."
  - question: "Can I run the same morphological workflow on OpenStreetMap data?"
    answer: "Yes. Download streets and building footprints with OSMnx, convert the street graph to GeoDataFrames with nx_to_gdf, reproject both layers to a metric CRS and pass them to morphological_graph with primary_barrier_col=None."
---

# Morphological Graphs from Overture Maps and OpenStreetMap

City2Graph turns [Overture Maps](https://overturemaps.org/) transportation and building data into two complementary spatial graphs in Python: a directed, mode-specific road network for routing and accessibility, and a heterogeneous morphological graph linking enclosed building plots to the street network. This tutorial runs the full workflow for Liverpool, UK, exports the resulting graphs to PyTorch Geometric and NetworkX, and repeats the morphological graph construction with OpenStreetMap data via OSMnx.

[![Heterogeneous morphological graph of Liverpool city centre built from Overture Maps buildings, tessellation cells and street segments](../assets/examples/morphology_overture_graph.png)](../assets/examples/morphology_overture_graph.png)

<small>Buildings and road segments: Overture Maps (`2026-11-18.0` release).</small>

## Workflow overview { #workflow-overview }

Starting from the same Overture Maps segments and connectors, `process_overture_segments` supports two downstream tasks:

- **Directed road graphs**: pass `travel_mode` (such as `"car"`, `"bicycle"` or `"foot"`) and `get_speed=True` to evaluate Overture access rules and speed limits, expand one-way and two-way roads into directed edges with `segments_to_graph(..., directed=True, oneway_col="oneway")`, and retain mutually reachable intersections with `remove_isolated_components(..., directed=True, connectivity="strong")`.
- **Heterogeneous morphological graphs**: keep the default `travel_mode=None` with `get_barriers=True` to build `barrier_geometry` from grade-separation rules, tessellate urban plots with `morphological_graph`, and export typed node and edge layers to PyTorch Geometric (`gdf_to_pyg`) or NetworkX (`gdf_to_nx`).

<div class="gtfs-flowchart" markdown="1">

```mermaid
%%{init: {"flowchart": {"padding": 8, "rankSpacing": 24, "nodeSpacing": 22}}}%%
flowchart LR
    O["Overture Maps<br/>segments, connectors, buildings"] -->|load_overture_data| P["process_overture_segments"]
    P -->|travel_mode='car', get_speed=True| S["segments_to_graph<br/>directed=True, oneway_col='oneway'"]
    S -->|remove_isolated_components<br/>connectivity='strong'| D["Strongly connected<br/>directed road graph"]
    P -->|get_barriers=True| M["morphological_graph"]
    M -->|gdf_to_pyg / gdf_to_nx| H["Heterogeneous graph<br/>PyG HeteroData & NetworkX"]
```

</div>

## 1. Load Overture Maps data for Liverpool { #load-overture-data }

`load_overture_data` geocodes `"Liverpool, UK"` and downloads building footprints, transportation segments and junction connectors directly from Overture Maps as GeoJSON files. Project all three layers to British National Grid (`EPSG:27700`) so lengths, areas and buffer distances are measured in metres.

```python
import geopandas as gpd
import numpy as np
from shapely import Point

import city2graph as c2g

# Download Liverpool buildings, segments and connectors from Overture Maps
c2g.load_overture_data(
    place_name="Liverpool, UK",
    types=["segment", "building", "connector"],
    output_dir="./data/overturemaps",
    prefix="liverpool_",
    save_to_file=True,
    return_data=False,
)

# Load and reproject to British National Grid (metres)
buildings_gdf = gpd.read_file("./data/overturemaps/liverpool_building.geojson").to_crs(epsg=27700)
segments_gdf = gpd.read_file("./data/overturemaps/liverpool_segment.geojson").to_crs(epsg=27700)
connectors_gdf = gpd.read_file("./data/overturemaps/liverpool_connector.geojson").to_crs(epsg=27700)

print(f"Buildings:  {len(buildings_gdf):,}")
print(f"Segments:   {len(segments_gdf):,}")
print(f"Connectors: {len(connectors_gdf):,}")
print(f"Subtypes:   {segments_gdf['subtype'].value_counts().to_dict()}")
```

```text
Buildings:  141,177
Segments:   41,865
Connectors: 54,842
Subtypes:   {'road': 41489, 'rail': 372, 'water': 4}
```

## 2. Build a directed Overture road graph { #directed-overture-roads }

### 2.1 Filter by travel mode, one-way access and speed limits { #overture-travel-mode }

Overture transportation segments encode road classes, `access_restrictions`, `road_flags` (such as construction or abandonment) and `speed_limits` using linear-referencing ranges along each geometry. Calling `process_overture_segments` with `travel_mode="car"` and `get_speed=True`:

1. Splits each segment at its connector positions and clusters nearby endpoints within `threshold` metres.
2. Evaluates mode-specific access rules at the midpoint of each split segment, dropping rail, water, pedestrian-only, private and impassable roads.
3. Adds a `oneway` column (`"both"`, `"forward"` or `"backward"`) while keeping one physical row per segment.
4. Normalises posted speed limits into `max_speed_kph` (converting UK `mph` limits to km/h and marking unposted segments as `NaN`).

<!-- morph-overture:directed-process -->
```python
car_segments = c2g.process_overture_segments(
    segments_gdf=segments_gdf,
    connectors_gdf=connectors_gdf,
    travel_mode="car",
    get_speed=True,
    get_barriers=False,
)

print(f"Passable car segments: {len(car_segments):,}")
print("Oneway breakdown:", car_segments["oneway"].value_counts().to_dict())
print(
    f"Posted speed limits: {car_segments['max_speed_kph'].notna().sum():,} "
    f"/ {len(car_segments):,}"
)
print("Top posted speeds (km/h):", car_segments["max_speed_kph"].round(1).value_counts().head(5).to_dict())
```

```text
Passable car segments: 45,793
Oneway breakdown: {'both': 37632, 'forward': 8145, 'backward': 16}
Posted speed limits: 19,383 / 45,793
Top posted speeds (km/h): {32.2: 10723, 48.3: 6896, 64.4: 1370, 16.1: 226, 24.1: 95}
```

The three most frequent speeds (`32.2`, `48.3` and `64.4` km/h) correspond to UK `20`, `30` and `40` mph limits converted to km/h. Passing `travel_mode="foot"` instead retains footways, steps and pedestrian streets (`65,794` physical segments in this snapshot, of which `65,763` are bidirectional and `31` are forward-only).

??? reference "Supported travel modes and `oneway_col` values"

    `process_overture_segments(travel_mode=...)` follows Overture's `TravelMode` inheritance hierarchy (`car` inherits rules scoped to `motor_vehicle` and `vehicle`; `bicycle` inherits `vehicle`; `foot` is separate):

    | `travel_mode` | Scope |
    | --- | --- |
    | `None` (default) | Skips routing rule evaluation and keeps all input segments without adding `oneway`. |
    | `"all"` | Keeps `subtype == "road"` segments and applies only mode-unscoped rules. |
    | `"car"`, `"motorcycle"`, `"bus"`, `"truck"`, `"hgv"`, `"hov"`, `"emergency"`, `"motor_vehicle"`, `"vehicle"` | Evaluates road-class defaults and matching `access_restrictions` for motorised or general vehicles. |
    | `"bicycle"` | Retains cycleways, paths, tracks and ordinary roads open to bicycles. |
    | `"foot"` | Retains footways, steps, bridleways, pedestrian streets, paths, tracks and ordinary roads open to pedestrians. |

    `segments_to_graph(directed=True, oneway_col=...)` accepts Overture's `oneway` column as well as OSM-style tags:

    | Direction | Recognised values | Emitted edges |
    | --- | --- | --- |
    | Forward only | `True`, `1`, `"yes"`, `"true"`, `"1"`, `"forward"` | Forward edge (`reversed=False`) |
    | Backward only | `-1`, `"-1"`, `"reverse"`, `"backward"` | Geometry-reversed edge (`reversed=True`) |
    | Bidirectional | `False`, `0`, `"no"`, `"false"`, `"0"`, `"both"`, `""`, `None`/`NaN` | Forward (`reversed=False`) and reversed (`reversed=True`) edges |
    | Closed | `"none"`, `"closed"` | Omitted |

### 2.2 Expand physical segments into a directed graph { #oneway-segments-to-graph }

Pass `directed=True` and `oneway_col="oneway"` to `segments_to_graph` to convert the physical car segments into a directed road graph. Every `"both"` segment produces two directed arcs (one forward, one with reversed active geometry and `reversed=True`), while `"forward"` and `"backward"` segments emit a single directed arc in their permitted heading.

<!-- morph-overture:directed-graph -->
```python
car_nodes, car_edges = c2g.segments_to_graph(
    car_segments,
    directed=True,
    oneway_col="oneway",
)
car_edges["travel_time_sec"] = car_edges["length"] / (
    car_edges["max_speed_kph"].fillna(50.0) / 3.6
)

print(f"Directed car graph: {len(car_nodes):,} nodes, {len(car_edges):,} edges")
print("Reversed edge counts:", car_edges["reversed"].value_counts().to_dict())
```

```text
Directed car graph: 39,561 nodes, 83,410 edges
Reversed edge counts: {False: 45769, True: 37641}
```

### 2.3 Extract the largest strongly connected component { #strong-connectivity }

Real-world road extracts contain disconnected islands and one-way traps (slip roads, gated loops or boundary stubs where vehicles can enter but leave only outside the clipped boundary, or vice versa). `remove_isolated_components` supports both `connectivity="weak"` and `connectivity="strong"` when `directed=True`:

- `connectivity="weak"` ignores edge direction and keeps the largest weakly connected cluster.
- `connectivity="strong"` keeps the largest strongly connected component so every remaining pair of intersections has a valid directed path in both directions.

<!-- morph-overture:strong-connectivity -->
```python
weak_nodes, weak_edges = c2g.remove_isolated_components(
    (car_nodes, car_edges),
    directed=True,
    connectivity="weak",
)
strong_nodes, strong_edges = c2g.remove_isolated_components(
    (car_nodes, car_edges),
    directed=True,
    connectivity="strong",
)
G_car = c2g.gdf_to_nx(
    nodes=strong_nodes,
    edges=strong_edges,
    directed=True,
    multigraph=True,
)

print(f"Raw directed graph:          {len(car_nodes):,} nodes, {len(car_edges):,} edges")
print(f"Weakly connected component:  {len(weak_nodes):,} nodes, {len(weak_edges):,} edges")
print(f"Strongly connected component:{len(strong_nodes):,} nodes, {len(strong_edges):,} edges")
print(f"NetworkX graph: directed={G_car.is_directed()}, multigraph={G_car.is_multigraph()}")
```

```text
Raw directed graph:          39,561 nodes, 83,410 edges
Weakly connected component:  38,696 nodes, 82,200 edges
Strongly connected component:38,417 nodes, 81,826 edges
NetworkX graph: directed=True, multigraph=True
```

Switching from weak to strong connectivity removes `279` nodes and `374` directed edges in Liverpool that belong to one-way sinks or sources along the riverfront, ring roads and city boundary. The resulting `strong_edges` table has a median segment travel time of `2.42` seconds (`mean 3.68` s, `max 91.52` s) and feeds directly into [`network_costs`](../api/utils.md#network-costs) or [`create_isochrone`](../api/utils.md).

[![Liverpool directed car network from Overture Maps showing two-way streets, one-way direction arrows in the city centre, and nodes removed by strong connectivity](../assets/examples/overture_directed_car_network.png)](../assets/examples/overture_directed_car_network.png)

??? example "Plot the directed car network and city-centre zoom"

    ```python
    import contextily as ctx
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    center_point = gpd.GeoSeries([Point(-2.9879004, 53.4062724)], crs="EPSG:4326").to_crs(epsg=27700)
    strong_edges_3857 = strong_edges.to_crs(3857)
    weak_only_edges = weak_edges.loc[weak_edges.index.difference(strong_edges.index)].to_crs(3857)
    dropped_nodes = weak_nodes.loc[weak_nodes.index.difference(strong_nodes.index)].to_crs(3857)
    center_3857 = center_point.to_crs(3857).iloc[0]

    two_way = strong_edges_3857[strong_edges_3857["oneway"] == "both"]
    one_way = strong_edges_3857[strong_edges_3857["oneway"].isin(["forward", "backward"])]

    fig, (ax_city, ax_zoom) = plt.subplots(
        1, 2, figsize=(16, 8.2), facecolor="white", gridspec_kw={"width_ratios": [0.72, 1.0]}
    )
    xmin, ymin, xmax, ymax = strong_edges_3857.total_bounds
    pad_x, pad_y = (xmax - xmin) * 0.05, (ymax - ymin) * 0.05
    ax_city.set_xlim(xmin - pad_x, xmax + pad_x)
    ax_city.set_ylim(ymin - pad_y, ymax + pad_y)
    ax_city.set_aspect("equal")
    ctx.add_basemap(ax_city, source=ctx.providers.Esri.WorldGrayCanvas, zoom=12, alpha=0.55, attribution="")
    two_way.plot(ax=ax_city, color="#559fc9", linewidth=0.55, alpha=0.8, zorder=3)
    one_way.plot(ax=ax_city, color="#e05a47", linewidth=0.9, alpha=0.92, zorder=4)
    dropped_nodes.plot(ax=ax_city, color="#f59e0b", edgecolor="#78350f", linewidth=0.4, markersize=14, zorder=5)
    zoom_r = 950
    ax_city.plot(
        [center_3857.x - zoom_r, center_3857.x + zoom_r, center_3857.x + zoom_r, center_3857.x - zoom_r, center_3857.x - zoom_r],
        [center_3857.y - zoom_r, center_3857.y - zoom_r, center_3857.y + zoom_r, center_3857.y + zoom_r, center_3857.y - zoom_r],
        color="#1e293b", linewidth=1.3, linestyle="--", zorder=6,
    )
    ax_city.set_title("Liverpool directed car network (strongly connected)", fontsize=12.5, fontweight="bold")
    ax_city.set_axis_off()

    ax_zoom.set_xlim(center_3857.x - zoom_r, center_3857.x + zoom_r)
    ax_zoom.set_ylim(center_3857.y - zoom_r, center_3857.y + zoom_r)
    ax_zoom.set_aspect("equal")
    ctx.add_basemap(ax_zoom, source=ctx.providers.Esri.WorldGrayCanvas, zoom=15, alpha=0.6, attribution="")
    bbox = (center_3857.x - zoom_r, center_3857.y - zoom_r, center_3857.x + zoom_r, center_3857.y + zoom_r)
    two_way.cx[bbox[0]:bbox[2], bbox[1]:bbox[3]].plot(ax=ax_zoom, color="#559fc9", linewidth=1.6, alpha=0.85, zorder=3)
    weak_only_edges.cx[bbox[0]:bbox[2], bbox[1]:bbox[3]].plot(ax=ax_zoom, color="#f59e0b", linewidth=1.6, linestyle=":", zorder=4)
    one_way_zoom = one_way.cx[bbox[0]:bbox[2], bbox[1]:bbox[3]]
    one_way_zoom.plot(ax=ax_zoom, color="#e05a47", linewidth=2.1, alpha=0.95, zorder=5)
    for _, row in one_way_zoom.iterrows():
        if row.geometry is not None and row.geometry.length >= 45:
            p1 = row.geometry.interpolate(0.45, normalized=True)
            p2 = row.geometry.interpolate(0.62, normalized=True)
            ax_zoom.annotate("", xy=(p2.x, p2.y), xytext=(p1.x, p1.y), arrowprops=dict(arrowstyle="-|>", color="#b91c1c", lw=0.0, mutation_scale=10), zorder=6)
    dropped_nodes.cx[bbox[0]:bbox[2], bbox[1]:bbox[3]].plot(ax=ax_zoom, color="#f59e0b", edgecolor="#78350f", linewidth=0.7, markersize=36, zorder=7)
    legend = ax_zoom.legend(
        handles=[
            Line2D([], [], color="#559fc9", linewidth=2.2, label="Two-way road (forward & reversed edges)"),
            Line2D([], [], color="#e05a47", linewidth=2.4, label="One-way road (permitted heading)"),
            Line2D([], [], color="#f59e0b", marker="o", linestyle="none", markeredgecolor="#78350f", markersize=6, label=f"Removed by strong connectivity ({len(dropped_nodes):,} nodes)"),
        ],
        loc="lower right", framealpha=0.96, facecolor="white", edgecolor="#e2e8f0",
    )
    legend.set_zorder(10)
    ax_zoom.set_title("Liverpool city centre: one-way directionality", fontsize=12.5, fontweight="bold")
    ax_zoom.set_axis_off()
    plt.show()
    ```

## 3. Build the morphological graph of Liverpool city centre { #morphological-graph }

![Three-step morphological graph construction: define neighbourhood extent, create enclosed tessellation around buildings using street barriers, and convert contiguities into a heterogeneous graph](../assets/figures/morph_net_process.png)

Enclosed urban tessellation uses every physical road segment to partition space into street blocks, excluding grade-separated bridges and tunnels so they do not slice across surface enclosures. Keep the default `travel_mode=None` with `get_barriers=True` in `process_overture_segments` to generate the `barrier_geometry` column while retaining all physical road segments.

<!-- morph-overture:barriers -->
```python
road_segments = segments_gdf[segments_gdf["subtype"] == "road"].copy()
road_segments = c2g.process_overture_segments(
    segments_gdf=road_segments,
    get_barriers=True,
    connectors_gdf=connectors_gdf,
)

print(f"Processed road segments: {len(road_segments):,}")
print(
    "Barrier geometry types:",
    road_segments["barrier_geometry"].geom_type.fillna("None").value_counts().to_dict(),
)
```

```text
Processed road segments: 73,469
Barrier geometry types: {'LineString': 72628, 'None': 620, 'MultiLineString': 221}
```

The `620` rows with `None` in `barrier_geometry` are full-length bridges or tunnels derived from Overture's `level_rules`, while `221` `MultiLineString` rows exclude partial grade-separated spans.

Next, select a 1 km study window around Liverpool city centre (`53.4063° N, 2.9879° W`) so tessellation operates on the city-centre subset rather than the full metropolitan footprint, and call `morphological_graph` with a `500` m network radius and `300` m `clipping_buffer`:

<!-- morph-overture:morph-graph -->
```python
center_point = gpd.GeoSeries([Point(-2.9879004, 53.4062724)], crs="EPSG:4326").to_crs(epsg=27700)
study_area = center_point.buffer(1000).iloc[0]

local_buildings = buildings_gdf[buildings_gdf.intersects(study_area)].copy()
local_roads = road_segments[road_segments.intersects(study_area)].copy()

morpho_nodes, morpho_edges = c2g.morphological_graph(
    buildings_gdf=local_buildings,
    segments_gdf=local_roads,
    center_point=center_point,
    distance=500,
    clipping_buffer=300,
    primary_barrier_col="barrier_geometry",
    contiguity="queen",
    keep_buildings=True,
    keep_segments=True,
)

print(f"Place spaces:    {len(morpho_nodes['place']):,}")
print(f"Movement spaces: {len(morpho_nodes['movement']):,}")
for edge_type, edge_gdf in morpho_edges.items():
    print(f"  {edge_type}: {len(edge_gdf):,}")
```

```text
Place spaces:    935
Movement spaces: 1,026
  ('place', 'touched_to', 'place'): 623
  ('movement', 'connected_to', 'movement'): 2,074
  ('place', 'faced_to', 'movement'): 3,992
```

In the returned `morpho_nodes` dictionary, each layer's active `geometry` column stores node centroids (`Point`) for graph plotting and spatial indexing, while the full polygonal and linear geometries are preserved in `tessellation_geometry`, `building_geometry` (on `place`) and `segment_geometry` (on `movement`).

??? example "Plot the Overture Maps morphological graph"

    ```python
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 12), facecolor="#f9f9f9")

    morpho_nodes["place"]["building_geometry"].plot(
        ax=ax, color="#e0e0e0", edgecolor="#c0c0c0", linewidth=0.3, alpha=0.7
    )
    morpho_nodes["movement"]["segment_geometry"].plot(
        ax=ax, color="#404040", linewidth=0.7, alpha=0.6
    )

    c2g.plot_graph(
        nodes=morpho_nodes,
        edges=morpho_edges,
        subplots=False,
        ax=ax,
        bgcolor="#f9f9f9",
        labelcolor="#000000",
        node_color={"place": "red", "movement": "blue"},
        edge_color={
            ("place", "touched_to", "place"): "#B22222",
            ("movement", "connected_to", "movement"): "#0000FF",
            ("place", "faced_to", "movement"): "#7B68EE",
        },
        markersize=10,
        linewidth=0.2,
    )
    plt.show()
    ```

## 4. Compute node features and export to PyTorch Geometric and NetworkX { #graph-conversion }

Compute geometric descriptors directly from `tessellation_geometry` (polygons) and `segment_geometry` (linestrings), then export the graph to PyTorch Geometric and NetworkX.

<!-- morph-overture:features -->
```python
tess_geom = morpho_nodes["place"]["tessellation_geometry"]
area = tess_geom.area
perimeter = tess_geom.length

morpho_nodes["place"]["area"] = area
morpho_nodes["place"]["perimeter"] = perimeter
morpho_nodes["place"]["compactness"] = np.where(
    perimeter > 0, 4 * np.pi * area / (perimeter**2), 0.0
)
morpho_nodes["movement"]["length"] = morpho_nodes["movement"]["segment_geometry"].length

print(morpho_nodes["place"][["area", "perimeter", "compactness"]].describe().round(2))
```

```text
           area  perimeter  compactness
count    935.00     935.00       935.00
mean     738.21     110.21         0.57
std     1254.47      83.47         0.20
min        0.00       0.00         0.00
25%      137.80      55.55         0.43
50%      313.07      90.04         0.62
75%      788.64     137.73         0.73
max    12972.87     669.84         1.00
```

### 4.1 Homogeneous and heterogeneous PyTorch Geometric graphs { #pyg-conversion }

`gdf_to_pyg` accepts either a single `(nodes, edges)` pair for a homogeneous `torch_geometric.data.Data` object or the full typed dictionaries for a `torch_geometric.data.HeteroData` object.

<!-- morph-overture:pyg -->
```python
# Homogeneous place-space graph (PyG Data)
place_pyg = c2g.gdf_to_pyg(
    nodes=morpho_nodes["place"],
    edges=morpho_edges[("place", "touched_to", "place")],
    node_feature_cols=["area", "perimeter", "compactness"],
)
print(place_pyg)

# Heterogeneous morphological graph (PyG HeteroData)
hetero_pyg = c2g.gdf_to_pyg(
    nodes=morpho_nodes,
    edges=morpho_edges,
    node_feature_cols={
        "place": ["area", "perimeter", "compactness"],
        "movement": ["length"],
    },
)
print(hetero_pyg)
```

```text
Data(x=[935, 3], edge_index=[2, 1246], edge_attr=[1246, 0], pos=[935, 2], graph_metadata=<city2graph.base.GraphMetadata ...>)

HeteroData(
  crs=EPSG:27700,
  graph_metadata=<city2graph.base.GraphMetadata ...>,
  place={
    x=[935, 3],
    pos=[935, 2],
  },
  movement={
    x=[1026, 1],
    pos=[1026, 2],
  },
  (place, touched_to, place)={
    edge_index=[2, 1246],
    edge_attr=[1246, 0],
  },
  (movement, connected_to, movement)={
    edge_index=[2, 4148],
    edge_attr=[4148, 0],
  },
  (place, faced_to, movement)={
    edge_index=[2, 3992],
    edge_attr=[3992, 0],
  },
  (movement, rev_faced_to, place)={
    edge_index=[2, 3992],
    edge_attr=[3992, 0],
  }
)
```

For undirected relations, `gdf_to_pyg` emits both directions in `edge_index` (`623 × 2 = 1,246` place-to-place edges and `2,074 × 2 = 4,148` movement-to-movement edges) and adds the reverse relation `("movement", "rev_faced_to", "place")` for bidirectional message passing.

### 4.2 NetworkX conversion { #networkx-conversion }

Use `gdf_to_nx` to move the heterogeneous morphological graph into NetworkX while preserving node types, edge types and geometries:

<!-- morph-overture:nx -->
```python
from collections import Counter

G_morpho = c2g.gdf_to_nx(morpho_nodes, morpho_edges, keep_geom=True)
type_counts = Counter(data["node_type"] for _, data in G_morpho.nodes(data=True))

print(f"Total nodes: {G_morpho.number_of_nodes():,} ({dict(type_counts)})")
print(f"Total edges: {G_morpho.number_of_edges():,}")
print(f"Directed:    {G_morpho.is_directed()}")
```

```text
Total nodes: 1,961 ({'place': 935, 'movement': 1026})
Total edges: 6,689
Directed:    False
```

## 5. Repeat the morphological workflow with OpenStreetMap { #openstreetmap-comparison }

The same pipeline runs on OpenStreetMap data retrieved with [OSMnx](https://osmnx.readthedocs.io/). Fetching streets and buildings within 1,000 m of the same Liverpool city-centre coordinate lets us convert the street graph directly to PyG (`nx_to_pyg`), extract GeoDataFrames (`nx_to_gdf`), and build an OpenStreetMap morphological graph on the identical 500 m network catchment.

<!-- morph-osm:workflow -->
```python
import osmnx as ox

center_latlon = (53.4062724, -2.9879004)
G_osmnx = ox.graph_from_point(center_latlon, dist=1000, network_type="all")

# Convert an OSMnx graph directly to PyTorch Geometric Data
osm_data = c2g.nx_to_pyg(G_osmnx)
print(osm_data)

# Convert to GeoDataFrames, fetch building footprints and reproject to EPSG:27700
osm_street_nodes, osm_street_edges = c2g.nx_to_gdf(G_osmnx)
osm_buildings = ox.features_from_point(center_latlon, {"building": True}, dist=1000)
osm_buildings = osm_buildings[
    osm_buildings.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
].to_crs(epsg=27700)
osm_street_edges = osm_street_edges.to_crs(epsg=27700)

osm_morpho_nodes, osm_morpho_edges = c2g.morphological_graph(
    buildings_gdf=osm_buildings,
    segments_gdf=osm_street_edges,
    center_point=center_point,
    distance=500,
    clipping_buffer=300,
    primary_barrier_col=None,
    contiguity="queen",
    keep_buildings=True,
    keep_segments=True,
)
osm_hetero_pyg = c2g.gdf_to_pyg(osm_morpho_nodes, osm_morpho_edges)
```

```text
Data(x=[4774, 0], edge_index=[2, 13098], edge_attr=[13098, 0], pos=[4774, 2], graph_metadata=<city2graph.base.GraphMetadata ...>)
```

Because OSMnx returns directed multi-edges (emitting two directed rows for each two-way street) and includes fine-grained pedestrian links without Overture's grade-separation barrier preprocessing, the OpenStreetMap morphological graph contains more movement nodes and street-to-street connections over the same 500 m catchment:

| Metric (Liverpool city centre, 500 m) | Overture Maps (`2026-11-18.0`) | OpenStreetMap (OSMnx `all`) |
| --- | ---: | ---: |
| Place nodes (`place`) | 935 | 1,091 |
| Movement nodes (`movement`) | 1,026 | 1,581 |
| `('place', 'touched_to', 'place')` | 623 | 562 |
| `('movement', 'connected_to', 'movement')` | 2,074 | 6,860 |
| `('place', 'faced_to', 'movement')` | 3,992 | 7,858 |

[![Heterogeneous morphological graph of Liverpool city centre built from OpenStreetMap buildings, tessellation cells and street segments](../assets/examples/morphology_osm_graph.png)](../assets/examples/morphology_osm_graph.png)

<small>Buildings and streets: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (ODbL 1.0).</small>

The figures in this tutorial are static snapshots built from Overture Maps release `2026-11-18.0` and OpenStreetMap data retrieved in November 2026. Running the code live fetches current source data, so exact counts can vary with newer releases.

## Q&A { #faq }

<!-- faq -->

## Related { #related }

- [Data API](../api/data.md): `load_overture_data`, `process_overture_segments` and `get_boundaries`.
- [Morphology API](../api/morphology.md): `morphological_graph`, `morphological_graphs` and `segments_to_graph`.
- [Utils API](../api/utils.md): `remove_isolated_components`, `gdf_to_nx`, `nx_to_gdf`, `network_costs` and `create_isochrone`.
- [Graph API](../api/graph.md): `gdf_to_pyg`, `nx_to_pyg`, `pyg_to_gdf` and `pyg_to_nx`.
- [Create GTFS from OpenStreetMap](creating_gtfs.md): multimodal transit graphs and accessibility isochrones.
