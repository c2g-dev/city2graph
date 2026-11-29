---
seo_title: "Metapath Construction for Heterogeneous GNNs"
description: "Add metapath-derived edges between amenities through street segments in Soho, London with City2Graph, for heterogeneous graph neural networks."
date_published: "2025-12-09"
date_modified: "2026-11-29"
about:
  - "Metapaths"
  - "Heterogeneous graphs"
  - "Graph neural networks"
---

# Metapath Construction for Heterogeneous GNNs

A metapath is a composite relation between node types in a heterogeneous graph: for example, `amenity → segment → segment → amenity` connects two amenities that are a short walk apart. Heterogeneous graph neural networks rely on such relations to capture semantics that single edge types cannot.

This notebook builds that metapath for Soho, London. It fetches streets and amenities from OpenStreetMap with OSMnx, converts the streets to a dual graph, attaches amenities to their nearest segments, and materialises the metapath edges — first by hop count and then by travel-time threshold.

```python
import geopandas as gpd
import osmnx as ox
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.animation import FuncAnimation
import city2graph as c2g
```

## 0. What is a Metapath in Heterogeneous Graphs?

A metapath is a sequence of relations between node types. In the city graph used here:

1. an amenity (say, a café) is near a street segment (`is_nearby`);
2. that segment connects to another segment (`connects_to`);
3. the second segment is near another amenity (`is_nearby`).

Composing these relations gives the metapath `amenity → segment → segment → amenity`: two amenities within two street segments of each other. Materialising such paths as explicit edges lets a GNN learn from connectivity patterns that would otherwise sit several hops apart.

![Illustration of an Amenity-Segment-Segment-Amenity metapath in a city street network](../assets/figures/metapath_in_city.png)

## 1. Fetch Data from OpenStreetMap

We download the street network and amenities (cafés, pubs, and so on) for Soho, London with OSMnx. city2graph works directly with OSMnx objects through functions such as `c2g.nx_to_gdf()`, `c2g.dual_graph()`, and `c2g.nx_to_pyg()`, so it slots into existing geospatial workflows.

```python
# Download and project the street network to British National Grid (EPSG:27700) for metric distances
# Data should be obtained from Only in Soho, London
G = ox.graph_from_place(
    "Soho, London",
    network_type="all",
)

street_primary_nodes, street_primary_edges = c2g.nx_to_gdf(G)
street_primary_nodes = street_primary_nodes.to_crs(epsg=27700)
street_primary_edges = street_primary_edges.to_crs(epsg=27700)

amenity_tags = ["cafe", "restaurant", "pub", "bar", "museum", "theatre", "cinema"]
amenity_candidates = ox.features_from_place(
    "Soho, London",
    tags={"amenity": amenity_tags},
).to_crs(epsg=27700)
```

For the analysis, we clean up the amenities.

```python
# Collapse complex Amenity geometries to points within the projected CRS
amenities = (
    amenity_candidates[["name", "amenity", "geometry"]]
    .copy()
    .explode(index_parts=False)
    .dropna(subset=["geometry"])
)
non_point_mask = ~amenities.geometry.geom_type.isin(["Point"])
amenities.loc[non_point_mask, "geometry"] = amenities.loc[non_point_mask, "geometry"].centroid
amenities = amenities.set_geometry("geometry")
amenities["name"] = amenities["name"].fillna(amenities["amenity"].str.title())
amenities = amenities[~amenities.geometry.is_empty]
amenities = amenities.drop_duplicates(subset="geometry").reset_index(drop=True)
```

```python
# Display street network data
print("Street Primary Nodes:")
display(street_primary_nodes.head(3))
print("\nStreet Primary Edges:")
display(street_primary_edges.head(3))
print("\nAmenities:")
display(amenities.head(3))
```

```text
Street Primary Nodes:
```

|  | y | x | street_count | geometry | highway | railway | ref |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 107324 | 51.515651 | -0.132443 | 4 | POINT (529683.159 181289.359) | NaN | NaN | NaN |
| 107326 | 51.515148 | -0.132727 | 4 | POINT (529664.875 181232.921) | NaN | NaN | NaN |
| 107328 | 51.514831 | -0.132348 | 3 | POINT (529692.062 181198.44) | NaN | NaN | NaN |

```text
Street Primary Edges:
```

|  |  |  | osmid | highway | maxspeed | name | oneway | reversed | length | geometry | lanes | access | width | tunnel | service |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 107324 | 12437701118 | 0 | 59207650 | residential | 20 mph | Soho Street | False | False | 8.366709 | LINESTRING (529683.159 181289.359, 529679.695 ... | NaN | NaN | NaN | NaN | NaN |
| 107324 | 11310505522 | 0 | 395757466 | footway | NaN | NaN | False | False | 6.567612 | LINESTRING (529683.159 181289.359, 529684.78 1... | NaN | NaN | NaN | NaN | NaN |
| 107324 | 1694551556 | 0 | 4082521 | residential | 20 mph | Soho Square | True | False | 74.927392 | LINESTRING (529683.159 181289.359, 529706.44 1... | NaN | NaN | NaN | NaN | NaN |

```text
Amenities:
```

|  | name | amenity | geometry |
| --- | --- | --- | --- |
| 0 | Curzon Soho | cinema | POINT (529818.965 180959.788) |
| 1 | Pastaio | restaurant | POINT (529233.765 180972.225) |
| 2 | Yauatcha | restaurant | POINT (529498.558 181064.047) |

## 2. Construct Dual Graph for Street Networks

The primary graph has intersections as nodes and streets as edges. Its dual swaps the roles: street segments become nodes, joined wherever they share an intersection. The dual form suits this analysis because amenities relate naturally to segments rather than to intersections.

```python
street_dual_nodes, street_dual_edges = c2g.dual_graph((street_primary_nodes, street_primary_edges))

street_dual_nodes.geometry = street_dual_nodes.geometry.centroid
```

```python
# Display dual graph data
print("Street Dual Nodes (Segments):")
display(street_dual_nodes.head(3))
print("\nStreet Dual Edges (Connections):")
display(street_dual_edges.head(3))
```

```text
Street Dual Nodes (Segments):
```

|  |  |  | osmid | highway | maxspeed | name | oneway | reversed | length | geometry | lanes | access | width | tunnel | service |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 107324 | 12437701118 | 0 | 59207650 | residential | 20 mph | Soho Street | False | False | 8.366709 | POINT (529681.427 181293.171) | NaN | NaN | NaN | NaN | NaN |
| 107324 | 11310505522 | 0 | 395757466 | footway | NaN | NaN | False | False | 6.567612 | POINT (529683.97 181286.175) | NaN | NaN | NaN | NaN | NaN |
| 107324 | 1694551556 | 0 | 4082521 | residential | 20 mph | Soho Square | True | False | 74.927392 | POINT (529714.059 181289.894) | NaN | NaN | NaN | NaN | NaN |

```text
Street Dual Edges (Connections):
```

| from_edge_id | to_edge_id | geometry |
| --- | --- | --- |
| (10693880886, 10693880887, 0) | (10693880886, 11815774945, 0) | LINESTRING (529789.895 181134.406, 529782.09 1... |
| (10693880886, 10693880887, 0) | (10693880886, 12437444593, 0) | LINESTRING (529789.895 181134.406, 529809.037 ... |
| (10693880886, 10693880887, 0) | (10693880887, 10693880886, 0) | LINESTRING (529789.895 181134.406, 529789.895 ... |

```python
c2g.plot_graph(nodes=street_primary_nodes,
               edges=street_primary_edges)
```

![Primal street network graph of Soho, London with intersections as nodes and street segments as edges](../assets/examples/metapaths_01_soho_london_primal_street_graph.png)

```python
c2g.plot_graph(nodes=street_dual_nodes,
               edges=street_dual_edges)
```

![Dual street network graph of Soho, London with street segments as nodes linked at shared intersections](../assets/examples/metapaths_02_soho_london_dual_street_graph.png)

## 3. Bridge Nodes (Connect Amenities)

`bridge_nodes` attaches each amenity to its nearest street segment (a dual node), producing a heterogeneous graph with two node types, `amenity` and `segment`.

```python
nodes_dict = {
    "amenity": amenities,
    "segment": street_dual_nodes
}

edges_dict = {
    ("segment", "connects_to", "segment"): street_dual_edges
}

# Connect amenities to segments
# bridge_nodes returns the node dictionary and a new dictionary of proximity edges
_, bridged_edges = c2g.bridge_nodes(
    nodes_dict=nodes_dict,
    proximity_method="knn",
    source_node_types=["amenity"],
    target_node_types=["segment"],
    k=1  # Connect to the single nearest segment
)

# Add the street network edges to the edges dictionary
edges_dict.update(bridged_edges)
```

```python
bridged_edges.keys()
```

```text
dict_keys([('amenity', 'is_nearby', 'segment')])
```

```python
bridged_edges[('amenity', 'is_nearby', 'segment')].head(3)
```

| source | target | weight | geometry |
| --- | --- | --- | --- |
| 0 | (12437452113, 12437452114, 0) | 21.684454 | LINESTRING (529818.965 180959.788, 529797.293 ... |
| 1 | (25473373, 21665930, 0) | 7.276304 | LINESTRING (529233.765 180972.225, 529227.711 ... |
| 2 | (11310267309, 11310267304, 0) | 6.238117 | LINESTRING (529498.558 181064.047, 529492.905 ... |

## 4. Add Metapaths: Materialising Composite Relations

`add_metapaths` takes a sequence of edge-type triplets and computes the composite edges — here `amenity → segment → segment → segment → amenity`. The returned graph contains the new metapath edges alongside the originals, so amenities that are topologically close become directly connected.

```python
# Define sequence for 1 to 10 street hops
sequence = []
hops = 3
# Start: Amenity -> Segment
sequence = [("amenity", "is_nearby", "segment")]

# Middle: Segment -> Segment (i times)
for _ in range(hops):
    sequence.append(("segment", "connects_to", "segment"))

# End: Segment -> Amenity
sequence.append(("segment", "is_nearby", "amenity"))

print(sequence)
```

```text
[('amenity', 'is_nearby', 'segment'), ('segment', 'connects_to', 'segment'), ('segment', 'connects_to', 'segment'), ('segment', 'connects_to', 'segment'), ('segment', 'is_nearby', 'amenity')]
```

```python
# Materialize the metapath edges
result_nodes, result_edges = c2g.add_metapaths(nodes=nodes_dict,
                                               edges=edges_dict,
                                               sequence=sequence,
                                               new_relation_name="is_3_hop_nearby")
```

```python
for key in result_nodes.keys():
    print(key)
```

```text
amenity
segment
```

```python
for key in result_edges.keys():
    print(key)
```

```text
('segment', 'connects_to', 'segment')
('amenity', 'is_nearby', 'segment')
('amenity', 'is_3_hop_nearby', 'amenity')
```

```python
print(result_edges[('amenity', 'is_3_hop_nearby', 'amenity')].head(3))
```

```text
               weight                                           geometry
source source
1      306          4  LINESTRING (529233.765 180972.225, 529148.821 ...
       92           4  LINESTRING (529233.765 180972.225, 529252.794 ...
       132          4  LINESTRING (529233.765 180972.225, 529251.114 ...
```

## 5. Visualisation of Metapath Connections

To check the result, we pick one amenity and animate which other amenities the metapath reaches across the street network.

```python
# Visualize the graph with metapaths
# We want to highlight the metapath connections
# Plot
c2g.plot_graph(
    nodes=result_nodes,
    edges=result_edges,
    node_color={
        "amenity": "red",
        "segment": "gray"
    },
    node_zorder={
        "amenity": 3,
        "segment": 1
    },
    node_alpha={
        "amenity": 1.0,
        "segment": 0.5
    },
    markersize={
        "amenity": 50,
        "segment": 5
    },
    edge_color={
        ("segment", "connects_to", "segment"): "gray",
        ("amenity", "is_nearby", "segment"): "gray",
        ("amenity", "is_3_hop_nearby", "amenity"): "cyan",
    },
    edge_zorder={
        ("segment", "connects_to", "segment"): 3,
        ("amenity", "is_nearby", "segment"): 1
    },
    edge_linewidth={
        ("segment", "connects_to", "segment"): 0.5,
        ("amenity", "is_nearby", "segment"): 0.5,
        ("amenity", "is_3_hop_nearby", "amenity"): 2.0,
    },
    bgcolor="black",
    legend_position="lower right",
    subplots=False
)
```

![Heterogeneous metapath graph of Soho, London highlighting three-hop amenity connections across street segments](../assets/examples/metapaths_03_soho_london_3hop_amenity_metapath_graph.png)

## 6. Add Metapaths by Weight: Distance-Based Connectivity

`add_metapaths_by_weight` connects amenities by accumulated edge weight instead of hop count, running Dijkstra's algorithm across the specified edge types up to a threshold.

```python
nodes_dict = {
    "amenity": amenities,
    "intersection": street_primary_nodes
}

edges_dict = {
    ("intersection", "connects_to", "intersection"): street_primary_edges
}

_, bridged_edges = c2g.bridge_nodes(
    nodes_dict=nodes_dict,
    proximity_method="knn",
    source_node_types=["amenity"],
    target_node_types=["intersection"],
    k=1
)

edges_dict.update(bridged_edges)

# set travel time in seconds assuming average walking speed of 4 km/h
walking_speed_kmh = 4
walking_speed_mps = walking_speed_kmh * 1000 / 3600  # convert km/h to m/s

# Add travel time attribute to edges
for edge_type, edge_gdf in edges_dict.items():
    edges_dict[edge_type]["travel_time_sec"] = edge_gdf.length / walking_speed_mps
```

Here the endpoint type is `amenity`, and edges are added between amenities whose accumulated `travel_time_sec` along the street network stays within the threshold of 60 seconds.

```python
# Connect amenities within 500 meters walking distance
weight_nodes, weight_edges = c2g.add_metapaths_by_weight(
    nodes=nodes_dict,
    edges=edges_dict,
    weight="travel_time_sec",
    threshold=60,
    new_relation_name="is_within_1_min",
    endpoint_type="amenity",
    directed=False
)
```

```python
c2g.plot_graph(
    nodes=weight_nodes,
    edges=weight_edges,
    node_color={
        "amenity": "red",
        "intersection": "gray"
    },
    node_zorder={
        "amenity": 3,
        "intersection": 1
    },
    node_alpha={
        "amenity": 1.0,
        "intersection": 0.5
    },
    markersize={
        "amenity": 50,
        "intersection": 5
    },
    edge_color={
        ("intersection", "connects_to", "intersection"): "gray",
        ("amenity", "is_nearby", "intersection"): "gray",
        ("amenity", "is_within_1_min", "amenity"): "cyan"
    },
    edge_zorder={
        ("intersection", "connects_to", "intersection"): 1,
        ("amenity", "is_nearby", "intersection"): 1,
        ("amenity", "is_within_1_min", "amenity"): 2
    },
    edge_linewidth={
        ("intersection", "connects_to", "intersection"): 0.5,
        ("amenity", "is_nearby", "intersection"): 0.5,
        ("amenity", "is_within_1_min", "amenity"): 2.0
    },
    bgcolor="black",
    title="Metapaths by Weight (Travel Time < 1 min)",
    legend_position="lower right",
    subplots=False
)
```

![Distance-weighted metapath graph of Soho, London connecting amenities within one minute walking time](../assets/examples/metapaths_04_soho_london_travel_time_metapath_graph.png)
