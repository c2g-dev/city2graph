---
seo_title: "City2Graph Tutorials: GTFS, OD Matrices, Overture Maps, and GNNs"
description: "Follow City2Graph tutorials for GTFS transit graphs, GTFS from OpenStreetMap, OD mobility networks, Overture Maps morphology, proximity graphs, and GNNs."
---

# City2Graph tutorials and examples

The tutorials include Jupyter notebooks built from open data and focused guides with runnable examples. The [case study](#applied-projects) and [workshop](#applied-projects) show the library applied end to end.

## Choose a tutorial by task

| Goal | Data | What you will build | Tutorial |
| --- | --- | --- | --- |
| Model urban form & directed roads | Overture Maps or OpenStreetMap buildings and streets | Directed road graph, strongly connected network and heterogeneous morphological graph | [Morphological graphs](morphological_graph_from_overturemaps.md) |
| Analyse transit without a GTFS feed | OpenStreetMap route relations or custom tables | Synthetic GTFS, transit graph and accessibility isochrones for any mapped city | [Creating GTFS](creating_gtfs.md) |
| Analyse public transport | London GTFS feed | Stop-to-stop travel-time graph and multimodal isochrones | [GTFS transit graphs](gtfs.ipynb) |
| Fill isochrone holes | Synthetic road network | Buffer footprints with optional hole filling and clipping | [Buffer isochrone holes](isochrone_holes.md) |
| Find the closest facility | Origins, facilities and a weighted spatial graph | Network cost and access distance | [Utils](../api/utils.md#network-costs) |
| Model migration or commuting | OD edge list or adjacency matrix | Weighted mobility graph | [OD matrices](generating_graphs_from_od_matrix.ipynb) |
| Connect POIs and zones | Points, polygons, and street networks | KNN, Delaunay, Gilbert, Waxman, and contiguity graphs | [Spatial proximity graphs](generating_graphs_by_proximity.ipynb) |
| Add composite relations | Typed nodes and edges | Metapath-derived edges for heterogeneous GNNs | [Metapath construction](add_metapaths.ipynb) |
| Build a complete GeoAI pipeline | Multiple open urban datasets | Graph construction, graph autoencoder, and spatial clusters | [Liverpool case study](https://github.com/c2g-dev/city2graph-case-study) |

## Tutorials

<div class="grid cards examples-gallery" markdown>

- ![Public transport networks and blue street-based isochrones across eight cities](../assets/examples/synthetic_gtfs_world_isochrones_thumbnail.png){ .card-img }

    **[No GTFS? Create It from OpenStreetMap](creating_gtfs.md)**

    ---

    Generate a GTFS feed from OpenStreetMap for any city, inspect the operating values used, and save a transit graph. Shown for eight cities.

- ![Metapath edges (cyan) linking amenities across the dual street graph of Soho, London](../assets/examples/metapaths.jpg){ .card-img }

    **[Metapath Construction for Heterogeneous GNNs](add_metapaths.ipynb)**

    ---

    Build a dual graph of Soho's street network, attach amenities to their nearest segments, and materialise metapath edges between amenities reachable within a few street hops — the composite relations used by heterogeneous GNNs.

- ![Morphological graph of Liverpool: buildings, tessellation cells, and street segments](../assets/examples/morphology.jpg){ .card-img }

    **[Morphological Graphs from Overture Maps & OpenStreetMap](morphological_graph_from_overturemaps.md)**

    ---

    Process Overture Maps roads into directed graphs and strongly connected components, tessellate Liverpool's urban fabric into place and movement spaces, and export to NetworkX and PyTorch Geometric. Works with both Overture Maps and OSM data.

- ![Betweenness centrality of every transit stop in London on a dark basemap](../assets/examples/gtfs.jpg){ .card-img }

    **[GTFS to Public Transit Graphs](gtfs.ipynb)**

    ---

    Convert a raw GTFS feed for London into a stop-to-stop travel-time graph, rank stops by betweenness centrality, and draw walk and walk-plus-transit isochrones around chosen origins.

- ![Migration flows between England and Wales MSOAs drawn as a white network on black](../assets/examples/od_matrix.jpg){ .card-img }

    **[OD Matrices to Mobility Graphs](generating_graphs_from_od_matrix.ipynb)**

    ---

    Turn origin–destination data — edge lists or adjacency matrices — into spatial graphs, from a toy grid up to the 2021 census migration flows between all MSOAs of England and Wales.

- ![Waxman random geometric graph over points of interest in Tokyo](../assets/examples/proximity.jpg){ .card-img }

    **[Spatial Proximity Graphs](generating_graphs_by_proximity.ipynb)**

    ---

    Generate k-nearest-neighbour, Delaunay, Gilbert, and Waxman graphs over Tokyo points of interest, compare Euclidean, Manhattan, and network distances, and apply contiguity graphs to London wards.

- ![Walkable street networks of eight city centres extracted from Overture Maps](../assets/examples/overture_osmnx.jpg){ .card-img }

    **[How to Use Overture Maps Like OSMnx](https://medium.com/@yuta.sato.now/how-to-use-overture-maps-like-osmnx-by-city2graph-7e01d38f9f61)**

    ---

    Bring the OSMnx-like experience to Overture Maps: fetch buildings, streets, and POIs for any place and turn them into analysis-ready graphs — a walkthrough on Medium.

</div>

## Applied projects

<div class="grid cards examples-gallery" markdown>

- ![Travel-time network over Liverpool output areas from the case study](../assets/examples/case_study.jpg){ .card-img }

    **[Liverpool Case Study](https://github.com/c2g-dev/city2graph-case-study)**

    ---

    A reproducible research pipeline for Liverpool: open data are processed into heterogeneous graphs, graph autoencoders are trained on them, and the resulting embeddings are clustered and evaluated to characterise urban structure.

- ![city2graph workshop: streets network, walkability, and clustering with GNNs](../assets/examples/workshop.jpg){ .card-img }

    **[Workshop: From Geospatial Data to GNNs](https://github.com/c2g-dev/city2graph-workshop)**

    ---

    *GeoAI in Practice*, a hands-on FOSS4G 2026 workshop in two parts: constructing spatial networks from open data, then building a graph autoencoder pipeline for spatial clustering. Runs locally with `uv` or on [Google Colab](https://colab.research.google.com/drive/1MKnc8nG0oGKTZIy_ZTQLTsUl9vez94Jz).

</div>

## Community articles

| Title | Author | Language | Type | Release |
| :--- | :--- | :--- | :--- | :--- |
| [City2Graph: Python package for spatial network analysis and GeoAI with GNNs](https://medium.com/@yuta.sato.now/city2graph-a-python-package-for-spatial-network-analysis-and-graph-neural-networks-gnns-bc943dd6d85e) | Yuta Sato | EN | Tutorial | Sep 23, 2025 |
| [I created a Python library that converts geospatial data into graph representations for heterogeneous GNNs](https://zenn.dev/yutasato/articles/9d7994dc53d378) | Yuta Sato | JA | Tutorial | Oct 14, 2025 |
| [Verifying Hiroshima Station Redevelopment with Network Science using city2graph](https://nttdocomo-developers.jp/entry/2025/12/22/090000_6_2) | Koki Eguchi | JA | Blog | Dec 22, 2025 |
| [How to Use Overture Maps Like OSMnx — by City2Graph](https://medium.com/@yuta.sato.now/how-to-use-overture-maps-like-osmnx-by-city2graph-7e01d38f9f61) | Yuta Sato | EN | Tutorial | Mar 12, 2026 |

*Note*: We welcome external examples! Please submit [a pull request](https://github.com/c2g-dev/city2graph/pulls) if you have an example to share.
