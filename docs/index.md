---
seo_title: "City2Graph: Geospatial Graphs for Network Analysis and GeoAI"
description: "Build spatial and heterogeneous graphs from buildings, streets, GTFS feeds, OD matrices, and POIs for NetworkX analysis and PyTorch Geometric GNNs."
hide:
  - navigation
  - toc
faq:
  - question: "What data can City2Graph convert into graphs?"
    answer: "City2Graph supports buildings, street segments, tessellations, Overture Maps features, GTFS and GBFS feeds, origin-destination matrices, points of interest, polygonal zones, and existing GeoDataFrame or NetworkX graphs. Each input has a builder function and a tutorial."
  - question: "What can I use City2Graph for?"
    answer: "City2Graph graphs support spatial network analysis such as centrality, shortest paths and accessibility isochrones; urban morphology, walkability and public transport research; mobility flow analysis; spatial statistics with proximity and contiguity graphs; and Graph Neural Network workflows including GeoAI. The same graph converts between GeoDataFrames, NetworkX, rustworkx and PyTorch Geometric."
  - question: "Is PyTorch required?"
    answer: "No. The core installation builds and analyses geospatial graphs with GeoPandas, NetworkX, and rustworkx without installing PyTorch. PyTorch and PyTorch Geometric are optional dependencies for GNN-ready Data and HeteroData tensors."
  - question: "Can graphs be converted between GeoPandas, NetworkX, and PyTorch Geometric?"
    answer: "Yes. City2Graph supports round-trip conversion between GeoDataFrames, NetworkX, and PyTorch Geometric, including heterogeneous graphs."
  - question: "How do I analyse a city network with NetworkX?"
    answer: "Build a graph, for example a morphological or transit graph, then convert it with gdf_to_nx to a NetworkX graph. Run centrality, shortest-path or connectivity analysis there, and return the results to GeoDataFrames with nx_to_gdf for mapping."
  - question: "How do I build a graph for a GNN from Overture Maps or OpenStreetMap data?"
    answer: "Load buildings and street segments, for example with load_overture_data for Overture Maps, build a heterogeneous morphological graph with morphological_graph, then convert it with gdf_to_pyg to a PyTorch Geometric HeteroData object."
  - question: "Can I analyse public transport without a GTFS feed?"
    answer: "Yes. load_osm_transport reads public transport route relations from OpenStreetMap and generates a synthetic GTFS feed in DuckDB. The same feed supports transit graphs, accessibility isochrones, and export as a GTFS ZIP."
  - question: "How does City2Graph relate to OSMnx?"
    answer: "OSMnx is a focused toolkit for downloading and analysing OpenStreetMap street networks. City2Graph can use street data from OSMnx and combines it with buildings, Overture Maps, transit, mobility, proximity, and heterogeneous graph workflows. The two libraries are complementary."
---

# City2Graph: Geospatial Graphs for Network Analysis and GeoAI

**City2Graph** is a Python library that turns geospatial data into
analysis-ready graphs for spatial network analysis, urban analytics, and GeoAI. Build networks from buildings, streets, public transport feeds,
origin–destination matrices, zones, and points of interest; analyse them with
[NetworkX](https://networkx.org/) or convert them to
[PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/) for
Graph Neural Networks (GNNs).

<p align="center">
  <img src="assets/logos/social_preview_city2graph.webp" alt="City2Graph logo" class="desktop-limit-width">
</p>
[![GitHub Stars](https://img.shields.io/github/stars/c2g-dev/city2graph){ .badge width=90 height=20 }](https://github.com/c2g-dev/city2graph)
[![PyPI version](https://badge.fury.io/py/city2graph.svg){ .badge width=125 height=20 }](https://badge.fury.io/py/city2graph)
[![conda-forge Version](https://anaconda.org/conda-forge/city2graph/badges/version.svg){ .badge width=126 height=20 }](https://anaconda.org/conda-forge/city2graph)
[![PyPI Downloads](https://static.pepy.tech/badge/city2graph){ .badge width=100 height=20 }](https://pepy.tech/projects/city2graph)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.compenvurbsys.2026.102492-blue?logo=doi&logoColor=white){ .badge width=281 height=20 }](https://doi.org/10.1016/j.compenvurbsys.2026.102492)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg){ .badge width=136 height=20 }](https://github.com/c2g-dev/city2graph/blob/main/LICENSE)
[![Platform](https://anaconda.org/conda-forge/city2graph/badges/platforms.svg){ .badge width=110 height=20 }](https://anaconda.org/conda-forge/city2graph)
[![codecov](https://codecov.io/gh/c2g-dev/city2graph/graph/badge.svg?token=2R449G75Z0){ .badge width=112 height=20 }](https://codecov.io/gh/c2g-dev/city2graph)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json){ .badge width=57 height=20 }](https://github.com/astral-sh/ruff)

City2Graph provides one interface across
[GeoPandas](https://geopandas.org/), NetworkX, PyTorch Geometric, and
[rustworkx](https://www.rustworkx.org/). It preserves geospatial geometries and
attributes while converting between graph representations, so the same graph
can support mapping, spatial network analysis, and machine-learning workflows.

<p align="center">
  <img src="assets/figures/scope.png" alt="City2Graph workflow from geospatial data to NetworkX and PyTorch Geometric graphs" class="desktop-limit-width">
</p>

## Paper and citation

Any use of City2Graph in research must cite the paper below:

=== "Paper"

    <p align="center">
      <a href="paper.html">
        <img src="assets/figures/CEUS_thumbnail.jpg" alt="City2Graph paper in Computers, Environment and Urban Systems" class="desktop-limit-width">
      </a>
    </p>

    Sato, Y., Pietrostefani, E., Mahabir, R., & Arribas-Bel, D. (2026). City2Graph:
    A Python library for Heterogeneous Graph Neural Networks and spatial analysis in
    urban systems. *Computers, Environment and Urban Systems*, 130, 102492.
    [https://doi.org/10.1016/j.compenvurbsys.2026.102492](https://doi.org/10.1016/j.compenvurbsys.2026.102492)

=== "BibTeX"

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
      url = {https://www.sciencedirect.com/science/article/pii/S0198971526000943},
    }
    ```

## Quickstart

```bash
pip install city2graph
```

This installs the graph construction and spatial network analysis features.
Install `city2graph[cpu]` or a CUDA extra when you also need PyTorch Geometric.
See the [installation guide](installation.md) for a package comparison,
supported Python and CUDA versions, and conda-forge instructions.

Using an AI coding agent? Install the official [City2Graph Agent Skill](agent-skills.md) with `npx skills add c2g-dev/city2graph` or download the ready-to-use ZIP bundle.

=== "Morphology"

    ```python
    import city2graph as c2g

    # Buildings + street segments -> heterogeneous morphological graph
    nodes, edges = c2g.morphological_graph(
        buildings_gdf, segments_gdf, center_point, distance=500
    )
    ```

    ![A morphological graph of 500m walking distance in Liverpool](assets/figures/morph_net_overview.png){ .quickstart-figure }

=== "Transportation"

    ```python
    import city2graph as c2g

    gtfs = c2g.load_gtfs("itm_london_gtfs.zip")

    # Stop-to-stop travel-time graph from a GTFS feed
    nodes, edges = c2g.travel_summary_graph(
        gtfs, calendar_start="20250601", calendar_end="20250601"
    )
    ```

    ![A bus transportation graph in London](assets/figures/trav_sum_network_overview.png){ .quickstart-figure }

=== "Mobility"

    ```python
    import city2graph as c2g

    # OD matrix + zone geometries -> weighted spatial graph
    nodes, edges = c2g.od_matrix_to_graph(
        od_df, zones_gdf,
        source_col="origin", target_col="destination",
        weight_cols=["flow"], zone_id_col="zone_id",
    )
    ```

    ![An OD matrix graph showing migration flows and degree centrality in England and Wales](assets/figures/od_matrix_to_graph_uk.png){ .quickstart-figure }

=== "Proximity"

    ```python
    import city2graph as c2g

    # Proximity graphs over points of interest
    knn_nodes, knn_edges = c2g.knn_graph(poi_gdf, k=5)
    wax_nodes, wax_edges = c2g.waxman_graph(poi_gdf, r0=100, beta=0.5)

    # Queen contiguity between polygonal zones
    w_nodes, w_edges = c2g.contiguity_graph(wards_gdf, contiguity="queen")
    ```

    ![Waxman graph of points of interest in Liverpool](assets/figures/waxman_graph.png){ .quickstart-figure }

=== "Metapath"

    ```python
    import city2graph as c2g

    # Compose relations: amenity -> segment -> segment -> amenity
    metapaths = [[("amenity", "is_nearby", "segment"),
                  ("segment", "connects", "segment"),
                  ("segment", "is_nearby", "amenity")]]

    nodes, edges = c2g.add_metapaths(
        (nodes, edges), metapaths, edge_attr="distance_m", edge_attr_agg="sum"
    )
    ```

    ![Animation showing metapath connections between amenities through street segments in Soho, London](assets/figures/metapath.gif){ .quickstart-figure }

=== "Conversions"

    ```python
    import city2graph as c2g

    # GeoPandas -> NetworkX
    G = c2g.gdf_to_nx(nodes, edges)

    # GeoPandas -> PyTorch Geometric
    data = c2g.gdf_to_pyg(nodes, edges)

    # PyTorch Geometric -> GeoPandas
    nodes, edges = c2g.pyg_to_gdf(data)

    # PyTorch Geometric -> NetworkX
    G = c2g.pyg_to_nx(data)

    # NetworkX -> rustworkx
    G_rx = c2g.nx_to_rx(G)

    # rustworkx -> NetworkX
    G_nx = c2g.rx_to_nx(G_rx)
    ```

## Examples

### Applied projects

<div class="grid cards examples-gallery" markdown>

- ![Travel-time network over Liverpool output areas from the case study](assets/examples/case_study.jpg){ .card-img }

    **[Liverpool Case Study](https://github.com/c2g-dev/city2graph-case-study)**

    ---

    A reproducible research pipeline for Liverpool: open data become heterogeneous graphs, graph autoencoders learn embeddings, and clusters characterise urban structure.

- ![city2graph workshop: streets network, walkability, and clustering with GNNs](assets/examples/workshop.jpg){ .card-img }

    **[Workshop: From Geospatial Data to GNNs](https://github.com/c2g-dev/city2graph-workshop)**

    ---

    *GeoAI in Practice*, a hands-on FOSS4G 2026 workshop: construct spatial networks from open data, then build a graph autoencoder pipeline for spatial clustering.

</div>

### Tutorials

<div class="grid cards examples-gallery" markdown>

- ![Public transport networks and blue street-based isochrones across eight cities](assets/examples/synthetic_gtfs_world_isochrones_thumbnail.png){ .card-img }

    **[No GTFS? Create It from OpenStreetMap](examples/creating_gtfs.md)**

    ---

    Generate a synthetic GTFS feed from OpenStreetMap for any city, build a public transport graph, and map accessibility along walking streets.

- ![Walkable street networks of eight city centres extracted from Overture Maps](assets/examples/overture_osmnx.jpg){ .card-img }

    **[How to Use Overture Maps Like OSMnx](https://medium.com/@yuta.sato.now/how-to-use-overture-maps-like-osmnx-by-city2graph-7e01d38f9f61)**

    ---

    Bring the OSMnx-like experience to Overture Maps: fetch buildings, streets, and POIs for any place and turn them into analysis-ready graphs.

- ![Morphological graph of Liverpool: buildings, tessellation cells, and street segments](assets/examples/morphology.jpg){ .card-img }

    **[Morphological Graphs from Overture Maps & OpenStreetMap](examples/morphological_graph_from_overturemaps.md)**

    ---

    Process Overture Maps roads into directed strongly connected networks, tessellate Liverpool's urban fabric, and export heterogeneous graphs to NetworkX and PyTorch Geometric.

- ![Metapath edges (cyan) linking amenities across the dual street graph of Soho, London](assets/examples/metapaths.jpg){ .card-img }

    **[Metapath Construction for Heterogeneous GNNs](examples/add_metapaths.md)**

    ---

    Materialise metapath edges between amenities reachable within a few street hops — the composite relations used by heterogeneous GNNs.

- ![Betweenness centrality of every transit stop in London on a dark basemap](assets/examples/gtfs.jpg){ .card-img }

    **[GTFS to Public Transit Graphs](examples/gtfs.md)**

    ---

    Convert a raw GTFS feed for London into a travel-time graph, rank stops by betweenness centrality, and draw walk-plus-transit isochrones.

- ![Migration flows between England and Wales MSOAs drawn as a white network on black](assets/examples/od_matrix.jpg){ .card-img }

    **[OD Matrices to Mobility Graphs](examples/generating_graphs_from_od_matrix.md)**

    ---

    Turn origin–destination data into spatial graphs, up to the 2021 census migration flows between all MSOAs of England and Wales.

- ![Waxman random geometric graph over points of interest in Tokyo](assets/examples/proximity.jpg){ .card-img }

    **[Spatial Proximity Graphs](examples/generating_graphs_by_proximity.md)**

    ---

    Generate KNN, Delaunay, Gilbert, and Waxman graphs over Tokyo POIs under Euclidean, Manhattan, and network distances.

</div>

[Browse all examples →](examples/index.md)

## Why City2Graph?

Turning a city into a graph is rarely the interesting part of the work. It
usually means writing throwaway code to parse a feed, deciding what counts as a
node, flattening geometries into indices, and then writing it all again in a
different shape as soon as the analysis moves from mapping to centrality to a
GNN. City2Graph removes that step.

- **A city is more than one network.** Buildings, streets, transit stops, zones,
  and amenities can live in the same graph as distinct node and relation types
  rather than being collapsed into a single homogeneous network. That is the
  structure heterogeneous GNNs expect, and it keeps the question "which kind of
  thing is connected to which" answerable.
- **Build the graph once, use it everywhere.** The same graph moves between
  GeoDataFrames, NetworkX, PyTorch Geometric `Data` and `HeteroData`, and
  rustworkx. Explore it in NetworkX, run heavy algorithms in rustworkx, train on
  it in PyTorch Geometric, and map the results, without rebuilding it for each
  tool or maintaining conversion code of your own.
- **Start from the data you already have.** Overture Maps, OpenStreetMap-derived
  data, GTFS and GBFS feeds, origin–destination matrices, points of interest,
  and ordinary GIS layers are read directly, so a working graph is a few lines
  away rather than a preprocessing project.

## What you can do with the graphs

A graph built with City2Graph is an ordinary GeoDataFrame, NetworkX, rustworkx,
or PyTorch Geometric object, so one dataset supports several kinds of work.

- **Spatial network analysis:** centrality, shortest paths, and accessibility
  isochrones on street and public transport networks.
- **Urban and transport research:** urban morphology, walkability, multimodal
  accessibility, and origin–destination mobility flows.
- **Spatial statistics and mapping:** proximity and contiguity graphs over
  points of interest and zones, returned to GeoDataFrames for plotting.
- **Graph Neural Networks and GeoAI:** `Data` and `HeteroData` for PyTorch
  Geometric. The [Liverpool case study](https://github.com/c2g-dev/city2graph-case-study)
  clusters urban functions with graph autoencoders, and the
  [FOSS4G workshop](https://github.com/c2g-dev/city2graph-workshop) walks
  through the pipeline.

The [paper](paper.md) describes the design.

## FAQ

<!-- faq -->

## Sample workflow

| Input or task | Graph produced | Main API | Typical use | Guide |
| --- | --- | --- | --- | --- |
| Buildings, streets, and tessellations | Directed road graph and heterogeneous urban morphology graph | [`process_overture_segments`](api/data.md), [`morphological_graph`](api/morphology.md) | Urban form, routing, walkability, GNN embeddings | [Morphology tutorial](examples/morphological_graph_from_overturemaps.md) |
| GTFS public transport feed | Stop-to-stop travel-time graph | [`travel_summary_graph`](api/transportation.md) | Accessibility, centrality, multimodal routing | [GTFS tutorial](examples/gtfs.md) |
| OpenStreetMap public transport routes (no GTFS feed needed) | Synthetic GTFS feed, then a stop-to-stop travel-time graph | [`load_osm_transport`](api/transportation.md) | Transit accessibility in cities without an open feed | [Create GTFS from OpenStreetMap](examples/creating_gtfs.md) |
| GBFS shared-mobility JSON feeds | DuckDB tables with station or vehicle point geometry | [`load_gbfs`](api/transportation.md) | Bike-share and shared-mobility preprocessing | [Transportation API](api/transportation.md) |
| OD matrix or flow edge list | Weighted mobility graph | [`od_matrix_to_graph`](api/mobility.md) | Migration, commuting, bike-sharing flows | [OD matrix tutorial](examples/generating_graphs_from_od_matrix.md) |
| Points, polygons, or graph layers | Proximity, contiguity, bridge, or containment graph | [`knn_graph`](api/proximity.md), [`contiguity_graph`](api/proximity.md) | POI access, spatial interaction, zonal adjacency | [Proximity tutorial](examples/generating_graphs_by_proximity.md) |
| Typed relations in a heterogeneous graph | Metapath-derived edges | [`add_metapaths`](api/metapath.md) | Heterogeneous GNNs and composite relations | [Metapath tutorial](examples/add_metapaths.md) |
| GeoDataFrames, NetworkX, PyG, or rustworkx | Converted graph representation | [Graph conversion API](api/graph.md) | Spatial analysis, fast graph algorithms, GNN training | [API reference](api/index.md) |


<p align="center">
  <a href="https://www.liverpool.ac.uk/geographic-data-science/">
    <img src="assets/logos/gdsl.png" alt="GeoGraphic Data Science Lab" class="footer-logo">
  </a>
</p>
