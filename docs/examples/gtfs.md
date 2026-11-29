---
seo_title: "GTFS to Transit Graph in Python: Travel Times and Isochrones"
description: "Convert a London GTFS feed into a stop-to-stop travel-time graph with City2Graph, rank stops by betweenness centrality and map walk-plus-transit isochrones."
date_published: "2025-12-09"
date_modified: "2026-11-29"
about:
  - "GTFS"
  - "Public transport"
  - "Network analysis"
  - "Isochrones"
---

# GTFS to Public Transit Graphs

This notebook converts a General Transit Feed Specification (GTFS) feed for London into graph representations with city2graph. Starting from the raw zip file, it builds a stop-to-stop travel-time network, measures betweenness centrality, and compares walk-only against walk-plus-transit isochrones.

## 1. Environment Setup and Dependencies

city2graph builds on GeoPandas, Shapely, and NetworkX; contextily supplies the basemaps used in the figures.

```python
# Geospatial data processing
import geopandas as gpd
import networkx as nx
import rustworkx as rx
import pandas as pd

# Mapping and visualization
import contextily as ctx
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

# Network analysis
import osmnx as ox

# Others
from pathlib import Path

# The star of the show: city2graph for transportation network analysis
import city2graph as c2g
```

## 2. Loading GTFS Data

### What is GTFS?

The General Transit Feed Specification (GTFS) is the de facto standard for publishing public transport schedules and geography. A feed is a set of linked tables:

- `routes`: transit lines (bus routes, train lines, and so on)
- `stops`: locations where passengers board and alight
- `trips`: individual vehicle journeys along a route
- `stop_times`: scheduled arrival and departure times at each stop
- `calendar`: service patterns (weekdays, weekends, holidays)

`load_gtfs()` reads the zipped feed directly, so no manual unpacking or CSV joining is needed. The example uses a Transport for London feed.

```python
sample_gtfs_path = Path("./data/itm_london_gtfs.zip")
gtfs_con = c2g.load_gtfs(sample_gtfs_path)
```

### The GTFS Data Structure

`load_gtfs()` returns a DuckDB connection with the GTFS tables loaded in memory. For a large feed this keeps things fast: only the rows needed are queried with SQL and converted to pandas or GeoPandas at the last step. The following cells inspect the loaded tables.

```python
table_names = sorted(gtfs_con.execute("SHOW TABLES").df()["name"].tolist())
pd.DataFrame(
    [
        {
            "table": name,
            "records": int(gtfs_con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]),
        }
        for name in table_names
    ]
)
```

|  | table | records |
| --- | --- | --- |
| 0 | agency | 56 |
| 1 | calendar | 576 |
| 2 | calendar_dates | 40264 |
| 3 | feed_info | 1 |
| 4 | frequencies | 61 |
| 5 | routes | 1087 |
| 6 | shapes | 147172 |
| 7 | stop_times | 17807603 |
| 8 | stops | 24745 |
| 9 | trips | 488935 |

```python
gtfs_con.execute("SELECT * FROM agency LIMIT 5").df()
```

|  | agency_id | agency_name | agency_url | agency_timezone | agency_lang | agency_phone | agency_noc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | OP11949 | Golden Tours | https://www.traveline.info | Europe/London | EN | None | GTSL |
| 1 | OP14145 | Quality Line | https://www.traveline.info | Europe/London | EN | None | QULN |
| 2 | OP14161 | London Underground (TfL) | https://www.traveline.info | Europe/London | EN | None | LULD |
| 3 | OP14162 | NATIONAL EXPRESS OPERAT | https://www.traveline.info | Europe/London | EN | None | SS |
| 4 | OP14163 | London Docklands Light Railway - TfL | https://www.traveline.info | Europe/London | EN | None | LDLR |

```python
gtfs_con.execute("SELECT * FROM calendar LIMIT 5").df()
```

|  | service_id | monday | tuesday | wednesday | thursday | friday | saturday | sunday | start_date | end_date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 20250530 | 20260228 |
| 1 | 2 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 20250530 | 20260228 |
| 2 | 3 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 20250530 | 20260228 |
| 3 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 20250530 | 20260228 |
| 4 | 21 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 20250530 | 20260228 |

```python
gtfs_con.execute("SELECT * FROM calendar_dates LIMIT 5").df()
```

|  | service_id | date | exception_type |
| --- | --- | --- | --- |
| 0 | 20458 | 20250903 | 1 |
| 1 | 31969 | 20251001 | 2 |
| 2 | 31438 | 20250711 | 2 |
| 3 | 20583 | 20251105 | 1 |
| 4 | 33097 | 20251201 | 1 |

```python
gtfs_con.execute("SELECT * FROM routes LIMIT 5").df()
```

|  | route_id | agency_id | route_short_name | route_long_name | route_type |
| --- | --- | --- | --- | --- | --- |
| 0 | 58 | OP5050 | 025 | None | 200 |
| 1 | 89 | OP5050 | 444 | None | 200 |
| 2 | 100 | OP5050 | 007 | None | 200 |
| 3 | 116 | OP5050 | 022 | None | 200 |
| 4 | 289 | OP53 | 372 | None | 3 |

```python
stops_df = gtfs_con.execute(
    """
    SELECT * EXCLUDE (geometry), ST_AsText(geometry) AS geometry_wkt
    FROM stops
    LIMIT 5
    """
).df()
stops_preview = gpd.GeoDataFrame(
    stops_df.drop(columns=["geometry_wkt"]),
    geometry=gpd.GeoSeries.from_wkt(stops_df["geometry_wkt"]),
    crs="EPSG:4326",
)
stops_preview.head()
```

|  | stop_id | stop_code | stop_name | stop_lat | stop_lon | wheelchair_boarding | location_type | parent_station | platform_code | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 490014597S | 48536 | White Hart Ln Grt Cambridge Rd | 51.6049 | -0.08595 | 0 | 0 | None | None | POINT (-0.08595 51.6049) |
| 1 | 490007372S | 74106 | Granville Place | 51.5965 | -0.38728 | 0 | 0 | None | None | POINT (-0.38728 51.5965) |
| 2 | 490013521E | 52358 | The Ravensbury | 51.39799 | -0.15787 | 0 | 0 | None | None | POINT (-0.15787 51.39799) |
| 3 | 240G006160A | NaN | Bus Station | 51.27127 | 0.1933035 | 0 | 1 | None | None | POINT (0.1933 51.27127) |
| 4 | 490007476V | 56036 | Palmers Green / Green Lanes | 51.61252 | -0.1071 | 0 | 0 | None | None | POINT (-0.1071 51.61252) |

```python
gtfs_con.execute("SELECT * FROM stop_times LIMIT 5").df()
```

|  | trip_id | arrival_time | departure_time | stop_id | stop_sequence | stop_headsign | pickup_type | drop_off_type | shape_dist_traveled | timepoint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | VJ000015f02fdb2ffc0444ac5453798bd8befdca76 | 05:05:00 | 05:05:00 | 490006587C | 1 | None | 0 | 0 | None | 0 |
| 1 | VJ000015f02fdb2ffc0444ac5453798bd8befdca76 | 05:05:00 | 05:05:00 | 490009222A | 0 | None | 0 | 1 | None | 0 |
| 2 | VJ000015f02fdb2ffc0444ac5453798bd8befdca76 | 05:06:00 | 05:06:00 | 490006588R | 2 | None | 0 | 0 | None | 0 |
| 3 | VJ000015f02fdb2ffc0444ac5453798bd8befdca76 | 05:06:00 | 05:06:00 | 490009169S | 3 | None | 0 | 0 | None | 0 |
| 4 | VJ000015f02fdb2ffc0444ac5453798bd8befdca76 | 05:07:00 | 05:07:00 | 490004650S | 5 | None | 0 | 0 | None | 0 |

```python
gtfs_con.execute("SELECT * FROM trips LIMIT 5").df()
```

|  | route_id | service_id | trip_id | trip_headsign | direction_id | block_id | shape_id | wheelchair_accessible | vehicle_journey_code |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 58 | 32443 | VJ0b7453c953d79096488dd30c8d67da29644842ed | Brighton - Victoria, London | 1 | None | None | 0 | VJ99 |
| 1 | 58 | 32443 | VJ0873eade6dfa11f222109beac2b7504007554ccd | Belgravia, Victoria - Brighton | 0 | None | None | 0 | VJ109 |
| 2 | 58 | 32443 | VJ01dbdf44f6d74ff8027d089fb3db5ae022559673 | Worthing - Victoria, London | 1 | None | None | 0 | VJ57 |
| 3 | 58 | 32445 | VJ1218298147f26d820d17ed4344a4dc9dc5f24cb6 | Brighton - Victoria, London | 1 | None | None | 0 | VJ29 |
| 4 | 58 | 32444 | VJ18b4d838cbdac9a9ab9de1d2f0ca0426719ba0a8 | Belgravia, Victoria - Brighton | 0 | None | None | 0 | VJ142 |

```python
# Build a full stops GeoDataFrame from DuckDB for quick map preview
stops_all_df = gtfs_con.execute(
    """
    SELECT * EXCLUDE (geometry), ST_AsText(geometry) AS geometry_wkt
    FROM stops
    """
).df()
stops_gdf = gpd.GeoDataFrame(
    stops_all_df.drop(columns=["geometry_wkt"]),
    geometry=gpd.GeoSeries.from_wkt(stops_all_df["geometry_wkt"]),
    crs="EPSG:4326",
)

# Reproject to British National Grid for accurate map display
stops_gdf_bng = stops_gdf.to_crs(epsg=27700)

ax = c2g.plot_graph(nodes=stops_gdf_bng)
ctx.add_basemap(ax, crs=stops_gdf_bng.crs, source="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}")
plt.show()
```

![Spatial distribution of London public transport stops loaded from a GTFS feed in British National Grid](../assets/examples/gtfs_01_london_transit_stops_map.png)

## 3. Creating Transit Graphs

A feed describes thousands of individual trips, but network analysis needs the connections they imply. The next step aggregates trips into a graph of stops.

`travel_summary_graph()` summarises trips between consecutive stops over a chosen time window, returning edges with the average travel time in seconds and the service frequency. The result is an ordinary pair of node and edge GeoDataFrames, so it can be analysed directly or converted to NetworkX or PyTorch Geometric.

```python
# Transform GTFS schedules into a travel network graph
travel_summary_nodes, travel_summary_edges = c2g.travel_summary_graph(
    gtfs_con,
    calendar_start="20250601",  # Analyse services for 1 June 2025
    calendar_end="20250601",
)

travel_summary_nodes = travel_summary_nodes.to_crs(epsg=27700)
travel_summary_edges = travel_summary_edges.to_crs(epsg=27700)
len(travel_summary_nodes), len(travel_summary_edges)
```

```text
(24745, 26449)
```

```python
travel_summary_nodes.head()
```

| stop_id | stop_code | stop_name | stop_lat | stop_lon | wheelchair_boarding | location_type | parent_station | platform_code | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01000053216 | bstgjpt | Bus Station | 51.45906 | -2.59298 | 0 | 0 | 010G0005 | 8 | POINT (358898.332 173509.501) |
| 01000053218 | bstgjmw | Bus Station | 51.45901 | -2.59314 | 0 | 0 | 010G0005 | 6 | POINT (358887.171 173504.03) |
| 01000053221 | bstgjgm | Bus Station | 51.45895 | -2.59334 | 0 | 0 | 010G0005 | 3 | POINT (358873.221 173497.47) |
| 0100BRP90233 | bstdmgp | Triangle West | 51.45652 | -2.60802 | 0 | 0 | NaN | NaN | POINT (357851.066 173235.586) |
| 0100BRP90237 | bstdmwa | Queen's Road | 51.45651 | -2.60658 | 0 | 0 | NaN | NaN | POINT (357951.108 173233.644) |

```python
travel_summary_edges.head()
```

| from_stop_id | to_stop_id | frequency | geometry | travel_time_sec |
| --- | --- | --- | --- | --- |
| 01000053216 | 0170SGP90689 | 179.0 | LINESTRING (358898.332 173509.501, 362270.014 ... | 821.22905 |
| 01000053216 | 0190NSZ01231 | 14.0 | LINESTRING (358898.332 173509.501, 336803.818 ... | 3000.00000 |
| 01000053216 | 035059860001 | 28.0 | LINESTRING (358898.332 173509.501, 471026.138 ... | 5625.00000 |
| 01000053216 | 1100DEA57098 | 12.0 | LINESTRING (358898.332 173509.501, 292592.045 ... | 6450.00000 |
| 01000053216 | 360000174 | 46.0 | LINESTRING (358898.332 173509.501, 325332.697 ... | 3750.00000 |

Next we clip the transit network to the Greater London administrative boundary and continue the network analysis on this London-wide graph.

```python
london_boundary = c2g.get_boundaries("Greater London, UK").to_crs(epsg=27700)

travel_summary_nodes, travel_summary_edges = c2g.clip_graph(
    (travel_summary_nodes, travel_summary_edges),
    london_boundary,
    keep_outer_neighbors=False,
)
len(travel_summary_nodes), len(travel_summary_edges)
```

```text
(19233, 23133)
```

```python
travel_summary_nodes.head()
```

| stop_id | stop_code | stop_name | stop_lat | stop_lon | wheelchair_boarding | location_type | parent_station | platform_code | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 210021803340 | hrtajatj | Mount Vernon Hospital | 51.61460025309353 | -0.450657771262085 | 0 | 0 | NaN | NaN | POINT (507371.001 191778) |
| 490000002A | 57685 | Acton Town | 51.50273 | -0.28101 | 0 | 0 | NaN | NaN | POINT (519408.799 179599.927) |
| 490000002B | 50980 | Acton Town | 51.50402 | -0.27986 | 0 | 0 | NaN | NaN | POINT (519485.242 179745.257) |
| 490000003B | 47908 | St Botolph Street | 51.51495 | -0.07514 | 0 | 0 | NaN | NaN | POINT (533661.004 181314.47) |
| 490000003R | 58621 | Aldgate | 51.51408 | -0.07493 | 0 | 0 | NaN | NaN | POINT (533678.12 181218.107) |

`plot_graph()` gives an overview of the clipped network.

```python
# Plot the network with dual encoding (color + width) using city2graph
c2g.plot_graph(
    nodes=travel_summary_nodes,
    edges=travel_summary_edges,
    edge_color='travel_time_sec',
    edge_linewidth=travel_summary_edges['frequency'] / 250,
    edge_alpha=0.8,
    )
plt.show()
```

![Greater London GTFS travel summary graph styled by service frequency and edge thickness](../assets/examples/gtfs_02_london_travel_summary_transit_graph.png)

## 4. Network Centrality Analysis

Betweenness centrality identifies the stops that sit on many shortest paths through the network. In the plot below, node colour encodes centrality and edge width encodes service frequency.

NetworkX is not the fastest option for computing centralities on a network of this size. city2graph provides conversion to rustworkx, which computes the same measures considerably faster.

```python
travel_summary_graph = c2g.gdf_to_nx(
    travel_summary_nodes,
    travel_summary_edges,
)

travel_rx_graph = c2g.nx_to_rx(travel_summary_graph)

betweenness_centrality = rx.betweenness_centrality(travel_rx_graph)

# Set the betweenness centrality as a node attribute
nx.set_node_attributes(
    travel_summary_graph,
    betweenness_centrality,
    "betweenness_centrality"
    )

travel_nodes, travel_edges = c2g.nx_to_gdf(travel_summary_graph)
```

```python
# Calculate quantiles for node size to handle skew in centrality values
# Drop duplicate bin edges to avoid qcut errors when many nodes share the same centrality
centrality_bins = pd.qcut(
    travel_nodes['betweenness_centrality'],
    q=10,
    labels=False,
    duplicates="drop"
)

travel_nodes['centrality_quantile'] = centrality_bins.fillna(0).astype(int) + 1
travel_nodes['node_size_visual'] = travel_nodes['centrality_quantile'] * 15

fig, ax = plt.subplots(figsize=(16, 16))

# Use city2graph to plot the network structure
# Node color represents centrality (skews handled by quantiles)
# Edge width represents frequency
c2g.plot_graph(
    nodes=travel_nodes,
    edges=travel_edges,
    markersize=8,
    node_color='centrality_quantile',
    node_alpha=0.9,
    edge_color='#bbbbbb',
    edge_linewidth=travel_edges['frequency'] / 200,
    edge_alpha=0.7,
    figsize=(16, 16),
    title="Central London Transit Network\nBetweenness Centrality of Stops",
    legend=False,  # remove colorbar
    ax=ax
)

# Add legend for betweenness centrality ranges
cmap = plt.cm.viridis
norm = plt.Normalize(
    vmin=travel_nodes['centrality_quantile'].min(),
    vmax=travel_nodes['centrality_quantile'].max()
)

quantile_ranges = (
    travel_nodes
    .groupby('centrality_quantile')['betweenness_centrality']
    .agg(['min', 'max'])
    .reset_index()
)

handles = [
    mlines.Line2D(
        [],
        [],
        color=cmap(norm(row['centrality_quantile'])),
        marker='o',
        linestyle='',
        markersize=8,
        label=f"{row['min']:.6f} – {row['max']:.6f}"
    )
    for _, row in quantile_ranges.iterrows()
]
ax.legend(handles=handles, title='Betweenness Centrality', loc='lower right')

# Add basemap with a clean, modern style
ctx.add_basemap(ax, crs=travel_nodes.crs, source="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}")

plt.show()
```

![Greater London public transport network coloured by stop betweenness centrality computed with rustworkx](../assets/examples/gtfs_03_london_transit_betweenness_centrality.png)

The stops with the highest betweenness centrality tend to lie along the main corridors of the network.

To look at local patterns, `filter_graph_by_distance` restricts the graph to nodes within a 15-minute (900-second) travel time of the centre of London.

```python
# Filter graph to show network within 15 minutes from central London
center_point = london_boundary.geometry.to_crs(27700).iloc[0].centroid

filtered_travel_summary_graph = c2g.filter_graph_by_distance(
    travel_summary_graph,
    center_point=center_point,
    threshold=900,  # 900 seconds (~15 minutes travel time)
    edge_attr="travel_time_sec"  # Filter by travel time, not physical distance
)
```

```python
filtered_travel_rx_graph = c2g.nx_to_rx(filtered_travel_summary_graph)

betweenness_centrality_filtered = rx.betweenness_centrality(filtered_travel_rx_graph)

# Set the betweenness centrality as a node attribute
nx.set_node_attributes(
    filtered_travel_summary_graph,
    betweenness_centrality_filtered,
    "betweenness_centrality"
    )
```

```python
filtered_travel_nodes, filtered_travel_edges = c2g.nx_to_gdf(
    filtered_travel_summary_graph
    )
```

```python
# Calculate quantiles for node size to handle skew in centrality values
# We bin the data into 5 quantiles and scale the size for visibility
filtered_travel_nodes['centrality_quantile'] = pd.qcut(
    filtered_travel_nodes['betweenness_centrality'],
    q=5,
    labels=False
) + 1
filtered_travel_nodes['node_size_visual'] = filtered_travel_nodes['centrality_quantile'] * 15

fig, ax = plt.subplots(figsize=(16, 16))

# Use city2graph to plot the network structure
# Node size represents centrality (skews handled by quantiles)
# Edge width represents frequency
c2g.plot_graph(
    nodes=filtered_travel_nodes,
    edges=filtered_travel_edges,
    node_color='centrality_quantile',
    markersize=100,
    node_alpha=0.9,
    edge_color='#bbbbbb',
    edge_linewidth=filtered_travel_edges['frequency'] / 200,
    edge_alpha=0.7,
    ax=ax
)

# Add basemap with a clean, modern style
ctx.add_basemap(ax, crs=filtered_travel_nodes.crs, source="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}")

# Add legend for betweenness centrality ranges
cmap = plt.cm.viridis
norm = plt.Normalize(
    vmin=filtered_travel_nodes['centrality_quantile'].min(),
    vmax=filtered_travel_nodes['centrality_quantile'].max()
)

quantile_ranges = (
    filtered_travel_nodes
    .groupby('centrality_quantile')['betweenness_centrality']
    .agg(['min', 'max'])
    .reset_index()
)

handles = [
    mlines.Line2D(
        [],
        [],
        color=cmap(norm(row['centrality_quantile'])),
        marker='o',
        linestyle='',
        markersize=8,
        label=f"{row['min']:.6f} – {row['max']:.6f}"
    )
    for _, row in quantile_ranges.iterrows()
]
ax.legend(handles=handles, title='Betweenness Centrality', loc='lower right')

plt.show()
```

![Central London transit stops within 15 minutes coloured by local betweenness centrality](../assets/examples/gtfs_04_central_london_15min_transit_betweenness_centrality.png)

## 5. Accessibility Analysis with Isochrones

An isochrone is the area reachable from an origin within a given travel time. Comparing isochrones across modes shows how much reach transit adds over walking alone, which makes them a standard tool for accessibility and equity analysis.

`create_isochrone()` builds travel-time relationships from the network edges, finds the nodes reachable within the threshold, and returns a boundary polygon (concave hull, alpha shape, convex hull, or buffer). It works on both homogeneous street networks and heterogeneous walk-plus-transit graphs. This section compares two scenarios from the same origin: walk-only and walk plus transit.

### Walk-Only Baseline

The walk-only baseline uses a walking network fetched for a central London analysis polygon. Restricting the extent keeps the OSM query tractable and gives a direct comparison for the walk-plus-transit scenario.

```python
# Keep walking-network download limited for performance
analysis_radius_m = 10_000  # 10 km radius around Piccadilly Circus

# Piccadilly Circus (WGS84 input coordinate)
piccadilly_circus_lon, piccadilly_circus_lat = -0.1337, 51.5101
piccadilly_circus_point = gpd.GeoSeries.from_xy(
    [piccadilly_circus_lon],
    [piccadilly_circus_lat],
    crs="EPSG:4326",
).to_crs(epsg=27700).iloc[0]

analysis_area = gpd.GeoDataFrame(
    {"name": ["Piccadilly Circus 10km"]},
    geometry=[piccadilly_circus_point.buffer(analysis_radius_m)],
    crs="EPSG:27700",
)
analysis_poly_wgs84 = analysis_area.to_crs(epsg=4326).geometry.iloc[0]

# Configure OSMnx for reliable downloads
ox.settings.use_cache = True
ox.settings.cache_folder = "./cache/osmnx"
ox.settings.requests_timeout = 180

street_graph = ox.graph_from_polygon(
    analysis_poly_wgs84,
    network_type="walk",
    simplify=True,
    retain_all=True,
    truncate_by_edge=True,
)

# Convert to GeoDataFrames and reproject to British National Grid
street_nodes, street_edges = c2g.nx_to_gdf(street_graph)
street_nodes = street_nodes.to_crs(epsg=27700)
street_edges = street_edges.to_crs(epsg=27700)

# Snap isochrone origin to the nearest street node around Piccadilly Circus
nearest_node_idx = street_nodes.geometry.distance(piccadilly_circus_point).idxmin()
center_point = street_nodes.loc[nearest_node_idx, "geometry"]

# Compute walking travel time (seconds) assuming 4.5 km/h
street_edges["length"] = street_edges.geometry.length
street_edges["travel_time_sec"] = street_edges["length"] / 4500 * 3600

street_edges.head()
```

|  |  |  | osmid | access | highway | maxspeed | name | oneway | reversed | length | geometry | bridge | lanes | ref | service | junction | tunnel | width | est_width | area | travel_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 78112 | 25508583 | 0 | 129375498 | permissive | unclassified | 20 mph | Outer Circle | False | False | 19.399136 | LINESTRING (528725 182525.235, 528726.116 1825... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | 15.519308 |
| 78112 | 25508584 | 0 | 129375498 | permissive | unclassified | 20 mph | Outer Circle | False | True | 63.718133 | LINESTRING (528725 182525.235, 528723.33 18258... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | 50.974506 |
| 78112 | 25508584 | 1 | 4257258 | permissive | residential | 20 mph | Cambridge Terrace | False | False | 102.053589 | LINESTRING (528725 182525.235, 528744.582 1825... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | 81.642871 |
| 99884 | 12378884761 | 0 | 4082681 | NaN | footway | NaN | NaN | False | False | 173.282760 | LINESTRING (528245.101 182222.468, 528259.75 1... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | 138.626208 |
| 99884 | 4544836450 | 0 | 5090291 | NaN | footway | NaN | NaN | False | False | 308.182017 | LINESTRING (528245.101 182222.468, 528275.674 ... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | 246.545613 |

```python
walking_labels = ["5 minutes", "10 minutes", "15 minutes"]
walking_threshold_seconds = [300, 600, 900]
# Compute layered walking isochrones in one call
walking_isochrones = c2g.create_isochrone(
    nodes=street_nodes,
    edges=street_edges,
    center_point=center_point,
    threshold=walking_threshold_seconds,
    edge_attr="travel_time_sec",
    method="concave_hull_knn",
    k=50
 )

walking_isochrones["label"] = walking_labels
walking_isochrones.assign(area_km2=(walking_isochrones.geometry.area / 1e6).round(2))[["label", "area_km2"]]
```

|  | label | area_km2 |
| --- | --- | --- |
| 0 | 5 minutes | 0.28 |
| 1 | 10 minutes | 1.13 |
| 2 | 15 minutes | 2.66 |

```python
fig, ax = plt.subplots(figsize=(16, 14))

color_by_label = {
    "5 minutes": "#ff6b6b",
    "10 minutes": "#48dbfb",
    "15 minutes": "#1dd1a1",
}

# Plot larger thresholds first for layering
for _, row in walking_isochrones.sort_values("threshold", ascending=False).iterrows():
    row_gdf = gpd.GeoDataFrame([row], geometry="geometry", crs=walking_isochrones.crs)
    row_gdf.plot(
        ax=ax,
        alpha=0.35,
        color=color_by_label.get(row["label"], "#1dd1a1"),
        edgecolor="#111111",
        linewidth=1.25,
        label=row["label"],
        zorder=2,
    )

# Origin marker
ax.plot(center_point.x, center_point.y, "r*", markersize=28, markeredgecolor="white", label="Origin", zorder=4)

# Basemap for context
ctx.add_basemap(ax, crs=street_nodes.crs, source=ctx.providers.Esri.WorldGrayCanvas, alpha=0.6)

ax.set_title("Walking Accessibility Isochrones\nWalk Travel Times from Center of London", fontsize=16, color="black", pad=18)
ax.legend(loc="upper right", framealpha=0.9)
ax.axis("off")
plt.tight_layout()
plt.show()
```

![Five-, ten- and fifteen-minute walking accessibility isochrones from Piccadilly Circus, London](../assets/examples/gtfs_05_london_walking_accessibility_isochrones.png)

### Walk + Transit

With a multimodal graph combining street intersections and bus stops, walk-plus-transit isochrones are computed over `travel_time_sec` across all edge types. The difference from the walk-only baseline is the accessibility gained from transit.

```python
hetero_nodes = {
    "street_intersection": street_nodes,
    "bus_station": travel_summary_nodes,
}

hetero_edges = {
    ("street_intersection", "is_connected_to", "street_intersection"): street_edges,
    ("bus_station", "is_next_to", "bus_station"): travel_summary_edges,
}
```

```python
_, bridged_edges = c2g.bridge_nodes(hetero_nodes, source_node_types=["bus_station"])

bridged_edges[('bus_station', 'is_nearby', 'street_intersection')]["travel_time_sec"] = bridged_edges[('bus_station', 'is_nearby', 'street_intersection')].geometry.length / 4500 * 3600

hetero_edges.update(bridged_edges)
```

```python
multimodal_labels = ["5 minutes", "10 minutes", "15 minutes"]
multimodal_threshold_seconds = [300, 600, 900]

# Compute layered multimodal isochrones in one call
multimodal_isochrones = c2g.create_isochrone(
    nodes=hetero_nodes,
    edges=hetero_edges,
    center_point=center_point,
    threshold=multimodal_threshold_seconds,
    edge_attr="travel_time_sec",
    cut_edge_types=[("bus_station", "is_next_to", "bus_station")],  # Only cut walking edges for multimodal isochrone
    method="concave_hull_knn",
    k=50
 )

multimodal_isochrones["label"] = multimodal_labels
multimodal_isochrones.assign(area_km2=(multimodal_isochrones.geometry.area / 1e6).round(2))[["label", "area_km2"]]
```

|  | label | area_km2 |
| --- | --- | --- |
| 0 | 5 minutes | 0.38 |
| 1 | 10 minutes | 3.63 |
| 2 | 15 minutes | 25.72 |

```python
fig, ax = plt.subplots(figsize=(16, 14))

color_by_label = {
    "5 minutes": "#ff6b6b",
    "10 minutes": "#48dbfb",
    "15 minutes": "#1dd1a1",
}

# Plot larger thresholds first for layering
for _, row in multimodal_isochrones.sort_values("threshold", ascending=False).iterrows():
    row_gdf = gpd.GeoDataFrame([row], geometry="geometry", crs=multimodal_isochrones.crs)
    row_gdf.plot(
        ax=ax,
        alpha=0.35,
        color=color_by_label.get(row["label"], "#1dd1a1"),
        edgecolor="#111111",
        linewidth=1.25,
        label=row["label"],
        zorder=2,
    )

# Origin marker
ax.plot(center_point.x, center_point.y, "r*", markersize=28, markeredgecolor="white", label="Origin", zorder=4)

# Basemap for context
ctx.add_basemap(ax, crs=street_nodes.crs, source=ctx.providers.Esri.WorldGrayCanvas, alpha=0.6)

ax.set_title("Multimodal Accessibility Isochrones\nWalk + Transit Travel Times from Center of London", fontsize=16, color="black", pad=18)
ax.legend(loc="upper right", framealpha=0.9)
ax.axis("off")
plt.tight_layout()
plt.show()
```

![Five-, ten- and fifteen-minute multimodal walk and public transport accessibility isochrones from Piccadilly Circus, London](../assets/examples/gtfs_06_london_multimodal_walk_transit_isochrones.png)

### Isochrones from Multiple Origins

`create_isochrone()` accepts a sequence of origin points and unions reachability across all of them in a single shortest-path pass. Here five major Central London railway termini (King's Cross St Pancras, Paddington, Waterloo, Liverpool Street and Victoria) are snapped to the walking network and evaluated together on the multimodal walk-plus-transit graph at 5-, 10- and 15-minute thresholds.

```python
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Five major Central London railway termini (WGS84 lon/lat)
london_hubs = [
    ("King's Cross St Pancras", -0.1238, 51.5308),
    ("Paddington", -0.1759, 51.5154),
    ("Waterloo", -0.1132, 51.5033),
    ("Liverpool Street", -0.0823, 51.5178),
    ("Victoria", -0.1448, 51.4952),
]

hub_labels = [name for name, _, _ in london_hubs]
candidate_hubs = gpd.GeoSeries.from_xy(
    [lon for _, lon, _ in london_hubs],
    [lat for _, _, lat in london_hubs],
    crs="EPSG:4326",
).to_crs(street_nodes.crs)

# Snap each terminus to its nearest walking-network node
hub_origins = [
    street_nodes.loc[street_nodes.geometry.distance(pt).idxmin(), "geometry"]
    for pt in candidate_hubs
]

cut_transit_edges = [
    ("bus_station", "is_next_to", "bus_station"),
    ("bus_station", "is_nearby", "street_intersection"),
    ("street_intersection", "is_nearby", "bus_station"),
]

# Unioned 5-, 10- and 15-minute multimodal reach across all five termini
multi_thresholds = [300, 600, 900]
multi_hub_isochrones = c2g.create_isochrone(
    nodes=hetero_nodes,
    edges=hetero_edges,
    center_point=hub_origins,
    threshold=multi_thresholds,
    edge_attr="travel_time_sec",
    cut_edge_types=cut_transit_edges,
    method="buffer",
    buffer_distance=40,
    fill_holes=True,
)
multi_hub_isochrones["label"] = [f"{int(t) // 60} minutes" for t in multi_hub_isochrones["threshold"]]
multi_hub_isochrones.assign(area_km2=(multi_hub_isochrones.geometry.area / 1e6).round(2))[["label", "area_km2"]]
```

|  | label | area_km2 |
| --- | --- | --- |
| 0 | 5 minutes | 2.66 |
| 1 | 10 minutes | 29.85 |
| 2 | 15 minutes | 82.96 |

```python
fig, ax = plt.subplots(figsize=(14, 11), facecolor="white")

layer_colours = {300: "#1d4e89", 600: "#4ea8de", 900: "#a9d6e5"}
for seconds in reversed(multi_thresholds):
    layer = multi_hub_isochrones.loc[multi_hub_isochrones["threshold"] == seconds]
    layer.plot(
        ax=ax,
        color=layer_colours[seconds],
        edgecolor="#1e3a5f",
        linewidth=0.35,
        alpha=0.82,
        zorder=2,
    )

# Frame tightly around the combined 15-minute footprint
xmin, ymin, xmax, ymax = multi_hub_isochrones.total_bounds
pad_x = (xmax - xmin) * 0.08
pad_y = (ymax - ymin) * 0.08
ax.set_xlim(xmin - pad_x, xmax + pad_x)
ax.set_ylim(ymin - pad_y, ymax + pad_y)
ax.set_aspect("equal")

ctx.add_basemap(
    ax,
    crs=street_nodes.crs,
    source=ctx.providers.Esri.WorldGrayCanvas,
    alpha=0.65,
    zorder=1,
)

# Plot origin markers and readable station labels
label_offsets = {
    "King's Cross St Pancras": (180, 260),
    "Paddington": (-950, 260),
    "Waterloo": (180, -340),
    "Liverpool Street": (180, 220),
    "Victoria": (-680, -340),
}
for pt, name in zip(hub_origins, hub_labels, strict=True):
    ax.scatter(
        pt.x,
        pt.y,
        s=95,
        marker="D",
        color="#e63946",
        edgecolor="white",
        linewidth=1.2,
        zorder=5,
    )
    dx, dy = label_offsets[name]
    ax.text(
        pt.x + dx,
        pt.y + dy,
        name,
        fontsize=9.5,
        fontweight="bold",
        color="#1d2d44",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
        zorder=6,
    )

handles = [
    Patch(facecolor=layer_colours[s], edgecolor="#1e3a5f", linewidth=0.4, label=f"Within {s // 60} minutes")
    for s in multi_thresholds
]
handles.append(
    Line2D(
        [], [], marker="D", linestyle="none", color="#e63946",
        markeredgecolor="white", markersize=7, label="Railway terminus",
    )
)
ax.legend(handles=handles, title="Walk + transit (5 termini)", loc="lower right", framealpha=0.95)
ax.set_title(
    "Multi-Origin Multimodal Isochrones (Walk + Transit)\nFive Central London Railway Termini",
    fontsize=15,
    fontweight="bold",
    color="#1d2d44",
    pad=14,
)
ax.axis("off")
plt.tight_layout()
plt.show()
```

![Multi-origin walk and transit isochrones at 5, 10 and 15 minutes from five Central London railway termini](../assets/examples/gtfs_07_london_multi_origin_termini_multimodal_isochrones.png)

### Comparing Isochrone Polygon Methods

`create_isochrone()` supports four polygon-construction methods, plus optional hole filling for buffers:

- `convex_hull`: smallest convex polygon enclosing all reachable nodes.
- `concave_hull_knn`: k-nearest-neighbour concave hull tightening around reachable nodes.
- `concave_hull_alpha`: Shapely alpha-shape concave hull controlled by `hull_ratio` (fast C implementation for large networks).
- `buffer`: buffers reachable street geometries directly (`buffer_distance` in CRS units), with optional `fill_holes=True` to remove interior rings enclosed by street circuits while keeping separate transit pockets apart (see [Filling holes in buffer isochrones](isochrone_holes.md)).

Below, the multimodal graph is built once with `gdf_to_nx()` and passed via `graph=` to every method across ten evenly spaced travel-time thresholds from 2 to 20 minutes (every 2 minutes) from Piccadilly Circus. Plotting all five contour maps on a shared extent and colour scale makes the geometric trade-offs clear across both inner walking rings and outer transit corridors.

```python
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.cm import ScalarMappable

# Build the multimodal NetworkX graph once so every method reuses it
multimodal_graph = c2g.gdf_to_nx(nodes=hetero_nodes, edges=hetero_edges)

# Ten evenly spaced thresholds: 2 to 20 minutes every 2 minutes
contour_minutes = list(range(2, 22, 2))
contour_thresholds = [m * 60 for m in contour_minutes]

common_args = dict(
    graph=multimodal_graph,
    center_point=center_point,
    threshold=contour_thresholds,
    edge_attr="travel_time_sec",
    cut_edge_types=cut_transit_edges,
)

iso_convex = c2g.create_isochrone(**common_args, method="convex_hull")
iso_knn = c2g.create_isochrone(**common_args, method="concave_hull_knn", k=50)
iso_alpha = c2g.create_isochrone(**common_args, method="concave_hull_alpha", hull_ratio=0.15)
iso_buffer = c2g.create_isochrone(
    **common_args, method="buffer", buffer_distance=35, resolution=4, fill_holes=False
)
iso_buffer_filled = c2g.create_isochrone(
    **common_args, method="buffer", buffer_distance=35, resolution=4, fill_holes=True
)

method_results = [
    ("convex_hull", iso_convex),
    ("concave_hull_knn (k=50)", iso_knn),
    ("concave_hull_alpha (hull_ratio=0.15)", iso_alpha),
    ("buffer (35 m, fill_holes=False)", iso_buffer),
    ("buffer (35 m, fill_holes=True)", iso_buffer_filled),
]

area_summary = pd.DataFrame(
    [
        {
            "method": label,
            **{
                f"{int(row['threshold']) // 60} min (km²)": round(row.geometry.area / 1e6, 2)
                for _, row in gdf.iterrows()
                if int(row["threshold"]) in (360, 720, 1200)
            },
        }
        for label, gdf in method_results
    ]
)

# Shared map bounds framed tightly around the main contiguous 20-minute polygon
outer_geom = iso_convex.loc[iso_convex["threshold"] == max(contour_thresholds), "geometry"].iloc[0]
main_part = max(outer_geom.geoms, key=lambda g: g.area) if hasattr(outer_geom, "geoms") else outer_geom
m_xmin, m_ymin, m_xmax, m_ymax = main_part.bounds
m_pad_x = (m_xmax - m_xmin) * 0.14
m_pad_y = (m_ymax - m_ymin) * 0.05
shared_xlim = (m_xmin - m_pad_x, m_xmax + m_pad_x)
shared_ylim = (m_ymin - m_pad_y, m_ymax + m_pad_y)

# Fixed canvas geometry matched to the shared extent so every figure has identical dimensions
map_aspect = (shared_ylim[1] - shared_ylim[0]) / (shared_xlim[1] - shared_xlim[0])
map_w_in = 8.4
map_h_in = map_w_in * map_aspect
margin_x_in = 0.30
bottom_in = 1.02
top_in = 0.78
fig_w_in = map_w_in + 2 * margin_x_in
fig_h_in = map_h_in + bottom_in + top_in

# Sequential contour palette from deep navy (2 min) to light mint-lime (20 min)
contour_cmap = mcolors.ListedColormap(
    plt.cm.YlGnBu(np.linspace(0.95, 0.18, len(contour_thresholds)))
)
band_bounds = [0, *contour_minutes]
contour_norm = mcolors.BoundaryNorm(band_bounds, contour_cmap.N)


def plot_contour_map(iso_gdf, method_label, edge_linewidth=0.55):
    fig = plt.figure(figsize=(fig_w_in, fig_h_in), facecolor="white")
    ax = fig.add_axes(
        [margin_x_in / fig_w_in, bottom_in / fig_h_in, map_w_in / fig_w_in, map_h_in / fig_h_in]
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(*shared_xlim)
    ax.set_ylim(*shared_ylim)
    ax.set_autoscale_on(False)

    ordered = iso_gdf.sort_values("threshold", ascending=False).reset_index(drop=True)
    n_bands = len(ordered)
    for idx, row in ordered.iterrows():
        band_idx = n_bands - 1 - idx
        fill_colour = contour_cmap(band_idx)
        edge_colour = tuple(c * 0.62 for c in fill_colour[:3]) + (0.92,)
        layer = gpd.GeoDataFrame([row], geometry="geometry", crs=iso_gdf.crs)
        layer.plot(
            ax=ax,
            facecolor=fill_colour,
            edgecolor=edge_colour,
            linewidth=edge_linewidth,
            alpha=0.88,
            zorder=2 + idx * 0.1,
        )

    ax.set_xlim(*shared_xlim)
    ax.set_ylim(*shared_ylim)
    ctx.add_basemap(
        ax,
        crs=street_nodes.crs,
        source=ctx.providers.Esri.WorldGrayCanvas,
        alpha=0.72,
        reset_extent=False,
        zorder=1,
    )
    ax.set_xlim(*shared_xlim)
    ax.set_ylim(*shared_ylim)

    ax.scatter(
        center_point.x,
        center_point.y,
        s=115,
        marker="D",
        color="#e63946",
        edgecolor="white",
        linewidth=1.3,
        zorder=10,
    )
    ax.legend(
        handles=[
            Line2D(
                [], [], marker="D", linestyle="none", color="#e63946",
                markeredgecolor="white", markersize=7.5, label="Piccadilly Circus (origin)",
            )
        ],
        loc="upper right",
        framealpha=0.95,
        facecolor="white",
        edgecolor="#cbd5e1",
    )

    cax = fig.add_axes(
        [margin_x_in / fig_w_in, 0.56 / fig_h_in, map_w_in / fig_w_in, 0.28 / fig_h_in]
    )
    sm = ScalarMappable(cmap=contour_cmap, norm=contour_norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=band_bounds)
    cbar.set_label(
        "Walk + transit travel time from Piccadilly Circus (minutes)",
        fontsize=10.5,
        color="#1d2d44",
        labelpad=6,
    )
    cbar.ax.tick_params(labelsize=9.5, colors="#1d2d44")
    cbar.outline.set_edgecolor("#94a3b8")
    cbar.outline.set_linewidth(0.7)

    ax.set_title(
        f"Walk + Transit Isochrone Contours (2 to 20 min)\n{method_label}",
        fontsize=13,
        fontweight="bold",
        color="#1d2d44",
        pad=12,
        linespacing=1.3,
    )
    ax.axis("off")
    plt.show()


area_summary
```

|  | method | 6 min (km²) | 12 min (km²) | 20 min (km²) |
| --- | --- | --- | --- | --- |
| 0 | convex_hull | 1.10 | 17.29 | 100.96 |
| 1 | concave_hull_knn (k=50) | 0.73 | 10.99 | 73.43 |
| 2 | concave_hull_alpha (hull_ratio=0.15) | 0.70 | 11.47 | 82.38 |
| 3 | buffer (35 m, fill_holes=False) | 0.90 | 10.31 | 63.65 |
| 4 | buffer (35 m, fill_holes=True) | 0.91 | 11.04 | 71.16 |

#### 1. Convex hull (`method="convex_hull"`)

Encloses all reachable nodes at each threshold in the smallest convex polygon. It is fast and produces clean outer envelopes, spanning across parks, rivers and unserved gaps between transit corridors.

```python
plot_contour_map(iso_convex, "method='convex_hull'", edge_linewidth=0.75)
```

![Walk and transit isochrone contours from 2 to 20 minutes around Piccadilly Circus using convex_hull](../assets/examples/gtfs_08_isochrone_method_convex_hull_london.png)

#### 2. Concave hull via k-NN (`method="concave_hull_knn"`)

Tightens each contour ring around the reachable node cloud using k-nearest neighbours (`k=50`), tracing branching corridors while carving back across unserved gaps. Increasing `k` moves each contour closer to the convex hull.

```python
plot_contour_map(iso_knn, "method='concave_hull_knn' (k=50)", edge_linewidth=0.6)
```

![Walk and transit isochrone contours from 2 to 20 minutes around Piccadilly Circus using concave_hull_knn](../assets/examples/gtfs_09_isochrone_method_concave_hull_knn_london.png)

#### 3. Concave hull via alpha shape (`method="concave_hull_alpha"`)

Uses Shapely's C-backed concave hull (`hull_ratio=0.15`), scaling cleanly to large urban networks while producing smooth outer contours and separate transit islands.

```python
plot_contour_map(iso_alpha, "method='concave_hull_alpha' (hull_ratio=0.15)", edge_linewidth=0.55)
```

![Walk and transit isochrone contours from 2 to 20 minutes around Piccadilly Circus using concave_hull_alpha](../assets/examples/gtfs_10_isochrone_method_concave_hull_alpha_london.png)

#### 4. Street buffer (`method="buffer"`, `fill_holes=False`)

Buffers reachable street geometries by `35` m directly, tracing individual corridors and station catchments while exposing unreached interiors inside large parks, waterways and city blocks.

```python
plot_contour_map(iso_buffer, "method='buffer' (35 m, fill_holes=False)", edge_linewidth=0.25)
```

![Walk and transit isochrone contours from 2 to 20 minutes around Piccadilly Circus using a 35 m street buffer with fill_holes=False](../assets/examples/gtfs_11_isochrone_method_buffer_london.png)

#### 5. Street buffer with filled holes (`method="buffer"`, `fill_holes=True`)

Applies the same `35` m street buffer and fills interior rings enclosed by reachable road circuits (expanding the 20-minute footprint from `63.65` km² to `71.16` km²) while preserving gaps between disconnected transit pockets.

```python
plot_contour_map(iso_buffer_filled, "method='buffer' (35 m, fill_holes=True)", edge_linewidth=0.25)
```

![Walk and transit isochrone contours from 2 to 20 minutes around Piccadilly Circus using a 35 m street buffer with fill_holes=True](../assets/examples/gtfs_12_isochrone_method_buffer_fill_holes_london.png)
