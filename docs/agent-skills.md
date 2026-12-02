---
seo_title: "City2Graph Agent Skill: Install SKILL.md for Claude Code, Codex, Cursor & AI Agents"
description: "Install the official City2Graph Agent Skill (SKILL.md) with one command or a ZIP download for Claude Code, Codex, Cursor, Gemini CLI, GitHub Copilot, and Antigravity. Build urban, transport, and spatial graphs in pure Python from custom GIS files, Overture Maps, and OpenStreetMap."
date_published: "2026-12-02"
date_modified: "2026-12-02"
hide:
  - navigation
about:
  - "Agent Skills"
  - "SKILL.md"
  - "Spatial Network Analysis"
  - "Urban Analytics"
  - "Synthetic GTFS"
  - "Overture Maps"
  - "GeoAI"
  - "AI Coding Agents"
faq:
  - question: "How do I install the City2Graph Agent Skill?"
    answer: "Run npx skills add c2g-dev/city2graph in your project directory, or use the curl one-liner or ZIP download on this page if Node.js is unavailable. For Claude.ai on the web, download city2graph.zip and upload it in Settings under Capabilities > Skills."
  - question: "Which AI coding agents support the City2Graph skill?"
    answer: "The package follows the open Agent Skills specification (SKILL.md) and works with Claude Code, Claude.ai, OpenAI Codex, Cursor, Google Antigravity, Gemini CLI, GitHub Copilot, Windsurf, Cline, and OpenClaw."
  - question: "Does the City2Graph skill require PyTorch, Java, or a routing server?"
    answer: "No. Core City2Graph runs in pure Python 3.12-3.14 using GeoPandas, NetworkX, rustworkx, and DuckDB with no Java runtime, routing daemon, or spatial database server. PyTorch and PyTorch Geometric are optional extras needed only for PyG tensor conversion."
  - question: "Can AI agents use City2Graph with my own Shapefiles, GeoPackages, or custom transit tables?"
    answer: "Yes. The skill teaches agents how to build routable directed road graphs, catchments, OD travel-time matrices, urban morphology graphs, spatial weights, and custom transit scenarios directly from your own GeoDataFrames, Shapefiles, GeoPackages, GeoJSON files, CSV OD tables, and custom transit DataFrames."
  - question: "What urban and spatial analysis tasks does the skill cover?"
    answer: "It covers custom and Overture Maps directed road routing with speed limits and one-way rules, synthetic GTFS generation from OpenStreetMap when no agency feed exists, proposed transit line scenario testing, walking/driving/multimodal isochrones, sparse edge-snapped OD cost matrices, road-network-distance spatial weights, urban morphology and dual street networks, OD mobility flows, centrality and closure simulations, multi-layer metapaths, and optional PyTorch Geometric round-trips."
  - question: "Where are the raw SKILL.md and reference files hosted?"
    answer: "They are hosted directly on this site under skills/city2graph/SKILL.md alongside skills/city2graph/references/api-reference.md, skills/city2graph/references/workflows-and-patterns.md, and the ready-to-install archive skills/city2graph.zip, synced automatically from the c2g-dev/city2graph repository."
---

# City2Graph Agent Skill

Give your AI coding agent verified, up-to-date knowledge of **City2Graph** (`city2graph` v1.2.0). The official Agent Skill follows the open [Agent Skills specification](https://agentskills.io/specification) so assistants write accurate pure-Python workflows for custom GIS datasets, Overture Maps, OpenStreetMap synthetic GTFS, accessibility analysis, spatial networks, urban morphology, and optional PyTorch Geometric pipelines.

<div class="paper-actions" markdown="1">
  <a class="md-button md-button--primary" href="skills/city2graph.zip" download>Download Skill (.zip)</a>
  <a class="md-button" href="skills/city2graph/SKILL.md" target="_blank" rel="noopener">View Raw SKILL.md</a>
  <a class="md-button" href="https://github.com/c2g-dev/city2graph/tree/main/skills/city2graph" target="_blank" rel="noopener">Browse on GitHub</a>
</div>

## Quick Install

Choose the installation method that matches your environment:

=== "`npx skills` (Recommended)"

    Install into the current project (works with Claude Code, Codex, Cursor, Antigravity, Gemini CLI, GitHub Copilot, and compatible agents):

    ```bash
    npx skills add c2g-dev/city2graph
    ```

    Install globally for every project on your machine:

    ```bash
    npx skills add c2g-dev/city2graph -g
    ```

=== "`curl` + `unzip`"

    Download and unpack the hosted skill archive directly from `city2graph.net` with no Node.js or Git required.

    **Universal / Codex / Antigravity / Gemini CLI (`.agents/skills/`):**

    ```bash
    mkdir -p .agents/skills && curl -fsSL https://city2graph.net/latest/skills/city2graph.zip -o /tmp/city2graph-skill.zip && unzip -oq /tmp/city2graph-skill.zip -d .agents/skills && rm /tmp/city2graph-skill.zip
    ```

    **Claude Code (`.claude/skills/`):**

    ```bash
    mkdir -p .claude/skills && curl -fsSL https://city2graph.net/latest/skills/city2graph.zip -o /tmp/city2graph-skill.zip && unzip -oq /tmp/city2graph-skill.zip -d .claude/skills && rm /tmp/city2graph-skill.zip
    ```

    **Cursor (`.cursor/skills/`):**

    ```bash
    mkdir -p .cursor/skills && curl -fsSL https://city2graph.net/latest/skills/city2graph.zip -o /tmp/city2graph-skill.zip && unzip -oq /tmp/city2graph-skill.zip -d .cursor/skills && rm /tmp/city2graph-skill.zip
    ```

    **GitHub Copilot (`.github/skills/`):**

    ```bash
    mkdir -p .github/skills && curl -fsSL https://city2graph.net/latest/skills/city2graph.zip -o /tmp/city2graph-skill.zip && unzip -oq /tmp/city2graph-skill.zip -d .github/skills && rm /tmp/city2graph-skill.zip
    ```

=== "Claude.ai / ZIP"

    1. Download [city2graph.zip](skills/city2graph.zip).
    2. In **Claude.ai**, open **Settings -> Capabilities -> Skills** and upload `city2graph.zip`.
    3. For any local agent, unzip `city2graph.zip` into your agent's skills directory (for example `~/.agents/skills/` or `~/.claude/skills/`).

=== "Direct URL"

    Point any web-enabled assistant directly at the canonical Markdown files hosted on this site:

    ```text
    https://city2graph.net/latest/skills/city2graph/SKILL.md
    https://city2graph.net/latest/llms.txt
    ```

!!! tip "Install the Python package too"
    The skill guides your agent on how to write City2Graph code. To execute the generated scripts, install the Python library in your environment with `pip install city2graph` (see the [Installation Guide](installation.md) for conda-forge and optional PyTorch Geometric extras).

## Example Prompts to Try

After installing the skill, copy any prompt below into your agent. You do not need to name internal functions; the skill guides the agent to choose the right City2Graph workflow automatically.

**1. Public transport catchments for any city (no GTFS file needed)**

```text
Map where someone can reach in 15, 30, and 45 minutes by walking and public
transport from Tokyo Station using OpenStreetMap transit routes (no GTFS
file needed), report the schedule assumptions used, and compare that
catchment against walking alone.
```

**2. Walkable dining access: mean street distance to the 5 nearest restaurants**

```text
Measure walkable dining access across my study area using homes.gpkg,
restaurants.gpkg, and streets.gpkg (or Overture Maps data for my city):
compute the mean walking distance along the street network from each home to
its 5 nearest restaurants, highlight underserved blocks, and export the
scored layer to GeoPackage.
```

**3. Road-network bottleneck and bridge-closure impact (network analysis)**

```text
Build a directed driving network for Liverpool from Overture Maps with posted
speed limits, rank the most critical road corridors by betweenness centrality,
simulate closing the top-ranked bridge, and quantify which neighbourhoods
experience the largest increase in travel time to the nearest hospital.
```

**4. Predict missing building land use with a GNN**

```text
Build a spatial graph of buildings in buildings.gpkg connected to their
nearest neighbours along streets.gpkg, train a PyTorch Geometric GNN to
predict missing land-use categories from each building's features and
surrounding context, and save the predicted map to GeoPackage.
```

**5. Morning-peak multimodal catchments from an existing GTFS feed**

```text
Using london_gtfs.zip and the local walking street network, map where a
commuter can reach in 15, 30, and 45 minutes by walking and public transport
from King's Cross at 08:00 on a weekday, and test how adding a proposed
10-minute-headway bus route expands the reachable area.
```

**6. Commuting hubs and functional regions from an OD matrix**

```text
Turn commuting_od.csv and wards.gpkg into a directed spatial mobility network,
rank the top employment hubs by weighted centrality, detect commuter
communities, and plot the strongest origin-destination corridors on a map.
```

## What the Skill Covers

The package pairs a short [SKILL.md](skills/city2graph/SKILL.md) with two reference files: the full v1.2.0 function list and worked end-to-end scripts. Your agent reads the main file first and opens the references only when it needs extra detail.

| Analysis Domain | Included Workflows |
| :--- | :--- |
| **Custom local GIS data** | Shapefile, GeoPackage, GeoJSON, and GeoParquet roads, buildings, parcels, zones, and facility points converted directly into validated, editable graphs (`segments_to_graph`, `morphological_graph`, `validate_gdf`) |
| **Overture Maps routing & form** | Mode-filtered directed road networks (`car`, `bicycle`, `foot`, `bus`, `truck`), normalised `max_speed_kph`, one-way arc expansion, and largest strongly connected component (`load_overture_data`, `process_overture_segments`, `remove_isolated_components`) |
| **Public transport & scenarios** | Official GTFS ZIP archives (`load_gtfs`), synthetic GTFS from OpenStreetMap when no feed exists (`load_osm_transport`), hypothetical line/timetable scenarios (`create_gtfs`, `save_gtfs`), assumption audits (`get_gtfs_summary`), and GBFS shared-mobility feeds (`load_gbfs`) |
| **Accessibility & catchments** | Multi-threshold walking, driving, and multimodal walk-plus-transit isochrones (`create_isochrone` with `cut_edge_types` and `fill_holes=True`) and fast sparse edge-snapped OD cost tables/matrices (`network_costs`, `network_cost_matrix`) |
| **Spatial weights & multi-layer graphs** | KNN, fixed-radius, Delaunay, Gabriel, RNG, Waxman, EMST, and queen/rook contiguity under street-network, Euclidean, or Manhattan distances, plus cross-layer bridging (`bridge_nodes`) and zone containment (`group_nodes`) |
| **Urban morphology & mobility** | Multi-scale building-tessellation-street graphs (`morphological_graphs`), primal-to-dual street networks (`dual_graph`), and OD commuting/migration flow graphs (`od_matrix_to_graph`) |
| **Resilience, centrality & optional GeoAI** | Link-closure simulations, fast Rust-backed centrality (`nx_to_rx`, `rx_to_nx`), composite metapaths (`add_metapaths`, `add_metapaths_by_weight`), and optional PyTorch Geometric `Data`/`HeteroData` round-trips (`gdf_to_pyg`, `pyg_to_gdf`) |

## Hosted Skill Files

These files come directly from `skills/city2graph/` in the repository and are checked automatically on every build:

| File | Purpose |
| :--- | :--- |
| [`SKILL.md`](skills/city2graph/SKILL.md) | Overview, installation, common workflows, and key rules (under 500 lines) |
| [`references/api-reference.md`](skills/city2graph/references/api-reference.md) | Public v1.2.0 function signatures, parameters, and return types across all 8 modules |
| [`references/workflows-and-patterns.md`](skills/city2graph/references/workflows-and-patterns.md) | Worked end-to-end scripts for custom GIS files, transit, Overture Maps, rustworkx, metapaths, and troubleshooting |
| [`city2graph.zip`](skills/city2graph.zip) | Downloadable archive containing the full `city2graph/` skill folder |

## FAQ

<!-- faq -->
