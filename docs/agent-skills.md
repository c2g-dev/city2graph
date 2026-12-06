---
seo_title: "City2Graph Agent Skill: Install SKILL.md for Claude Code, Codex, Cursor & AI Agents"
description: "Install the official City2Graph Agent Skill (SKILL.md) with one command or a ZIP download for Claude Code, Codex, Cursor, Gemini CLI, GitHub Copilot, and Antigravity. Build urban, transport, and spatial graphs in pure Python from custom GIS files, Overture Maps, and OpenStreetMap."
date_published: "2026-12-02"
date_modified: "2026-12-04"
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
    answer: "Yes. The skill starts from the data you have: any GIS file that GeoPandas can read, GeoDataFrames, origin-destination tables, planned route tables, and existing NetworkX graphs. These can be mixed with Overture Maps, GTFS, and OpenStreetMap data."
  - question: "What urban and spatial analysis tasks does the skill cover?"
    answer: "It covers catchments, travel times, and access to facilities on foot, by car, and by public transport, GTFS generated from OpenStreetMap or your own route tables, centrality, road closures and proposed lines, urban form, contiguity and proximity graphs, commuting and migration flows, graphs that join several of these layers, and conversion between GeoPandas, NetworkX, rustworkx, and PyTorch Geometric."
  - question: "Where are the raw SKILL.md and reference files hosted?"
    answer: "They are hosted directly on this site under skills/city2graph/SKILL.md alongside one reference file per City2Graph module in skills/city2graph/references/ and the ready-to-install archive skills/city2graph.zip, synced automatically from the c2g-dev/city2graph repository."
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

After installing the skill, try asking your agent any of the prompts below. You do not need to name internal functions; the skill guides the agent to choose the right City2Graph workflow automatically.

1. **Public transport catchments for any city (no GTFS file needed):**
   "Map where someone can reach in 15, 30, and 45 minutes by walking and public transport from Tokyo Station using OpenStreetMap transit routes (no GTFS file needed), report the schedule assumptions used, and compare that catchment against walking alone."
2. **Walkable dining access (mean street distance to the 5 nearest restaurants):**
   "Measure walkable dining access across my study area using `homes.gpkg`, `restaurants.gpkg`, and `streets.gpkg` (or Overture Maps data for my city): compute the mean walking distance along the street network from each home to its 5 nearest restaurants, highlight underserved blocks, and export the scored layer to GeoPackage."
3. **Road-network bottleneck and bridge-closure impact (network analysis):**
   "Build a directed driving network for Liverpool from Overture Maps with posted speed limits, rank the most critical road corridors by betweenness centrality, simulate closing the top-ranked bridge, and quantify which neighbourhoods experience the largest increase in travel time to the nearest hospital."
4. **Morning-peak multimodal catchments from an existing GTFS feed:**
   "Using `london_gtfs.zip` and the local walking street network, map where a commuter can reach in 15, 30, and 45 minutes by walking and public transport from King's Cross at 08:00 on a weekday, and test how adding a proposed 10-minute-headway bus route expands the reachable area."
5. **Commuting hubs and functional regions from an OD matrix:**
   "Turn `commuting_od.csv` and `wards.gpkg` into a directed spatial mobility network, rank the top employment hubs by weighted centrality, detect commuter communities, and plot the strongest origin-destination corridors on a map."
6. **Predict land prices with a GNN:**
   "Build a spatial graph from `parcels.gpkg` (with land-use categories and observed land prices) and `pois.gpkg` by linking contiguous parcels and connecting parcels to nearby POIs, train a PyTorch Geometric GNN to predict land prices across the study area, and export the predicted price map to GeoPackage."

## What the Skill Covers

The package pairs a short [SKILL.md](skills/city2graph/SKILL.md) with one reference file for each City2Graph module, as in the [API reference](api/index.md). Your agent reads the main file first, which helps it choose the data source, the relation between places, and the analysis. It then opens only the references for the task.

| Area | Included |
| :--- | :--- |
| **Data** | Local GIS files, GeoDataFrames, and CSV tables, Overture Maps roads, buildings, places, land use, water, and administrative areas, GTFS and GBFS feeds, and GTFS generated from OpenStreetMap or your own route tables, in any combination |
| **Relations** | Street networks, buildings and the space around them, shared borders, proximity by straight line or along streets, public transport services, origin-destination flows, and links between layers |
| **Analyses** | Nearest facilities and travel times, catchments on foot, by car, and by public transport, centrality, closures and proposed lines, urban form, hubs and functional regions |
| **Interchange** | GeoPandas, NetworkX, rustworkx, and PyTorch Geometric with IDs, geometry, and CRS kept, and export to GIS files and maps |
| **Checks** | Mistakes that raise no error but change the result, such as missing one-way information, unreachable origins, or ignored waiting time |

## Hosted Skill Files

These files come directly from `skills/city2graph/` in the repository. The test suite runs the offline examples in every file.

| File | Purpose |
| :--- | :--- |
| [`SKILL.md`](skills/city2graph/SKILL.md) | When to use the skill, choice of data, relation, and analysis, short examples, and checks |
| [`references/data.md`](skills/city2graph/references/data.md) | Local GIS files and tables, and Overture Maps roads, buildings, places, land use, water, and administrative areas |
| [`references/morphology.md`](skills/city2graph/references/morphology.md) | Street networks, buildings, the space around them, and urban form |
| [`references/transportation.md`](skills/city2graph/references/transportation.md) | GTFS, feeds generated from OpenStreetMap or your own tables, walk-plus-transit travel, proposed lines, and GBFS |
| [`references/mobility.md`](skills/city2graph/references/mobility.md) | Commuting, migration, and other origin-destination flows |
| [`references/proximity.md`](skills/city2graph/references/proximity.md) | Shared borders, proximity graphs, and links between layers |
| [`references/metapath.md`](skills/city2graph/references/metapath.md) | Indirect links across layers |
| [`references/graph.md`](skills/city2graph/references/graph.md) | PyTorch Geometric conversion, model training, and mapping predictions |
| [`references/utils.md`](skills/city2graph/references/utils.md) | Distances, travel times, catchments, centrality, closures, NetworkX and rustworkx conversion, and maps |
| [`city2graph.zip`](skills/city2graph.zip) | Downloadable archive containing the full `city2graph/` skill folder |

## FAQ

<!-- faq -->
