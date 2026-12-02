"""Validation and offline workflow smoke tests for the bundled City2Graph agent skill."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pytest
import rustworkx as rx
import yaml
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.geometry import box

import city2graph as c2g

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "skills" / "city2graph"
SKILL_MD = SKILL_DIR / "SKILL.md"
ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {"name", "description", "license", "compatibility", "allowed-tools", "metadata"}
)
ALLOWED_SUBDIRS = frozenset({"references", "scripts", "assets"})
NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
NUMERIC_VERSION_PATTERN = re.compile(r"^\d+(?:\.\d+){1,2}$")
LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
API_CALL_PATTERN = re.compile(r"\bc2g\.([a-zA-Z_][a-zA-Z0-9_]*)")
DISALLOWED_EXTERNAL_PACKAGES = re.compile(
    r"\b(?:osmnx|r5py|opentripplanner|pgrouting|momepy|libpysal|pysal|pandana|valhalla)\b",
    flags=re.IGNORECASE,
)
PERSONAL_PATH_PATTERN = re.compile(r"/(?:mnt/[a-z]/Users|home|Users)/(?!<|\$|\{)([A-Za-z0-9._-]+)/")

pytestmark = pytest.mark.skipif(
    not SKILL_MD.is_file(),
    reason="Bundled skills/ directory is absent outside a repository checkout",
)


def _split_frontmatter(text: str) -> tuple[str, dict[str, Any], str]:
    """Return raw YAML frontmatter text, parsed mapping, and markdown body."""
    lines = text.splitlines()
    assert lines, "SKILL.md must not be empty"
    assert lines[0].strip() == "---", "SKILL.md must start with a YAML frontmatter delimiter"
    try:
        end_idx = lines.index("---", 1)
    except ValueError as exc:
        msg = "SKILL.md frontmatter is missing a closing '---' delimiter"
        raise AssertionError(msg) from exc

    raw_yaml = "\n".join(lines[1:end_idx])
    parsed = yaml.safe_load(raw_yaml)
    assert isinstance(parsed, dict), "SKILL.md frontmatter must parse to a YAML mapping"
    body = "\n".join(lines[end_idx + 1 :])
    return raw_yaml, parsed, body


class TestAgentSkillSpec:
    """Verify Agent Skills specification compliance and API alignment."""

    def test_frontmatter_and_layout(self) -> None:
        """SKILL.md conforms to the Agent Skills spec and portable metadata rules."""
        text = SKILL_MD.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) < 500, f"SKILL.md should stay under 500 lines (got {len(lines)})"

        raw_yaml, meta, body = _split_frontmatter(text)
        assert set(meta).issubset(ALLOWED_TOP_LEVEL_KEYS)

        name = meta.get("name")
        assert isinstance(name, str)
        assert name == SKILL_DIR.name
        assert 1 <= len(name) <= 64
        assert NAME_PATTERN.fullmatch(name)

        description = meta.get("description")
        assert isinstance(description, str)
        assert 1 <= len(description.strip()) <= 1024

        compatibility = meta.get("compatibility")
        if compatibility is not None:
            assert isinstance(compatibility, str)
            assert 1 <= len(compatibility.strip()) <= 500

        assert not re.search(r"^metadata:\s*\{", raw_yaml, flags=re.MULTILINE), (
            "metadata must be a YAML block mapping, not an inline flow mapping"
        )
        nested = meta.get("metadata")
        assert isinstance(nested, dict)
        assert isinstance(nested.get("version"), str)
        assert NUMERIC_VERSION_PATTERN.fullmatch(nested["version"])
        assert isinstance(nested.get("skill-author"), str)
        assert nested["skill-author"].strip()
        assert all(isinstance(k, str) and isinstance(v, str) for k, v in nested.items())

        for child in SKILL_DIR.iterdir():
            if child.is_dir():
                assert child.name in ALLOWED_SUBDIRS

        rel_links = [
            target
            for target in LINK_PATTERN.findall(body)
            if not target.startswith(("http://", "https://", "#"))
        ]
        assert rel_links, "SKILL.md should link to at least one bundled reference document"
        for target in rel_links:
            resolved = (SKILL_DIR / target).resolve()
            assert resolved.is_file(), f"Broken relative link in SKILL.md: {target}"
            assert resolved.parent.parent == SKILL_DIR.resolve(), (
                f"Reference link must stay one level deep: {target}"
            )

    def test_all_documented_api_symbols_exist(self) -> None:
        """Every c2g.<symbol> referenced across SKILL.md and references exists in city2graph."""
        markdown_files = [SKILL_MD, *sorted((SKILL_DIR / "references").glob("*.md"))]
        discovered: set[str] = set()
        for md_path in markdown_files:
            content = md_path.read_text(encoding="utf-8")
            discovered.update(API_CALL_PATTERN.findall(content))

        assert discovered, "Expected c2g.* API references in skill documentation"
        missing = sorted(symbol for symbol in discovered if not hasattr(c2g, symbol))
        assert not missing, f"Documented symbols missing from city2graph: {missing}"

    def test_no_direct_mentions_of_external_competing_packages(self) -> None:
        """Skill prose focuses on City2Graph's own strengths without naming competing tools."""
        markdown_files = [SKILL_MD, *sorted((SKILL_DIR / "references").glob("*.md"))]
        violations: list[str] = []
        for md_path in markdown_files:
            content = md_path.read_text(encoding="utf-8")
            matches = sorted({m.group(0) for m in DISALLOWED_EXTERNAL_PACKAGES.finditer(content)})
            if matches:
                violations.append(f"{md_path.name}: {matches}")
        assert not violations, f"Unexpected external package mentions: {violations}"

    def test_no_leaked_personal_paths(self) -> None:
        """Skill documents contain no hardcoded local filesystem paths."""
        markdown_files = [SKILL_MD, *sorted((SKILL_DIR / "references").glob("*.md"))]
        leaks = [
            f"{md_path.name}: {match.group(0)}"
            for md_path in markdown_files
            for match in PERSONAL_PATH_PATTERN.finditer(md_path.read_text(encoding="utf-8"))
        ]
        assert not leaks, f"Hardcoded local paths found: {leaks}"


class TestSkillWorkflowSmoke:
    """Offline smoke tests covering the non-GNN and optional PyG workflows in SKILL.md."""

    def test_synthetic_gtfs_and_od_flows(self) -> None:
        """Synthetic GTFS creation, summary inspection, transit graph, and OD mobility work."""
        routes = pd.DataFrame([{"route_id": "R1", "route_short_name": "R1", "route_type": 3}])
        stops = gpd.GeoDataFrame(
            {"stop_id": ["A", "B", "C"], "stop_name": ["West", "Central", "East"]},
            geometry=[Point(-2.99, 53.40), Point(-2.98, 53.40), Point(-2.97, 53.40)],
            crs=4326,
        )
        patterns = gpd.GeoDataFrame(
            {"pattern_id": ["local"], "route_id": ["R1"], "direction_id": [0]},
            geometry=[LineString([(-2.99, 53.40), (-2.98, 53.40), (-2.97, 53.40)])],
            crs=4326,
        )
        stop_sequences = pd.DataFrame(
            {
                "pattern_id": ["local"] * 3,
                "stop_sequence": [0, 1, 2],
                "stop_id": ["A", "B", "C"],
            }
        )
        with pytest.warns(c2g.GTFSGenerationWarning):
            con = c2g.create_gtfs(
                {
                    "routes": routes,
                    "stops": stops,
                    "patterns": patterns,
                    "stop_sequences": stop_sequences,
                },
                service_date="20261104",
                start_time="07:00:00",
                end_time="09:00:00",
                headway_secs=600,
            )
        report = c2g.get_gtfs_summary(con)
        assert int(report["summary"].iloc[0]["pattern_count"]) == 1

        rail_nodes, rail_edges = c2g.travel_summary_graph(con, directed=True)
        assert "travel_time_sec" in rail_edges.columns
        assert len(rail_nodes) == 3
        assert len(rail_edges) == 2

        zones = gpd.GeoDataFrame(
            {"zone_id": ["Z0", "Z1"]},
            geometry=[box(0, 0, 100, 100), box(100, 0, 200, 100)],
            crs="EPSG:27700",
        )
        od_df = pd.DataFrame({"origin": ["Z0"], "destination": ["Z1"], "flow": [12.0]})
        flow_nodes, flow_edges = c2g.od_matrix_to_graph(
            od_df,
            zones,
            zone_id_col="zone_id",
            source_col="origin",
            target_col="destination",
            weight_cols=["flow"],
            directed=True,
        )
        assert len(flow_nodes) == 2
        assert len(flow_edges) == 1

    def test_directed_roads_proximity_costs_isochrone_and_backends(self) -> None:
        """Directed roads, network-distance proximity, OD costs, isochrones, and rustworkx work."""
        segments = gpd.GeoDataFrame(
            {
                "oneway": ["both", "both", "both", "both"],
                "max_speed_kph": [36.0, 36.0, 36.0, 36.0],
            },
            geometry=[
                LineString([(0, 0), (100, 0)]),
                LineString([(100, 0), (100, 100)]),
                LineString([(100, 100), (0, 100)]),
                LineString([(0, 100), (0, 0)]),
            ],
            crs="EPSG:27700",
        )
        nodes, edges = c2g.segments_to_graph(segments, directed=True, oneway_col="oneway")
        edges["travel_time_sec"] = edges.geometry.length / (edges["max_speed_kph"] / 3.6)
        nodes, edges = c2g.remove_isolated_components(
            (nodes, edges), directed=True, connectivity="strong"
        )
        assert isinstance(nodes, gpd.GeoDataFrame)
        assert len(nodes) == 4
        assert len(edges) == 8

        pois = gpd.GeoDataFrame(
            {"kind": ["cafe", "shop", "park"]},
            geometry=[Point(5, 5), Point(95, 5), Point(95, 95)],
            crs="EPSG:27700",
        )
        _, poi_edges = c2g.knn_graph(pois, k=1, distance_metric="network", network_gdf=edges)
        assert len(poi_edges) > 0

        od_costs = c2g.network_costs(
            origins=pois,
            destinations=pois,
            graph=(nodes, edges),
            weight="travel_time_sec",
            directed=True,
            connect_to="edge",
            threshold=60.0,
        )
        assert not od_costs.empty
        open_edges = edges.iloc[:-1]
        disrupted_costs = c2g.network_costs(
            origins=pois,
            destinations=pois,
            graph=(nodes, open_edges),
            weight="travel_time_sec",
            directed=True,
            connect_to="edge",
            threshold=60.0,
        )
        assert not disrupted_costs.empty
        cost_matrix = c2g.network_cost_matrix(
            origins=pois,
            destinations=pois,
            graph=(nodes, edges),
            weight="travel_time_sec",
            directed=True,
        )
        assert cost_matrix.shape == (3, 3)

        dual_nodes, dual_edges = c2g.dual_graph((nodes, edges))
        assert len(dual_nodes) == len(edges)
        assert len(dual_edges) > 0

        node_layers = {"amenity": pois, "segment": dual_nodes}
        edge_layers: dict[tuple[str, str, str], gpd.GeoDataFrame] = {
            ("segment", "connects_to", "segment"): dual_edges
        }
        _, bridged = c2g.bridge_nodes(
            nodes_dict=node_layers,
            proximity_method="knn",
            source_node_types=["amenity"],
            target_node_types=["segment"],
            k=1,
        )
        edge_layers.update(bridged)
        mp_nodes, mp_edges = c2g.add_metapaths(
            nodes=node_layers,
            edges=edge_layers,
            sequence=[
                ("amenity", "is_nearby", "segment"),
                ("segment", "connects_to", "segment"),
                ("segment", "is_nearby", "amenity"),
            ],
            new_relation_name="is_2_hop_nearby",
        )
        assert "amenity" in mp_nodes
        assert ("amenity", "is_2_hop_nearby", "amenity") in mp_edges

        iso = c2g.create_isochrone(
            nodes=nodes,
            edges=edges,
            center_point=Point(0, 0),
            threshold=[15.0, 25.0],
            edge_attr="travel_time_sec",
            method="buffer",
            buffer_distance=10.0,
            fill_holes=True,
        )
        assert len(iso) == 2

        g_nx = c2g.gdf_to_nx(nodes, edges, directed=True)
        g_rx = c2g.nx_to_rx(g_nx)
        bc_rx = rx.betweenness_centrality(g_rx)
        for rx_idx, score in bc_rx.items():
            g_rx[rx_idx]["betweenness"] = score
        nodes_back, _ = c2g.nx_to_gdf(c2g.rx_to_nx(g_rx))
        assert isinstance(nodes_back, gpd.GeoDataFrame)
        assert "betweenness" in nodes_back.columns

        if c2g.is_torch_available():
            nodes_feat = nodes_back.assign(feat=1.0)
            pyg_data = c2g.gdf_to_pyg(
                nodes_feat,
                edges,
                node_feature_cols=["feat"],
                directed=True,
                keep_geom=True,
            )
            roundtrip_nodes, _ = c2g.pyg_to_gdf(pyg_data, keep_geom=True)
            assert isinstance(roundtrip_nodes, gpd.GeoDataFrame)
            assert len(roundtrip_nodes) == len(nodes_feat)
