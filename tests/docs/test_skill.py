"""Validation and executable examples for the bundled City2Graph agent skill."""

from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import LineString
from shapely.geometry import MultiLineString
from shapely.geometry import Point
from shapely.geometry import box

import city2graph as c2g

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "skills" / "city2graph"
SKILL_MD = SKILL_DIR / "SKILL.md"
MARKDOWN_FILES = [SKILL_MD, *sorted((SKILL_DIR / "references").glob("*.md"))]
PYTHON_BLOCK_PATTERN = re.compile(
    r"^(?P<marker><!-- requires-network -->\n)?```python\n(?P<code>.*?)^```$",
    flags=re.MULTILINE | re.DOTALL,
)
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


def _python_blocks(path: Path) -> list[tuple[str, bool]]:
    """Return each Python example with whether it runs without network access."""
    text = path.read_text(encoding="utf-8")
    return [
        (match["code"], match["marker"] is None) for match in PYTHON_BLOCK_PATTERN.finditer(text)
    ]


def _write_inputs(folder: Path) -> None:
    """Write the small local files that the skill examples read."""
    x0, y0 = 334_000.0, 390_000.0
    crs = 27700
    rng = np.random.default_rng(0)

    lines = [
        LineString([(x0 + 100 * i, y0 + 100 * j), (x0 + 100 * (i + 1), y0 + 100 * j)])
        for j in range(5)
        for i in range(4)
    ] + [
        LineString([(x0 + 100 * i, y0 + 100 * j), (x0 + 100 * i, y0 + 100 * (j + 1))])
        for i in range(5)
        for j in range(4)
    ]
    roads = gpd.GeoDataFrame(
        {
            "street_id": range(len(lines)),
            "name": [f"Street {i // 4}" for i in range(len(lines))],
            "oneway": ["forward" if i in {1, 2} else "both" for i in range(len(lines))],
            "speed_kph": [np.nan if i % 7 == 0 else 30.0 for i in range(len(lines))],
            "is_bridge": [i == 9 for i in range(len(lines))],
        },
        geometry=lines,
        crs=crs,
    )
    roads.to_file(folder / "roads.gpkg")

    plots = [
        box(x0 + 50 * i + 3, y0 + 50 * j + 3, x0 + 50 * i + 47, y0 + 50 * j + 47)
        for j in range(8)
        for i in range(8)
    ]
    buildings = gpd.GeoDataFrame(
        {"building_id": range(len(plots))}, geometry=[p.buffer(-8) for p in plots], crs=crs
    )
    buildings.to_file(folder / "buildings.gpkg")
    homes = buildings.iloc[::3].rename(columns={"building_id": "home_id"})
    homes.to_file(folder / "homes.gpkg")

    cells = [
        box(x0 + 50 * i, y0 + 50 * j, x0 + 50 * (i + 1), y0 + 50 * (j + 1))
        for j in range(8)
        for i in range(8)
    ]
    price = 1000 + 10 * np.arange(64.0) + rng.normal(0, 20, 64)
    price[rng.random(64) < 0.3] = np.nan
    gpd.GeoDataFrame(
        {
            "parcel_id": [f"P{i:02d}" for i in range(64)],
            "land_use": np.where(np.arange(64) % 3 == 0, "commercial", "residential"),
            "land_price": price,
        },
        geometry=cells,
        crs=crs,
    ).to_file(folder / "parcels.gpkg")

    xy = rng.uniform(10, 390, (12, 2))
    gpd.GeoDataFrame(
        {
            "name": [f"Place {i}" for i in range(12)],
            "category": ["clinic", "restaurant", "school"] * 4,
        },
        geometry=gpd.points_from_xy(x0 + xy[:, 0], y0 + xy[:, 1]),
        crs=crs,
    ).to_file(folder / "facilities.gpkg")

    zone_ids = ["A", "B", "C", "D"]
    gpd.GeoDataFrame(
        {"zone_id": zone_ids},
        geometry=[
            box(x0 + 200 * i, y0 + 200 * j, x0 + 200 * (i + 1), y0 + 200 * (j + 1))
            for j in range(2)
            for i in range(2)
        ],
        crs=crs,
    ).to_file(folder / "zones.gpkg")
    pd.DataFrame(
        [(o, d, 10 * (i + 1) + j) for i, o in enumerate(zone_ids) for j, d in enumerate(zone_ids)]
        + [("outside", "A", 5)],
        columns=["origin", "destination", "flow"],
    ).to_csv(folder / "od.csv", index=False)

    _write_transport_inputs(folder, x0, y0, crs)


def _write_transport_inputs(folder: Path, x0: float, y0: float, crs: int) -> None:
    """Write a two-line GTFS feed, the stops of a proposed line, and a GBFS folder."""
    stops = gpd.GeoDataFrame(
        {"stop_id": list("ABCD"), "stop_name": ["West", "Centre", "East", "North"]},
        geometry=gpd.points_from_xy(
            [x0, x0 + 200, x0 + 400, x0 + 200], [y0 + 50, y0 + 50, y0 + 50, y0 + 380]
        ),
        crs=crs,
    ).to_crs(4326)
    con = c2g.create_gtfs(
        {
            "routes": pd.DataFrame(
                {"route_id": ["R1", "R2"], "route_short_name": ["1", "2"], "route_type": [3, 3]}
            ),
            "stops": stops,
            "patterns": pd.DataFrame(
                {
                    "pattern_id": ["out", "back", "north", "south"],
                    "route_id": ["R1", "R1", "R2", "R2"],
                    "direction_id": [0, 1, 0, 1],
                }
            ),
            "stop_sequences": pd.DataFrame(
                [
                    (pattern, stop_id, position)
                    for pattern, stop_ids in [
                        ("out", "ABC"),
                        ("back", "CBA"),
                        ("north", "BD"),
                        ("south", "DB"),
                    ]
                    for position, stop_id in enumerate(stop_ids)
                ],
                columns=["pattern_id", "stop_id", "stop_sequence"],
            ),
        },
        services=pd.DataFrame(
            {"pattern_id": ["out", "back", "north", "south"], "service_id": "weekdays"}
        ),
        calendar=pd.DataFrame(
            [
                {
                    "service_id": "weekdays",
                    **dict.fromkeys(("monday", "tuesday", "wednesday", "thursday", "friday"), 1),
                    **dict.fromkeys(("saturday", "sunday"), 0),
                    "start_date": "20261102",
                    "end_date": "20261127",
                }
            ]
        ),
        start_time="06:00:00",
        end_time="22:00:00",
        headway_secs=300,
    )
    c2g.save_gtfs(con, folder / "gtfs.zip")

    gpd.GeoDataFrame(
        {
            "stop_id": ["N1", "N2", "N3"],
            "stop_name": ["South West", "Middle", "North East"],
            "minutes": [0.0, 1.0, 2.5],
        },
        geometry=gpd.points_from_xy([x0, x0 + 200, x0 + 400], [y0, y0 + 200, y0 + 400]),
        crs=crs,
    ).to_file(folder / "proposed_stops.gpkg")

    (folder / "gbfs").mkdir()
    station = {"station_id": "S1", "name": "Dock", "lat": 53.404, "lon": -2.99, "capacity": 10}
    (folder / "gbfs" / "station_information.json").write_text(
        json.dumps({"last_updated": 0, "ttl": 0, "data": {"stations": [station]}}),
        encoding="utf-8",
    )


def _street_chain() -> gpd.GeoDataFrame:
    """Return five 100 m streets in a row, all drawn from west to east."""
    return gpd.GeoDataFrame(
        geometry=[LineString([(100 * i, 0), (100 * (i + 1), 0)]) for i in range(5)], crs=27700
    )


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
        discovered: set[str] = set()
        for md_path in MARKDOWN_FILES:
            content = md_path.read_text(encoding="utf-8")
            discovered.update(API_CALL_PATTERN.findall(content))

        assert discovered, "Expected c2g.* API references in skill documentation"
        missing = sorted(symbol for symbol in discovered if not hasattr(c2g, symbol))
        assert not missing, f"Documented symbols missing from city2graph: {missing}"

    def test_references_mirror_the_library_modules(self) -> None:
        """Each module has one reference that lists and demonstrates all its public functions."""
        modules = {
            path.stem: path.read_text(encoding="utf-8")
            for path in (SKILL_DIR / "references").glob("*.md")
        }
        assert set(modules) == {path.stem for path in (REPO_ROOT / "docs" / "api").glob("*.md")} - {
            "index",
            "gtfs_generation",
        }

        examples = "\n".join(code for path in MARKDOWN_FILES for code, _ in _python_blocks(path))
        missing: list[str] = []
        for name, function in inspect.getmembers(c2g, inspect.isfunction):
            parts = function.__module__.split(".")
            if parts[0] != "city2graph" or name.startswith("_"):
                continue
            module = "transportation" if parts[1] == "gtfs" else parts[1]
            if f"`{name}`" not in modules[module]:
                missing.append(f"{name} in {module}.md")
            if not re.search(rf"\bc2g\.{name}\(", examples):
                missing.append(f"{name} in an example")
        assert not missing, f"Public functions without documentation: {missing}"

    def test_no_direct_mentions_of_external_competing_packages(self) -> None:
        """Skill prose focuses on City2Graph's own strengths without naming competing tools."""
        violations: list[str] = []
        for md_path in MARKDOWN_FILES:
            content = md_path.read_text(encoding="utf-8")
            matches = sorted({m.group(0) for m in DISALLOWED_EXTERNAL_PACKAGES.finditer(content)})
            if matches:
                violations.append(f"{md_path.name}: {matches}")
        assert not violations, f"Unexpected external package mentions: {violations}"

    def test_no_leaked_personal_paths(self) -> None:
        """Skill documents contain no hardcoded local filesystem paths."""
        leaks = [
            f"{md_path.name}: {match.group(0)}"
            for md_path in MARKDOWN_FILES
            for match in PERSONAL_PATH_PATTERN.finditer(md_path.read_text(encoding="utf-8"))
        ]
        assert not leaks, f"Hardcoded local paths found: {leaks}"


class TestSkillExamples:
    """Run the Markdown examples so that the documented code cannot drift from the library."""

    @pytest.mark.parametrize("path", MARKDOWN_FILES, ids=lambda path: path.name)
    def test_examples_run_in_order(
        self, path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Offline examples in each file run top to bottom against small local inputs."""
        blocks = [code for code, offline in _python_blocks(path) if offline]
        if not blocks:
            pytest.skip("No offline examples in this file")
        if any("torch" in code for code in blocks) and not c2g.is_torch_available():
            blocks = [code for code in blocks if "torch" not in code]
        if any("matplotlib" in code for code in blocks):
            pytest.importorskip("matplotlib").use("Agg")
        _write_inputs(tmp_path)
        inputs = set(tmp_path.glob("*.gpkg"))
        monkeypatch.chdir(tmp_path)

        namespace: dict[str, Any] = {"__name__": "__skill_example__"}
        for number, code in enumerate(blocks, start=1):
            compiled = compile(code, f"{path.name}#block{number}", "exec")
            exec(compiled, namespace)  # noqa: S102

        # Plausible code can still write empty layers, infinite ratios, or only zeros
        written = set(tmp_path.glob("*.gpkg")) - inputs
        for file in sorted(written):
            for layer in gpd.list_layers(file)["name"]:
                table = gpd.read_file(file, layer=layer)
                assert len(table) > 0, f"{path.name} wrote an empty layer {file.name}:{layer}"
                numbers = table.select_dtypes("number").to_numpy(dtype=float)
                assert not np.isinf(numbers).any(), f"{path.name} wrote infinite values"

        if path.name == "morphology.md":
            cells = gpd.read_file("urban_form.gpkg", layer="cells")
            assert (cells["cell_m2"] > 0).all()
            assert cells["built_m2"].sum() == pytest.approx(namespace["footprints"].area.sum())
            assert namespace["by_street"]["coverage"].between(0, 1).all()
        if path.name == "transportation.md":
            drawn, costed = namespace["with_transit"], namespace["regional"]
            shared = drawn.intersection(costed).area / drawn.union(costed).area
            assert (shared > 0.95).all()

    @pytest.mark.parametrize("path", MARKDOWN_FILES, ids=lambda path: path.name)
    def test_call_arguments_match_signatures(self, path: Path) -> None:
        """Every example, including those that download data, uses real parameter names."""
        problems: list[str] = []
        for code, _ in _python_blocks(path):
            for call in ast.walk(ast.parse(code)):
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "c2g"
                ):
                    continue
                parameters = inspect.signature(getattr(c2g, call.func.attr)).parameters
                if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
                    continue
                problems.extend(
                    f"{call.func.attr}({keyword.arg}=)"
                    for keyword in call.keywords
                    if keyword.arg is not None and keyword.arg not in parameters
                )
        assert not problems, f"Unknown parameters in {path.name}: {problems}"

    def test_direction_warning_holds(self) -> None:
        """Streets are one-way by default, and only a directed graph keeps that in isochrones."""
        streets = _street_chain()
        default_nodes, default_edges = c2g.segments_to_graph(streets)
        two_way_nodes, two_way_edges = c2g.segments_to_graph(streets, directed=False)
        ends = two_way_nodes.geometry.iloc[[-1]], two_way_nodes.geometry.iloc[[0]]
        origin, destination = (gpd.GeoDataFrame(geometry=end) for end in ends)

        assert c2g.network_costs(
            origin, destination, graph=(default_nodes, default_edges), directed=True
        ).empty
        cost = c2g.network_costs(origin, destination, graph=(two_way_nodes, two_way_edges))["cost"]
        assert cost.item() == pytest.approx(500)

        options: dict[str, Any] = {
            "center_point": Point(200, 0),
            "threshold": 200,
            "edge_attr": "travel_sec",
            "method": "buffer",
            "buffer_distance": 1,
        }
        edges = default_edges.assign(travel_sec=default_edges.length)
        graph = c2g.gdf_to_nx(default_nodes, edges, directed=True, multigraph=True)
        from_tables = c2g.create_isochrone(nodes=default_nodes, edges=edges, **options)
        from_graph = c2g.create_isochrone(graph=graph, **options)
        to_centre = c2g.create_isochrone(graph=graph.reverse(), **options)
        assert from_tables.total_bounds[0] == pytest.approx(-1)
        assert from_graph.total_bounds[0] == pytest.approx(199)
        assert to_centre.total_bounds[2] == pytest.approx(201)

        misspelt = {**options, "edge_attr": "travel_secs"}
        assert c2g.create_isochrone(
            nodes=default_nodes, edges=edges.assign(travel_sec=edges.length * 10), **misspelt
        ).area.item() == pytest.approx(from_tables.area.item())

    def test_geometry_warning_holds(self) -> None:
        """MultiLineStrings and parallel edges are lost unless handled as documented."""
        streets = _street_chain()
        merged = gpd.GeoDataFrame(
            geometry=[MultiLineString(list(streets.geometry[:2])), *streets.geometry[2:]],
            crs=streets.crs,
        )
        _, lost = c2g.segments_to_graph(merged, directed=False)
        _, kept = c2g.segments_to_graph(merged.explode(ignore_index=True), directed=False)
        assert (len(lost), len(kept)) == (3, 5)

        parallel = gpd.GeoDataFrame(
            geometry=[
                LineString([(0, 0), (100, 0)]),
                LineString([(0, 0), (50, 40), (100, 0)]),
            ],
            crs=27700,
        )
        nodes, edges = c2g.segments_to_graph(parallel, directed=False)
        assert c2g.gdf_to_nx(nodes, edges).number_of_edges() == 1
        assert c2g.gdf_to_nx(nodes, edges, multigraph=True).number_of_edges() == 2

    def test_feature_warning_holds(self) -> None:
        """Text and boolean columns are skipped, and predictions return only when named."""
        if not c2g.is_torch_available():
            pytest.skip("PyTorch Geometric is not installed")
        nodes, edges = c2g.segments_to_graph(_street_chain(), directed=False)
        nodes = nodes.assign(size=1.5, use="shop", is_open=True)
        data = c2g.gdf_to_pyg(nodes, edges, node_feature_cols=["size", "use", "is_open"])
        assert data.x.shape[1] == 1

        data.predicted = data.x[:, 0] * 2
        unnamed, _ = c2g.pyg_to_gdf(data)
        named, _ = c2g.pyg_to_gdf(data, additional_node_cols=["predicted"])
        assert isinstance(unnamed, gpd.GeoDataFrame)
        assert isinstance(named, gpd.GeoDataFrame)
        assert "predicted" not in unnamed
        assert (named["predicted"] == 3).all()
