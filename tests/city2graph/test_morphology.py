"""Refactored test module for morphology.py with improved maintainability and reduced redundancy."""

import inspect
import logging
import math
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any
from unittest.mock import Mock

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from geopandas.testing import assert_geodataframe_equal
from pyproj import Transformer
from shapely import transform
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.geometry import box

import city2graph.morphology as morph
from city2graph.morphology import _filter_tessellation_by_network_distance
from city2graph.morphology import _segments_within_network_distance
from city2graph.morphology import morphological_graph
from city2graph.morphology import morphological_graphs
from city2graph.morphology import movement_to_movement_graph
from city2graph.morphology import place_to_movement_graph
from city2graph.morphology import place_to_place_graph
from city2graph.morphology import segments_to_graph
from city2graph.utils import create_tessellation
from tests.city2graph import helpers
from tests.city2graph.helpers import assert_as_nx_deprecation
from tests.city2graph.helpers import assert_valid_nx_graph
from tests.city2graph.helpers import make_grid_polygons_gdf

# Option sets for input immutability tests. The ``with_center`` key
# supplies the origin of the synthetic street grid.
IMMUTABILITY_OPTION_SETS: list[dict[str, Any]] = [
    {},
    {
        "with_center": True,
        "distance": 20.0,
        "keep_buildings": True,
        "include_unenclosed_buildings": True,
        "tessellation_fallback": True,
    },
]

# ---------------------------------------------------------------------------
# Module-level monkeypatch stubs.
#
# These replace the production callables that tests patch out. They live at
# module scope (never nested inside a test) and receive any per-test state via
# ``functools.partial`` rather than closures.
# ---------------------------------------------------------------------------


def _every_enclosure(enclosures: gpd.GeoDataFrame, **_: object) -> np.ndarray:
    """Stand in for the choice of blocks within reach by asking for all of them."""
    return np.ones(len(enclosures), dtype=bool)


def _count_cells(
    original: Callable[..., gpd.GeoDataFrame], counts: list[int], *args: object, **kwargs: object
) -> gpd.GeoDataFrame:
    """Record how many cells ``original`` makes."""
    cells = original(*args, **kwargs)
    counts.append(len(cells))
    return cells


@pytest.fixture
def town(sample_crs: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoSeries]:
    """Return buildings, streets and a centre: 12 by 12 blocks with four buildings each."""
    steps = [50 * i for i in range(12)]
    ends = [*steps, 600]
    lines = [LineString([(x, y), (x + 50, y)]) for x in steps for y in ends]
    lines += [LineString([(x, y), (x, y + 50)]) for x in ends for y in steps]
    homes = [
        box(x + dx, y + dy, x + dx + 8 + (x + y) // 50 % 5, y + dy + 9)
        for x in steps
        for y in steps
        for dx in (6, 28)
        for dy in (6, 30)
    ]
    return (
        gpd.GeoDataFrame(geometry=homes, crs=sample_crs),
        gpd.GeoDataFrame(geometry=lines, crs=sample_crs),
        gpd.GeoSeries([Point(103, 101)], crs=sample_crs),
    )


@pytest.fixture
def duplicate_segments_gdf(sample_crs: str) -> gpd.GeoDataFrame:
    """Fixture for duplicate segments test data."""
    return gpd.GeoDataFrame(
        {
            "geometry": [
                LineString([(0, 0), (1, 1)]),
                LineString([(0, 0), (1, 1)]),
            ],  # Duplicates
            "road_type": ["primary", "secondary"],
        },
        crs=sample_crs,
    )


@pytest.fixture
def small_buildings_gdf(sample_crs: str) -> gpd.GeoDataFrame:
    """Four separated buildings, one inside each quadrant of a street block."""
    return gpd.GeoDataFrame(
        {"bldg_id": ["sw", "se", "nw", "ne"]},
        geometry=[
            Polygon([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)])
            for x, y in [(2, 2), (7, 2), (2, 7), (7, 7)]
        ],
        crs=sample_crs,
    )


@pytest.fixture
def small_segments_gdf(sample_crs: str) -> gpd.GeoDataFrame:
    """Build a small street grid split at every junction."""
    lines = [LineString([(x, y), (x + 5, y)]) for y in (0, 5, 10) for x in (0, 5)]
    lines += [LineString([(x, y), (x, y + 5)]) for x in (0, 5, 10) for y in (0, 5)]
    return gpd.GeoDataFrame(
        {"seg_id": range(12), "movement_id": range(12)},
        geometry=lines,
        crs=sample_crs,
    )


@pytest.fixture
def custom_center_point() -> gpd.GeoSeries:
    """Return a custom center point for testing."""
    point = Point(-2.9879004, 53.4062724)
    return gpd.GeoSeries([point], crs="EPSG:4326").to_crs(epsg=27700)


@pytest.fixture
def sample_tessellation_gdf(
    sample_buildings_gdf: gpd.GeoDataFrame, sample_crs: str
) -> gpd.GeoDataFrame:
    """Use the sample building polygons as labelled place cells."""
    return gpd.GeoDataFrame(
        {"place_id": range(len(sample_buildings_gdf)), "enclosure_index": 0},
        geometry=sample_buildings_gdf.geometry.to_list(),
        crs=sample_crs,
    )


@pytest.fixture
def single_building_gdf(sample_buildings_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return a GDF with a single building polygon."""
    return sample_buildings_gdf.iloc[[0]].copy()


@pytest.fixture
def single_segment_gdf(sample_segments_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return a GDF with a single segment line."""
    return sample_segments_gdf.iloc[[0]].copy()


@pytest.fixture
def segments_gdf_alt_geom(sample_segments_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Sample segments GDF with an alternative 'barrier_geometry' column."""
    gdf = sample_segments_gdf.copy()
    if not gdf.empty:
        # Create simple circular buffers around centroids as alternative geometries
        alt_geoms = [pt.buffer(0.2) for pt in gdf.geometry.centroid]
        gdf["barrier_geometry"] = gpd.GeoSeries(alt_geoms, crs=gdf.crs)
    else:
        # Ensure the column exists even if empty, with correct dtype and CRS
        gdf["barrier_geometry"] = gpd.GeoSeries([], dtype="geometry", crs=gdf.crs)
    return gdf


def _fake_sjoin_without_index_right(
    tessellation: gpd.GeoDataFrame,
    _buildings: gpd.GeoDataFrame,
    *,
    how: str,
    predicate: str,
) -> gpd.GeoDataFrame:
    """Stub for ``sjoin`` that returns the tessellation without an ``index_right`` column."""
    assert how == "left"
    assert predicate == "contains"
    return tessellation.copy()


def _single_enclosed_cell_tessellation(
    geometry: gpd.GeoDataFrame,
    primary_barriers: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Return a single enclosed cell over the first input geometry."""
    _ = primary_barriers
    return gpd.GeoDataFrame(
        {"tess_id": ["enclosed"], "enclosure_index": [0]},
        geometry=[geometry.geometry.iloc[0]],
        crs=geometry.crs,
    )


def _enclosed_cell_or_fail_on_fallback(
    geometry: gpd.GeoDataFrame,
    primary_barriers: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Enclosed cell for barrier input; fail if a non-local fallback is requested."""
    if primary_barriers is not None:
        return gpd.GeoDataFrame(
            {"tess_id": ["enclosed"], "enclosure_index": [0]},
            geometry=[geometry.geometry.iloc[0]],
            crs=geometry.crs,
        )
    msg = "fallback should not create a non-local tessellation"
    raise AssertionError(msg)


def _enclosed_or_clip_fallback_tessellation(
    geometry: gpd.GeoDataFrame,
    primary_barriers: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Enclosed cell for barriers; a single large overlapping cell otherwise."""
    if primary_barriers is not None:
        return gpd.GeoDataFrame(
            {"tess_id": ["enclosed"], "enclosure_index": [0]},
            geometry=[geometry.geometry.iloc[0]],
            crs=geometry.crs,
        )
    return gpd.GeoDataFrame(
        {"tess_id": geometry.index.to_list()},
        geometry=[Polygon([(0.75, -1), (5, -1), (5, 2), (0.75, 2)])],
        crs=geometry.crs,
    )


def _unit_square_tessellation(
    geometry: gpd.GeoDataFrame,
    primary_barriers: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Single unit-square tessellation cell."""
    _ = primary_barriers
    return gpd.GeoDataFrame(
        {"tess_id": ["t1"]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
        crs=geometry.crs,
    )


def _two_cell_tessellation(
    cell_ids: list[str],
    cell_geometries: list[Polygon],
    geometry: gpd.GeoDataFrame,
    primary_barriers: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Return a fixed two-cell enclosed tessellation."""
    _ = primary_barriers
    return gpd.GeoDataFrame(
        {"tess_id": cell_ids, "enclosure_index": [0] * len(cell_ids)},
        geometry=cell_geometries,
        crs=geometry.crs,
    )


def _key_recording_tessellation(
    captured: dict[str, object],
    key: str,
    default: object,
    geometry: gpd.GeoDataFrame,
    primary_barriers: gpd.GeoDataFrame | None = None,
    **kwargs: object,
) -> gpd.GeoDataFrame:
    """Record one ``create_tessellation`` kwarg, then return a single cell."""
    _ = primary_barriers
    captured[key] = kwargs.get(key, default)
    return gpd.GeoDataFrame(
        {"tess_id": ["cell"], "enclosure_index": [0]},
        geometry=[geometry.geometry.iloc[0]],
        crs=geometry.crs,
    )


def _raise_no_objects_tessellation(
    geometry: gpd.GeoDataFrame,
    primary_barriers: gpd.GeoDataFrame | None = None,
    **kwargs: object,
) -> gpd.GeoDataFrame:
    """create_tessellation stub raising momepy's empty-concat error."""
    _ = (geometry, primary_barriers, kwargs)
    msg = "No objects to concatenate"
    raise ValueError(msg)


def _empty_tessellation(
    geometry: gpd.GeoDataFrame,
    primary_barriers: gpd.GeoDataFrame | None = None,
    **kwargs: object,
) -> gpd.GeoDataFrame:
    """create_tessellation stub returning an empty enclosed tessellation."""
    _ = (primary_barriers, kwargs)
    return gpd.GeoDataFrame(
        {"tess_id": [], "enclosure_index": []},
        geometry=[],
        crs=geometry.crs,
    )


def _passthrough_adjacent_filter(
    tessellation: gpd.GeoDataFrame,
    _segments: gpd.GeoDataFrame,
    max_distance: float = float("inf"),
) -> gpd.GeoDataFrame:
    """Adjacent-tessellation filter stub that returns the input unchanged."""
    _ = max_distance
    return tessellation


def _return_input_tessellation(
    tessellation: gpd.GeoDataFrame,
    *_args: object,
    **_kwargs: object,
) -> gpd.GeoDataFrame:
    """Network-distance filter stub that returns the tessellation unchanged."""
    return tessellation


def _connect_to_first_edge(
    _graph: nx.Graph,
    _point_node_id: str,
    _point: Point,
    edge_records: list[tuple[Any, Any, LineString, float]],
) -> tuple[tuple[Any, Any, LineString, float], float, float]:
    """Connect a point to the first candidate edge with zero-length legs."""
    return edge_records[0], 0.0, 0.0


def _counting_wrapper(
    state: dict[str, int],
    wrapped: Callable[..., Any],
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    """Count invocations while delegating to the wrapped callable."""
    state["n"] += 1
    return wrapped(*args, **kwargs)


def _field_recording_wrapper(
    seen_fields: list[object],
    wrapped: Callable[..., Any],
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    """Record the ``field`` kwarg while delegating to the wrapped callable."""
    seen_fields.append(kwargs.get("field"))
    return wrapped(*args, **kwargs)


def _assert_output_structure(
    nodes: gpd.GeoDataFrame | dict[str, gpd.GeoDataFrame],
    edges: gpd.GeoDataFrame | dict[tuple[str, str, str], gpd.GeoDataFrame],
    expected_node_types: list[str] | None = None,
) -> None:
    """Validate basic output structure for morphology functions."""
    if expected_node_types:
        # For morphological_graph (returns dict)
        assert isinstance(nodes, dict)
        assert isinstance(edges, dict)
        assert set(nodes) == set(expected_node_types)
        for (source, _relation, target), frame in edges.items():
            assert isinstance(frame, gpd.GeoDataFrame)
            assert frame.crs == nodes[source].crs == nodes[target].crs
            if not frame.empty:
                assert isinstance(frame.index, pd.MultiIndex)
                assert frame.index.get_level_values(0).isin(nodes[source].index).all()
                assert frame.index.get_level_values(1).isin(nodes[target].index).all()
    else:
        # For individual graph functions (returns GeoDataFrames)
        assert isinstance(nodes, gpd.GeoDataFrame)
        assert isinstance(edges, gpd.GeoDataFrame)


def _assert_empty_output(
    nodes: gpd.GeoDataFrame | dict[str, gpd.GeoDataFrame],
    edges: gpd.GeoDataFrame | dict[tuple[str, str, str], gpd.GeoDataFrame],
) -> None:
    """Validate output for empty inputs."""
    if isinstance(nodes, dict):
        # morphological_graph case
        for node_gdf in nodes.values():
            assert node_gdf.empty
        for edge_gdf in edges.values():
            assert edge_gdf.empty
    else:
        # individual function case
        assert isinstance(nodes, gpd.GeoDataFrame)
        assert isinstance(edges, gpd.GeoDataFrame)
        assert nodes.empty
        assert edges.empty


def _assert_edge_columns(edges: gpd.GeoDataFrame, expected_columns: list[str]) -> None:
    """Validate that edges contain expected columns."""
    if not edges.empty:
        for col in expected_columns:
            assert col in edges.columns


class TestMorphologicalGraph:
    """Tests for ``morphological_graph``."""

    def test_basic_functionality(
        self,
        sample_buildings_gdf: gpd.GeoDataFrame,
        sample_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test basic morphological graph creation."""
        nodes, edges = morphological_graph(sample_buildings_gdf, sample_segments_gdf)

        _assert_output_structure(nodes, edges, ["place", "movement"])

        # Validate expected edge types
        expected_edges = [
            ("place", "touched_to", "place"),
            ("movement", "connected_to", "movement"),
            ("place", "faced_to", "movement"),
        ]
        for edge_type in expected_edges:
            assert edge_type in edges

    def test_duplicate_edges_symmetrizes_same_type_edges(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """duplicate_edges=True doubles same-type edges and keeps faced_to as-is."""
        _, base_edges = morphological_graph(small_buildings_gdf, small_segments_gdf)
        _, dup_edges = morphological_graph(
            small_buildings_gdf, small_segments_gdf, duplicate_edges=True
        )

        for edge_type in [
            ("place", "touched_to", "place"),
            ("movement", "connected_to", "movement"),
        ]:
            base = base_edges[edge_type]
            dup = dup_edges[edge_type]
            assert len(dup) == 2 * len(base)
            pairs = set(base.index)
            assert set(dup.index) == pairs | {(v, u) for u, v in pairs}

        faced_to = ("place", "faced_to", "movement")
        assert dup_edges[faced_to].index.tolist() == base_edges[faced_to].index.tolist()

    def test_missing_enclosure_index_warning(
        self,
        sample_buildings_gdf: gpd.GeoDataFrame,
        sample_crs: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test warning when enclosure_index column is missing from tessellation."""
        # Create empty segments to trigger morphological tessellation (without barriers)
        # This will cause tessellation to be created without enclosure_index column
        empty_segments = gpd.GeoDataFrame(geometry=[], crs=sample_crs)

        # Clear any existing log records
        caplog.clear()

        with caplog.at_level(logging.WARNING):
            nodes, edges = morphological_graph(sample_buildings_gdf, empty_segments)

            # Check if warning was issued about missing enclosure_index
            warning_messages = [
                record.message for record in caplog.records if record.levelno == logging.WARNING
            ]
            enclosure_warnings = [
                msg for msg in warning_messages if "enclosure_index" in msg and "not found" in msg
            ]

            # We expect a warning about missing enclosure_index
            assert len(enclosure_warnings) > 0

        _assert_output_structure(nodes, edges, ["place", "movement"])

    def test_keep_buildings_handles_join_without_index_right(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """keep_buildings should still allocate building_geometry when sjoin omits index_right."""
        monkeypatch.setattr("city2graph.morphology.gpd.sjoin", _fake_sjoin_without_index_right)

        nodes, _edges = morphological_graph(
            small_buildings_gdf,
            small_segments_gdf,
            keep_buildings=True,
        )

        assert "building_geometry" in nodes["place"].columns

    def test_include_unenclosed_buildings_is_opt_in(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Buildings missed by enclosed tessellation are only added when requested."""
        buildings = gpd.GeoDataFrame(
            {"building_id": ["inside", "unenclosed"]},
            geometry=[
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(10, 0), (11, 0), (11, 1), (10, 1)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(-1, -1), (2, -1)])],
            crs=sample_crs,
        )

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _enclosed_cell_or_fail_on_fallback,
        )
        monkeypatch.setattr(
            "city2graph.morphology._filter_adjacent_tessellation",
            _passthrough_adjacent_filter,
        )

        default_nodes, _ = morphological_graph(buildings, segments, keep_buildings=True)
        opt_in_nodes, _ = morphological_graph(
            buildings,
            segments,
            keep_buildings=True,
            include_unenclosed_buildings=True,
        )

        assert default_nodes["place"]["building_id"].tolist() == ["inside"]
        assert set(opt_in_nodes["place"]["building_id"]) == {"inside", "unenclosed"}
        assert "fallback_1" in opt_in_nodes["place"].index

    def test_keep_buildings_with_fallback_and_multi_building_cell(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Fallback cells coexist with cells containing several buildings."""
        buildings = gpd.GeoDataFrame(
            {"building_id": ["outer", "nested", "unenclosed"]},
            geometry=[
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]),
                Polygon([(10, 0), (11, 0), (11, 1), (10, 1)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(-1, -1), (2, -1)])],
            crs=sample_crs,
        )

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _enclosed_cell_or_fail_on_fallback,
        )
        monkeypatch.setattr(
            "city2graph.morphology._filter_adjacent_tessellation",
            _passthrough_adjacent_filter,
        )

        nodes, _ = morphological_graph(
            buildings,
            segments,
            keep_buildings=True,
            include_unenclosed_buildings=True,
        )

        place_ids = list(nodes["place"].index)
        # The enclosed cell holds both overlapping buildings; the fallback cell
        # for the unenclosed building is matched exactly once to its source.
        assert place_ids.count("fallback_2") == 1
        assert place_ids.count("enclosed") == 2

    def test_morphological_graph_passes_tessellation_limit(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Custom enclosure limits should propagate to tessellation creation."""
        custom_limit = Polygon([(-10, -10), (10, -10), (10, 10), (-10, 10)])
        buildings = gpd.GeoDataFrame(
            geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(-1, 0), (2, 0)])],
            crs=sample_crs,
        )
        captured: dict[str, object] = {}

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            partial(_key_recording_tessellation, captured, "limit", None),
        )

        morphological_graph(buildings, segments, limit=custom_limit)

        assert captured["limit"] is custom_limit

    def test_keep_buildings_excludes_distance_filtered_buildings_from_fallback_cells(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Large fallback cells must not reattach buildings filtered out by distance."""
        buildings = gpd.GeoDataFrame(
            {"building_id": ["enclosed", "near_missing", "far_outside"]},
            geometry=[
                Polygon([(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)]),
                Polygon([(1, 0), (1.5, 0), (1.5, 0.5), (1, 0.5)]),
                Polygon([(4, 0), (4.5, 0), (4.5, 0.5), (4, 0.5)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (5, 0)])],
            crs=sample_crs,
        )

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _enclosed_or_clip_fallback_tessellation,
        )
        monkeypatch.setattr(
            "city2graph.morphology._filter_adjacent_tessellation",
            _passthrough_adjacent_filter,
        )
        monkeypatch.setattr(
            "city2graph.morphology._filter_tessellation_by_network_distance",
            _return_input_tessellation,
        )

        nodes, _ = morphological_graph(
            buildings,
            segments,
            center_point=Point(0, 0),
            distance=2.0,
            keep_buildings=True,
            include_unenclosed_buildings=True,
        )

        attached_ids = set(nodes["place"]["building_id"].dropna())
        assert attached_ids == {"enclosed", "near_missing"}
        assert "fallback_1" in nodes["place"].index

    def test_network_distance_filter_does_not_use_centroid_shortcuts(
        self,
        sample_crs: str,
    ) -> None:
        """Place cells should not make distant cells reachable through centroid-to-centroid edges."""
        buildings = gpd.GeoDataFrame(
            {"building_id": ["near", "far"]},
            geometry=[
                Polygon([(0.9, -0.1), (1.1, -0.1), (1.1, 0.1), (0.9, 0.1)]),
                Polygon([(2.9, -0.1), (3.1, -0.1), (3.1, 0.1), (2.9, 0.1)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (1, 0)])],
            crs=sample_crs,
        )

        # The "far" centroid at (3, 0) projects onto the segment endpoint (1, 0)
        # with a 2.0 access leg; an ``extent_buffer`` below that access distance
        # excludes it, while "near" sits on the segment (zero access).
        nodes, _ = morphological_graph(
            buildings,
            segments,
            center_point=Point(0, 0),
            distance=2.2,
            extent_buffer=1.0,
            keep_buildings=True,
            include_unenclosed_buildings=True,
            tessellation_fallback=True,
        )

        assert nodes["place"]["building_id"].tolist() == ["near"]

    @pytest.mark.parametrize(
        ("center_y", "budget", "expected_ids", "expected_segments"),
        [
            pytest.param(0, 12, {"near_midpoint"}, 1, id="source-edge-interior"),
            pytest.param(3, 2, set(), 0, id="access-exceeds-budget"),
            pytest.param(3, 3, set(), 1, id="access-equals-budget"),
            pytest.param(3, 14, {"near_midpoint"}, 1, id="access-plus-along-edge"),
        ],
    )
    def test_mid_segment_origin_retains_reachable_streets_and_buildings(
        self,
        sample_crs: str,
        center_y: float,
        budget: float,
        expected_ids: set[str],
        expected_segments: int,
    ) -> None:
        """Reachable portions of the source street survive an endpoint-only cutoff."""
        buildings = gpd.GeoDataFrame(
            {"building_id": ["near_midpoint", "too_far"]},
            geometry=[
                Polygon([(59, 0), (61, 0), (61, 2), (59, 2)]),
                Polygon([(89, 0), (91, 0), (91, 2), (89, 2)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (100, 0)])], crs=sample_crs)
        original = buildings.copy(deep=True)
        nodes, edges = morphological_graph(
            buildings,
            segments,
            center_point=Point(50, center_y),
            distance=budget,
            keep_buildings=True,
            include_unenclosed_buildings=True,
            tessellation_fallback=True,
        )
        if expected_ids:
            assert set(nodes["place"]["building_id"].dropna()) == expected_ids
        else:
            assert nodes["place"].empty
        assert len(nodes["movement"]) == expected_segments
        assert len(edges[("place", "faced_to", "movement")]) == len(expected_ids)
        assert_geodataframe_equal(buildings, original)

    def test_unenclosed_fallback_uses_projected_network_distance(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Fallback cells should include unenclosed buildings reachable along segment middles."""
        buildings = gpd.GeoDataFrame(
            {"building_id": ["enclosed", "near_missing", "far_missing"]},
            geometry=[
                Polygon([(49, 0), (51, 0), (51, 2), (49, 2)]),
                Polygon([(59, 0), (61, 0), (61, 2), (59, 2)]),
                Polygon([(89, 0), (91, 0), (91, 2), (89, 2)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (100, 0)])],
            crs=sample_crs,
        )

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _single_enclosed_cell_tessellation,
        )

        nodes, _ = morphological_graph(
            buildings,
            segments,
            center_point=Point(50, 0),
            distance=12.0,
            clipping_buffer=100.0,
            extent_buffer=100.0,
            keep_buildings=True,
            include_unenclosed_buildings=True,
        )

        assert set(nodes["place"]["building_id"].dropna()) == {"enclosed", "near_missing"}
        assert "fallback_1" in nodes["place"].index

    def test_distance_filter_handles_missing_center_node(
        self,
        sample_buildings_gdf: gpd.GeoDataFrame,
        sample_segments_gdf: gpd.GeoDataFrame,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Distance filtering should degrade to an empty place layer if the center node is absent."""
        center_point = gpd.GeoSeries([Point(0.5, 0.5)], crs=sample_crs)

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _unit_square_tessellation,
        )
        monkeypatch.setattr(
            "city2graph.morphology._filter_adjacent_tessellation",
            _passthrough_adjacent_filter,
        )
        monkeypatch.setattr(
            "city2graph.morphology._connect_point_to_nearest_edge",
            _connect_to_first_edge,
        )

        nodes, _edges = morphological_graph(
            sample_buildings_gdf,
            sample_segments_gdf,
            center_point=center_point,
            distance=10.0,
        )

        assert nodes["place"].empty

    def test_segments_use_same_reachability_field_as_cells(
        self,
        sample_crs: str,
    ) -> None:
        """Retain standalone field construction and unbounded access compatibility.

        The public pipeline always supplies a precomputed field, so its tests
        cannot exercise these legacy defaults.
        """
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (50, 0)]), LineString([(50, 0), (100, 0)])],
            crs=sample_crs,
        )
        tessellation = gpd.GeoDataFrame(
            {"place_id": ["near", "far"]},
            geometry=[
                Polygon([(9, -1), (11, -1), (11, 1), (9, 1)]),
                Polygon([(69, -1), (71, -1), (71, 1), (69, 1)]),
            ],
            crs=sample_crs,
        )

        kept_segments = _segments_within_network_distance(segments, Point(0, 0), 20.0)
        kept_cells = _filter_tessellation_by_network_distance(
            tessellation,
            segments,
            Point(0, 0),
            20.0,
        )

        # The near segment (reachable from x=0) is kept; the far one (min endpoint
        # cost 50) is dropped. The near cell (cost ~10) is kept while the far cell
        # (cost ~70) is dropped, all from the single reachability metric.
        assert len(kept_segments) == 1
        assert list(kept_cells["place_id"]) == ["near"]

    def test_morphological_graph_retains_whole_reachable_segments(
        self,
        sample_crs: str,
    ) -> None:
        """Reachable streets remain whole and distant streets and buildings are excluded."""
        segments = gpd.GeoDataFrame(
            {"movement_id": ["straddle", "beyond"]},
            geometry=[LineString([(0, 0), (50, 0)]), LineString([(50, 0), (100, 0)])],
            crs=sample_crs,
        ).set_index("movement_id")
        buildings = gpd.GeoDataFrame(
            {"building_id": ["near", "far"]},
            geometry=[
                Polygon([(9, -1), (11, -1), (11, 1), (9, 1)]),
                Polygon([(69, -1), (71, -1), (71, 1), (69, 1)]),
            ],
            crs=sample_crs,
        )
        original = segments.copy(deep=True)
        nodes, _ = morphological_graph(
            buildings,
            segments,
            center_point=Point(0, 0),
            distance=20.0,
            clipping_buffer=100.0,
            keep_buildings=True,
            keep_segments=True,
            include_unenclosed_buildings=True,
            tessellation_fallback=True,
        )

        assert list(nodes["movement"].index) == ["straddle"]
        assert nodes["movement"]["segment_geometry"].iloc[0].equals(segments.geometry.iloc[0])
        assert nodes["movement"].geometry.iloc[0].equals(Point(25, 0))
        assert nodes["place"]["building_id"].tolist() == ["near"]
        assert_geodataframe_equal(segments, original)

    def test_morphological_graph_has_no_isolated_place_nodes(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reachability-budgeted output never contains a place cell without a faced_to edge."""
        near = Polygon([(4, -1), (6, -1), (6, 0), (4, 0)])
        isolated = Polygon([(4, 29), (6, 29), (6, 31), (4, 31)])
        buildings = gpd.GeoDataFrame(geometry=[near, isolated], crs=sample_crs)
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (20, 0)])],
            crs=sample_crs,
        )

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            partial(_two_cell_tessellation, ["near", "isolated"], [near, isolated]),
        )

        nodes, edges = morphological_graph(
            buildings,
            segments,
            center_point=Point(0, 0),
            distance=50.0,
        )

        faced = edges[("place", "faced_to", "movement")]
        place_ids = set(nodes["place"].index)
        faced_place_ids = set(faced.index.get_level_values(0)) if not faced.empty else set()

        # The "isolated" cell sits 30 m from the street, within the default
        # extent_buffer (100 m), so it receives a nearest movement fallback
        # faced_to edge and is kept rather than pruned.
        assert place_ids == {"near", "isolated"}
        assert place_ids <= faced_place_ids

    def test_extent_buffer_drops_cells_beyond_access_cap(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A cell whose only reachable street is farther than extent_buffer is dropped.

        Reproduces the E01006640 symptom: a cell reachable along the network but
        separated from the only retained street by a long straight-line access
        leg. The old summed budget (network + access) retained it; the two-cap
        rule rejects it because the access distance exceeds ``extent_buffer``.
        """
        near = Polygon([(49, 1), (51, 1), (51, 3), (49, 3)])  # centroid (50, 2), 2 m access
        far = Polygon([(49, 59), (51, 59), (51, 61), (49, 61)])  # centroid (50, 60), 60 m access
        buildings = gpd.GeoDataFrame(geometry=[near, far], crs=sample_crs)
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (100, 0)])],
            crs=sample_crs,
        )

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            partial(_two_cell_tessellation, ["near", "far"], [near, far]),
        )

        # distance budget (150) would admit "far" under a summed network+access
        # cost (50 + 60 = 110); the access cap (50) is what excludes it.
        nodes, edges = morphological_graph(
            buildings,
            segments,
            center_point=Point(0, 0),
            distance=150.0,
            clipping_buffer=200.0,
            extent_buffer=50.0,
        )

        place_ids = set(nodes["place"].index)
        faced = edges[("place", "faced_to", "movement")]
        faced_place_ids = set(faced.index.get_level_values(0)) if not faced.empty else set()

        assert place_ids == {"near"}
        assert "far" not in faced_place_ids

    def test_extent_buffer_validation(
        self,
        sample_buildings_gdf: gpd.GeoDataFrame,
        sample_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """extent_buffer must be non-negative and not exceed clipping_buffer."""
        sig = inspect.signature(morphological_graph)
        assert sig.parameters["extent_buffer"].default == 100.0

        with pytest.raises(ValueError, match="clipping_buffer must be greater"):
            morphological_graph(
                sample_buildings_gdf,
                sample_segments_gdf,
                clipping_buffer=10.0,
                extent_buffer=50.0,
            )
        with pytest.raises(ValueError, match="extent_buffer cannot be negative"):
            morphological_graph(
                sample_buildings_gdf,
                sample_segments_gdf,
                extent_buffer=-1.0,
            )

    def test_networkx_conversion(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test NetworkX graph conversion."""
        graph = morphological_graph(small_buildings_gdf, small_segments_gdf, as_nx=True)
        assert_valid_nx_graph(graph)

    @pytest.mark.parametrize("contiguity", ["queen", "rook"])
    def test_contiguity_options(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
        contiguity: str,
    ) -> None:
        """Test different contiguity options."""
        nodes, edges = morphological_graph(
            small_buildings_gdf,
            small_segments_gdf,
            contiguity=contiguity,
        )
        _assert_output_structure(nodes, edges, ["place", "movement"])

    @pytest.mark.parametrize(
        ("distance", "clipping_buffer"),
        [
            (1000, 100),
            (2000, 500),
            (None, None),
        ],
    )
    def test_distance_and_clipping(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
        distance: float,
        clipping_buffer: float,
    ) -> None:
        """Test distance filtering and clipping buffer options."""
        if distance is not None:
            # Need center point for distance filtering
            center = Point(small_buildings_gdf.geometry.centroid.iloc[0])
            nodes, edges = morphological_graph(
                small_buildings_gdf,
                small_segments_gdf,
                center_point=center,
                distance=distance,
                clipping_buffer=clipping_buffer,
            )
        else:
            nodes, edges = morphological_graph(small_buildings_gdf, small_segments_gdf)

        _assert_output_structure(nodes, edges, ["place", "movement"])

    def test_comprehensive_parameters(
        self,
        sample_buildings_gdf: gpd.GeoDataFrame,
        segments_gdf_alt_geom: gpd.GeoDataFrame,
        custom_center_point: Point,
    ) -> None:
        """Test with all parameters specified."""
        nodes, edges = morphological_graph(
            sample_buildings_gdf,
            segments_gdf_alt_geom,
            center_point=custom_center_point,
            distance=2000,
            clipping_buffer=500,
            primary_barrier_col="barrier_geometry",
            contiguity="rook",
            keep_buildings=True,
            tolerance=0.01,
            as_nx=False,
        )
        _assert_output_structure(nodes, edges, ["place", "movement"])

    def test_non_movement_barrier_col_excludes_barriers_from_movement(
        self, sample_crs: str
    ) -> None:
        """Barrier-only segments shape barriers but never become movement nodes."""
        buildings = gpd.GeoDataFrame(
            geometry=[Polygon([(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)])],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            {"is_barrier_only": [False, True]},
            geometry=[
                LineString([(0, 0), (1, 0)]),  # movement street
                LineString([(0, 1), (1, 1)]),  # barrier-only (e.g. railway)
            ],
            crs=sample_crs,
        )

        nodes, edges = morphological_graph(
            buildings,
            segments,
            non_movement_barrier_col="is_barrier_only",
        )

        # Only the movement street becomes a movement node.
        assert len(nodes["movement"]) == 1
        assert "is_barrier_only" in nodes["movement"].columns
        assert not nodes["movement"]["is_barrier_only"].any()
        assert set(edges) == {
            ("place", "touched_to", "place"),
            ("movement", "connected_to", "movement"),
            ("place", "faced_to", "movement"),
        }

    @pytest.mark.parametrize(("clipping_buffer", "enclosed"), [(55.0, False), (65.0, True)])
    def test_barrier_only_segments_are_clipped_to_the_buffered_distance(
        self, sample_crs: str, clipping_buffer: float, enclosed: bool
    ) -> None:
        """Barrier-only segments beyond the distance plus the buffer enclose nothing."""
        # A street closed by railways on three sides; the far side is 100 m away.
        segments = gpd.GeoDataFrame(
            {"is_barrier_only": [False, True, True, True]},
            geometry=[
                LineString([(0, 0), (100, 0)]),
                LineString([(0, 0), (0, 100)]),
                LineString([(100, 0), (100, 100)]),
                LineString([(0, 100), (100, 100)]),
            ],
            crs=sample_crs,
        )

        nodes, _ = morphological_graph(
            gpd.GeoDataFrame(geometry=[box(40, 10, 60, 30)], crs=sample_crs),
            segments,
            center_point=gpd.GeoSeries([Point(50, 0)], crs=sample_crs),
            distance=40.0,
            clipping_buffer=clipping_buffer,
            extent_buffer=55.0,
            non_movement_barrier_col="is_barrier_only",
        )

        # The cell fills the block only when the far side closes it.
        cell = nodes["place"]["tessellation_geometry"].iloc[0]
        assert cell.equals(box(0, 0, 100, 100)) is enclosed

    def test_non_movement_barrier_col_missing_treats_all_as_movement(self, sample_crs: str) -> None:
        """When the flag column is absent every segment stays a movement node."""
        buildings = gpd.GeoDataFrame(
            geometry=[Polygon([(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)])],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (1, 0)]), LineString([(0, 1), (1, 1)])],
            crs=sample_crs,
        )

        nodes, _ = morphological_graph(
            buildings, segments, non_movement_barrier_col="is_barrier_only"
        )

        assert len(nodes["movement"]) == 2

    def test_barrier_geometry_with_stale_crs_is_reprojected(self, sample_crs: str) -> None:
        """A barrier column left in a pre-``to_crs()`` CRS is reprojected, not rejected.

        ``GeoDataFrame.to_crs()`` only reprojects the active geometry column,
        so a ``barrier_geometry`` column created beforehand (e.g. by
        ``process_overture_segments`` on WGS84 data) keeps the original CRS.
        """
        lon, lat = -0.12, 51.5  # projects into the EPSG:27700 sample CRS
        step = 1e-4
        buildings = gpd.GeoDataFrame(
            geometry=[
                Polygon(
                    [
                        (lon + 2 * step, lat + 2 * step),
                        (lon + 4 * step, lat + 2 * step),
                        (lon + 4 * step, lat + 4 * step),
                        (lon + 2 * step, lat + 4 * step),
                    ]
                )
            ],
            crs="EPSG:4326",
        )
        segments = gpd.GeoDataFrame(
            geometry=[
                LineString([(lon, lat), (lon + 10 * step, lat)]),
                LineString([(lon + 10 * step, lat), (lon + 10 * step, lat + 10 * step)]),
                LineString([(lon + 10 * step, lat + 10 * step), (lon, lat + 10 * step)]),
                LineString([(lon, lat + 10 * step), (lon, lat)]),
            ],
            crs="EPSG:4326",
        )
        segments["barrier_geometry"] = segments.geometry

        buildings = buildings.to_crs(sample_crs)
        # Only the active geometry column is reprojected; barrier_geometry
        # stays in EPSG:4326.
        stale_segments = segments.to_crs(sample_crs)

        nodes, edges = morphological_graph(
            buildings,
            stale_segments,
            primary_barrier_col="barrier_geometry",
        )

        fresh_segments = stale_segments.copy()
        fresh_segments["barrier_geometry"] = fresh_segments.geometry
        reference_nodes, _ = morphological_graph(
            buildings,
            fresh_segments,
            primary_barrier_col="barrier_geometry",
        )

        _assert_output_structure(nodes, edges, ["place", "movement"])
        assert len(nodes["place"]) == len(reference_nodes["place"])
        assert nodes["place"].geometry.area.sum() == pytest.approx(
            reference_nodes["place"].geometry.area.sum()
        )

        # A CRS-less barrier column (e.g. plain shapely objects) adopts the
        # segments CRS instead of failing.
        naive_segments = fresh_segments.copy()
        naive_segments["barrier_geometry"] = pd.Series(
            [*fresh_segments.geometry], index=fresh_segments.index, dtype=object
        )
        naive_nodes, _ = morphological_graph(
            buildings,
            naive_segments,
            primary_barrier_col="barrier_geometry",
        )
        assert len(naive_nodes["place"]) == len(reference_nodes["place"])

    def test_none_barrier_geometry_keeps_movement_but_not_barrier(self, sample_crs: str) -> None:
        """A segment with a null barrier geometry stays a movement node but never cuts cells."""
        buildings = gpd.GeoDataFrame(
            geometry=[Polygon([(2, 2), (4, 2), (4, 4), (2, 4)])],
            crs=sample_crs,
        )
        # A closed street loop enclosing the building, plus a "tunnel" segment
        # crossing the enclosure that must not act as a tessellation barrier.
        loop = [
            LineString([(0, 0), (10, 0)]),
            LineString([(10, 0), (10, 10)]),
            LineString([(10, 10), (0, 10)]),
            LineString([(0, 10), (0, 0)]),
        ]
        tunnel = LineString([(5, 0), (5, 10)])
        segments = gpd.GeoDataFrame(
            {"is_tunnel": [False] * 4 + [True]},
            geometry=[*loop, tunnel],
            crs=sample_crs,
        )
        segments["barrier_geometry"] = segments.geometry
        segments.loc[segments["is_tunnel"], "barrier_geometry"] = None

        nodes, edges = morphological_graph(
            buildings,
            segments,
            primary_barrier_col="barrier_geometry",
        )
        reference_nodes, _ = morphological_graph(
            buildings,
            segments.loc[~segments["is_tunnel"]].copy(),
            primary_barrier_col="barrier_geometry",
        )

        # The tunnel is still a movement node.
        assert len(nodes["movement"]) == 5
        assert nodes["movement"]["is_tunnel"].sum() == 1

        # The tessellation matches the one built without the tunnel row: the
        # enclosure is not cut at x=5, so the cells span the full loop.
        assert len(nodes["place"]) == len(reference_nodes["place"])
        assert nodes["place"].geometry.area.sum() == pytest.approx(
            reference_nodes["place"].geometry.area.sum()
        )

        # The tunnel has no barrier geometry, so it receives no faced_to edges.
        tunnel_ids = set(nodes["movement"].loc[nodes["movement"]["is_tunnel"]].index)
        faced_to = edges[("place", "faced_to", "movement")]
        assert not tunnel_ids & set(faced_to.index.get_level_values("movement_id"))

    def test_tessellation_fallback_on_enclosure_error(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A momepy enclosure failure falls back to building footprints when enabled."""
        buildings = gpd.GeoDataFrame(
            geometry=[Polygon([(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)])],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 0)])], crs=sample_crs)

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _raise_no_objects_tessellation,
        )

        # Without the fallback the error propagates.
        with pytest.raises(ValueError, match="No objects to concatenate"):
            morphological_graph(buildings, segments)

        # With the fallback a footprint cell stands in for the missing tessellation.
        nodes, _ = morphological_graph(buildings, segments, tessellation_fallback=True)
        assert len(nodes["place"]) == 1
        assert nodes["place"].index[0].startswith("fallback_")

    def test_tessellation_fallback_on_empty_tessellation(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An empty enclosed tessellation falls back to footprints when enabled."""
        buildings = gpd.GeoDataFrame(
            geometry=[Polygon([(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)])],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 0)])], crs=sample_crs)

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _empty_tessellation,
        )

        default_nodes, _ = morphological_graph(buildings, segments)
        fallback_nodes, _ = morphological_graph(buildings, segments, tessellation_fallback=True)

        assert default_nodes["place"].empty
        assert len(fallback_nodes["place"]) == 1

    def test_tessellation_fallback_logs_reason_and_cell_count(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Whole-tessellation fallback warns with the failure reason and cell count."""
        buildings = gpd.GeoDataFrame(
            geometry=[Polygon([(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)])],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 0)])], crs=sample_crs)

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _raise_no_objects_tessellation,
        )

        with caplog.at_level(logging.WARNING, logger="city2graph.morphology"):
            morphological_graph(buildings, segments, tessellation_fallback=True)

        assert any(
            "could not be created" in message and "1 building-footprint fallback cells" in message
            for message in caplog.messages
        )

    def test_include_unenclosed_buildings_logs_missing_count(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Appending fallback cells for unenclosed buildings warns with the counts."""
        buildings = gpd.GeoDataFrame(
            {"building_id": ["inside", "unenclosed"]},
            geometry=[
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(10, 0), (11, 0), (11, 1), (10, 1)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            geometry=[LineString([(-1, -1), (2, -1)])],
            crs=sample_crs,
        )

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _enclosed_cell_or_fail_on_fallback,
        )
        monkeypatch.setattr(
            "city2graph.morphology._filter_adjacent_tessellation",
            _passthrough_adjacent_filter,
        )

        with caplog.at_level(logging.WARNING, logger="city2graph.morphology"):
            morphological_graph(buildings, segments, include_unenclosed_buildings=True)

        assert any(
            "covers no cell for 1 of 2 eligible buildings" in message for message in caplog.messages
        )

    def test_fallback_cells_match_source_buildings_exactly(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Whole-tessellation fallback cells join their own building, not sjoin matches."""
        # The small building sits inside the large footprint, so the large
        # fallback cell contains both representative points and the spatial
        # join alone would duplicate its row and mis-assign the buildings.
        buildings = gpd.GeoDataFrame(
            {"name": ["large", "small"]},
            geometry=[
                Polygon([(0, 0), (4, 0), (4, 4), (0, 4)]),
                Polygon([(1, 1), (2, 1), (2, 2), (1, 2)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(geometry=[LineString([(0, -1), (4, -1)])], crs=sample_crs)

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _raise_no_objects_tessellation,
        )

        nodes, _ = morphological_graph(
            buildings,
            segments,
            tessellation_fallback=True,
            keep_buildings=True,
        )

        place = nodes["place"]
        assert sorted(place.index) == ["fallback_0", "fallback_1"]
        assert place.loc["fallback_0", "building_geometry"].equals(buildings.geometry.iloc[0])
        assert place.loc["fallback_1", "building_geometry"].equals(buildings.geometry.iloc[1])
        assert list(place["name"]) == ["large", "small"]
        assert "_source_building_index" not in place.columns

    def test_fallback_tessellation_empty_return_keeps_place_schema(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An empty whole-tessellation fallback still returns the place schema."""
        # The building lies far beyond the network distance budget, so the
        # fallback retains no cells at all.
        buildings = gpd.GeoDataFrame(
            geometry=[Polygon([(100, 100), (101, 100), (101, 101), (100, 101)])],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 0)])], crs=sample_crs)

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            _raise_no_objects_tessellation,
        )

        nodes, _ = morphological_graph(
            buildings,
            segments,
            center_point=Point(0, 0),
            distance=5.0,
            extent_buffer=1.0,
            tessellation_fallback=True,
        )

        place = nodes["place"]
        assert place.empty
        assert "place_id" in place.columns
        assert "_source_building_index" not in place.columns

    def test_unenclosed_fallback_does_not_leak_source_index_column(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Unenclosed-building fallback cells keep the source column internal."""
        # The stub tessellation covers only the first building, so the second
        # one is appended as an unenclosed fallback cell.
        buildings = gpd.GeoDataFrame(
            geometry=[
                Polygon([(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)]),
                Polygon([(10, 0.2), (10.5, 0.2), (10.5, 0.7), (10, 0.7)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (11, 0)])], crs=sample_crs)

        def one_cell_tessellation(
            geometry: gpd.GeoDataFrame,
            primary_barriers: gpd.GeoDataFrame | None = None,
            **kwargs: object,
        ) -> gpd.GeoDataFrame:
            _ = (primary_barriers, kwargs)
            return gpd.GeoDataFrame(
                {"tess_id": ["cell"], "enclosure_index": [0]},
                geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
                crs=geometry.crs,
            )

        monkeypatch.setattr("city2graph.morphology.create_tessellation", one_cell_tessellation)

        nodes, _ = morphological_graph(
            buildings,
            segments,
            include_unenclosed_buildings=True,
            keep_buildings=False,
        )

        place = nodes["place"]
        assert any(str(idx).startswith("fallback_") for idx in place.index)
        assert "_source_building_index" not in place.columns

    def test_tessellation_n_jobs_forwarded(
        self,
        sample_crs: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """tessellation_n_jobs is forwarded to create_tessellation only when not -1."""
        buildings = gpd.GeoDataFrame(
            geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(geometry=[LineString([(-1, 0), (2, 0)])], crs=sample_crs)
        captured: dict[str, object] = {}

        monkeypatch.setattr(
            "city2graph.morphology.create_tessellation",
            partial(_key_recording_tessellation, captured, "n_jobs", "absent"),
        )

        morphological_graph(buildings, segments, tessellation_n_jobs=1)
        assert captured.pop("n_jobs") == 1

        morphological_graph(buildings, segments)
        assert captured["n_jobs"] == "absent"

    def test_empty_inputs(self, empty_gdf: gpd.GeoDataFrame) -> None:
        """Test various empty input scenarios."""
        # Both empty
        nodes, edges = morphological_graph(empty_gdf, empty_gdf)
        _assert_empty_output(nodes, edges)

    def test_single_elements(
        self,
        single_building_gdf: gpd.GeoDataFrame,
        single_segment_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test with single building and segment."""
        nodes, edges = morphological_graph(single_building_gdf, single_segment_gdf)
        _assert_output_structure(nodes, edges, ["place", "movement"])

    @pytest.mark.parametrize("invalid_contiguity", ["invalid", "diagonal", 123])
    def test_invalid_contiguity(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
        invalid_contiguity: str | int,
    ) -> None:
        """Test invalid contiguity values."""
        with pytest.raises(ValueError, match="contiguity must be"):
            morphological_graph(
                small_buildings_gdf,
                small_segments_gdf,
                contiguity=str(invalid_contiguity),
            )

    @pytest.mark.parametrize("invalid_value", [-100, -1, -0.1])
    def test_negative_parameters(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
        invalid_value: float,
    ) -> None:
        """Test negative parameter values."""
        Point(0, 0)

        # Test negative clipping buffer (this should raise ValueError)
        with pytest.raises(ValueError, match=r"clipping_buffer cannot be negative."):
            morphological_graph(
                small_buildings_gdf,
                small_segments_gdf,
                clipping_buffer=invalid_value,
            )

    def test_crs_mismatch(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test CRS mismatch handling."""
        # Create segments with different CRS
        segments_diff_crs = small_segments_gdf.to_crs("EPSG:4326")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nodes, edges = morphological_graph(small_buildings_gdf, segments_diff_crs)
            _assert_output_structure(nodes, edges, ["place", "movement"])

    def test_invalid_building_is_repaired_before_enclosed_tessellation(
        self,
        sample_crs: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A malformed footprint must not degrade the whole unit to fallbacks."""
        invalid = Polygon(
            [(0, 0), (20, 0), (20, 20), (0, 20), (0, 0)],
            holes=[[(8, -1), (12, -1), (12, 5), (8, 5), (8, -1)]],
        )
        buildings = gpd.GeoDataFrame(
            {"building_name": ["invalid", "valid"]},
            geometry=[
                invalid,
                Polygon([(30, 5), (40, 5), (40, 15), (30, 15), (30, 5)]),
            ],
            crs=sample_crs,
        )
        segments = gpd.GeoDataFrame(
            geometry=[
                LineString([(-10, -10), (60, -10)]),
                LineString([(60, -10), (60, 40)]),
                LineString([(60, 40), (-10, 40)]),
                LineString([(-10, 40), (-10, -10)]),
            ],
            crs=sample_crs,
        )

        with caplog.at_level(logging.WARNING, logger="city2graph.morphology"):
            nodes, _ = morphological_graph(
                buildings,
                segments,
                keep_buildings=True,
                include_unenclosed_buildings=True,
                tessellation_fallback=True,
                tessellation_n_jobs=1,
            )

        places = nodes["place"]
        place_ids = places["place_id"] if "place_id" in places else places.index.to_series()
        assert not place_ids.astype(str).str.startswith("fallback_").any()
        assert places.geometry.is_valid.all()
        assert set(places["building_name"].dropna()) == {"invalid", "valid"}
        assert not buildings.geometry.is_valid.iloc[0]
        assert buildings.geometry.iloc[0].equals_exact(invalid, tolerance=0)
        assert "Repaired 1 invalid building geometries" in caplog.text
        assert "dropped 0 geometries" in caplog.text

    def test_geometry_type_validation(self, sample_crs: str) -> None:
        """Test geometry type validation for buildings and segments."""
        # Test invalid building geometry types
        invalid_buildings = gpd.GeoDataFrame(
            {"bldg_id": [1]},
            geometry=[Point(0, 0)],  # Point instead of Polygon
            crs=sample_crs,
        )
        valid_segments = gpd.GeoDataFrame(
            {"segment_id": [1]},
            geometry=[LineString([(0, 0), (1, 0)])],
            crs=sample_crs,
        )

        with pytest.raises(
            ValueError,
            match="buildings_gdf must contain only Polygon or MultiPolygon geometries",
        ):
            morphological_graph(invalid_buildings, valid_segments)

        # Test invalid segment geometry types
        valid_buildings = gpd.GeoDataFrame(
            {"bldg_id": [1]},
            geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
            crs=sample_crs,
        )
        invalid_segments = gpd.GeoDataFrame(
            {"segment_id": [1]},
            geometry=[Point(0, 0)],  # Point instead of LineString
            crs=sample_crs,
        )

        with pytest.raises(
            ValueError,
            match="segments_gdf must contain only LineString geometries",
        ):
            morphological_graph(valid_buildings, invalid_segments)

    def test_empty_buildings_handling(
        self,
        sample_segments_gdf: gpd.GeoDataFrame,
        sample_crs: str,
    ) -> None:
        """Test handling of empty buildings GeoDataFrame."""
        empty_buildings = gpd.GeoDataFrame(geometry=[], crs=sample_crs)

        # This should work and return results based only on segments
        nodes, edges = morphological_graph(empty_buildings, sample_segments_gdf)
        _assert_output_structure(nodes, edges, ["place", "movement"])

        # Place nodes should be empty, movement nodes should match segments
        assert nodes["place"].empty
        assert len(nodes["movement"]) == len(sample_segments_gdf)

    def test_network_distance_edge_cases(
        self,
        sample_buildings_gdf: gpd.GeoDataFrame,
        sample_segments_gdf: gpd.GeoDataFrame,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test edge cases in network distance filtering."""
        # Test with center point very far from any graph node
        far_center = Point(1000000, 1000000)  # Very far away

        # Clear any existing log records
        caplog.clear()

        with caplog.at_level(logging.WARNING):
            nodes, edges = morphological_graph(
                sample_buildings_gdf,
                sample_segments_gdf,
                center_point=far_center,
                distance=100,
            )

            # Should get warning about source node not found
            warning_messages = [
                record.message for record in caplog.records if record.levelno == logging.WARNING
            ]
            distance_warnings = [
                msg
                for msg in warning_messages
                if "Source node for distance filtering not found" in msg
            ]
            # The projection helper snaps the source to an edge when graph context exists.
            assert len(distance_warnings) == 0

        # Should still return valid (possibly empty) results
        _assert_output_structure(nodes, edges, ["place", "movement"])

    def test_successful_network_distance_filtering(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """The origin reaches only its incident streets within a two-metre budget."""
        nodes, edges = morphological_graph(
            small_buildings_gdf, small_segments_gdf, center_point=Point(0, 0), distance=2
        )

        _assert_output_structure(nodes, edges, ["place", "movement"])
        assert set(nodes["movement"].index) == {0, 6}

    def test_block_frontages_match_touching_streets(
        self, small_buildings_gdf: gpd.GeoDataFrame, small_segments_gdf: gpd.GeoDataFrame
    ) -> None:
        """Each block faces precisely the streets intersecting its boundary."""
        limit = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        nodes, edges = morphological_graph(
            small_buildings_gdf, small_segments_gdf, limit=limit, keep_buildings=True
        )
        places = nodes["place"]
        cells = {
            "sw": box(0, 0, 5, 5),
            "se": box(5, 0, 10, 5),
            "nw": box(0, 5, 5, 10),
            "ne": box(5, 5, 10, 10),
        }
        assert places["bldg_id"].is_unique
        assert set(places["bldg_id"]) == set(cells)
        for building, cell in places.set_index("bldg_id")["tessellation_geometry"].items():
            assert cell.equals(cells[building])
        assert set(nodes["movement"].index) == set(small_segments_gdf["movement_id"])
        expected = {
            (place_id, segment.movement_id)
            for place_id, building in places["bldg_id"].items()
            for segment in small_segments_gdf.itertuples()
            if cells[building].boundary.intersects(segment.geometry)
        }
        frontages = edges[("place", "faced_to", "movement")]
        assert frontages.index.is_unique
        assert set(frontages.index) == expected

    def test_reproducibility(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test reproducibility of morphological graph creation."""
        nodes1, edges1 = morphological_graph(small_buildings_gdf, small_segments_gdf)
        nodes2, edges2 = morphological_graph(small_buildings_gdf, small_segments_gdf)

        # Check that results are identical
        for key in nodes1:
            assert nodes1[key].equals(nodes2[key])
        for key in edges1:
            assert edges1[key].equals(edges2[key])

    def test_center_point_variations(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Point, GeoSeries and GeoDataFrame centres select identical graphs."""
        point = Point(2.5, 2.5)
        limit = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        expected_nodes, expected_edges = morphological_graph(
            small_buildings_gdf,
            small_segments_gdf,
            center_point=point,
            distance=1000,
            limit=limit,
        )
        assert len(expected_nodes["place"]) == 4
        assert len(expected_nodes["movement"]) == 12
        for center in [
            gpd.GeoSeries([point], crs=small_buildings_gdf.crs),
            gpd.GeoDataFrame(geometry=[point], crs=small_buildings_gdf.crs),
        ]:
            nodes, edges = morphological_graph(
                small_buildings_gdf,
                small_segments_gdf,
                center_point=center,
                distance=1000,
                limit=limit,
            )
            assert nodes.keys() == expected_nodes.keys()
            assert edges.keys() == expected_edges.keys()
            for key, frame in expected_nodes.items():
                assert_geodataframe_equal(nodes[key], frame)
            for key, frame in expected_edges.items():
                assert_geodataframe_equal(edges[key], frame)

    def test_buildings_multiindex_handling(self, sample_crs: str) -> None:
        """Test morphological_graph with buildings having MultiIndex to cover lines 178-179."""
        # Create buildings with MultiIndex
        buildings_data = {
            "building_id": ["b1", "b2", "b3"],
            "geometry": [
                Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
                Polygon([(1, 0), (1, 1), (2, 1), (2, 0)]),
                Polygon([(2, 0), (2, 1), (3, 1), (3, 0)]),
            ],
        }
        buildings_gdf = gpd.GeoDataFrame(buildings_data, crs=sample_crs)

        # Create MultiIndex to trigger lines 178-179
        multi_index = pd.MultiIndex.from_arrays(
            [["type1", "type1", "type2"], ["b1", "b2", "b3"]],
            names=["building_type", "building_id"],
        )
        buildings_gdf.index = multi_index

        # Create simple segments that intersect with buildings
        segments_data = {
            "seg_id": ["s1", "s2"],
            "geometry": [
                LineString([(0.5, 0.5), (1.5, 0.5)]),  # Intersects buildings
                LineString([(1.5, 0.5), (2.5, 0.5)]),  # Intersects buildings
            ],
        }
        segments_gdf = gpd.GeoDataFrame(segments_data, crs=sample_crs)

        nodes, edges = morphological_graph(buildings_gdf, segments_gdf)
        _assert_output_structure(nodes, edges, ["place", "movement"])
        assert len(nodes["movement"]) == len(segments_gdf)
        pd.testing.assert_index_equal(buildings_gdf.index, multi_index)

    def test_reachability_field_computed_once(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A budgeted morphological_graph computes the cost field exactly once.

        Previously the field was recomputed independently for segments, buildings
        and cells (up to three Dijkstra/snap passes). It must now be built once on
        the full network and shared across all node types.
        """
        original = morph._network_reachability_field
        calls = {"n": 0}

        monkeypatch.setattr(
            morph,
            "_network_reachability_field",
            partial(_counting_wrapper, calls, original),
        )

        morphological_graph(
            small_buildings_gdf,
            small_segments_gdf,
            center_point=Point(0, 0),
            distance=20.0,
        )

        assert calls["n"] == 1

    def test_shared_field_reaches_cell_and_building_filters(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The single full-network field is threaded into the centroid filters.

        This locks in the fix for the full-vs-truncated network discrepancy:
        buildings and cells are judged against the same field used for streets,
        not one rebuilt on the already-truncated segments.
        """
        original = morph._geometry_ilocs_within_network_distance
        seen_fields: list[object] = []

        monkeypatch.setattr(
            morph,
            "_geometry_ilocs_within_network_distance",
            partial(_field_recording_wrapper, seen_fields, original),
        )

        morphological_graph(
            small_buildings_gdf,
            small_segments_gdf,
            center_point=Point(0, 0),
            distance=20.0,
        )

        # The centroid filters (buildings + cells) ran and every one received the
        # shared field instance rather than None.
        assert seen_fields
        assert all(field is not None for field in seen_fields)
        assert len({id(field) for field in seen_fields}) == 1

    @pytest.mark.parametrize("options", IMMUTABILITY_OPTION_SETS)
    def test_morphological_graph_does_not_mutate_inputs(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
        options: dict[str, Any],
    ) -> None:
        """morphological_graph leaves the buildings and segments inputs untouched."""
        kwargs = dict(options)
        if kwargs.pop("with_center", False):
            kwargs["center_point"] = Point(0, 0)
        buildings_before = small_buildings_gdf.copy(deep=True)
        segments_before = small_segments_gdf.copy(deep=True)

        morphological_graph(small_buildings_gdf, small_segments_gdf, **kwargs)

        assert_geodataframe_equal(small_buildings_gdf, buildings_before)
        assert_geodataframe_equal(small_segments_gdf, segments_before)

    def test_morphological_graph_barrier_split_does_not_mutate_input(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """The barrier-only segment split leaves the segments input untouched."""
        segments = small_segments_gdf.copy(deep=True)
        segments["is_barrier"] = [i % 2 == 0 for i in range(len(segments))]
        segments_before = segments.copy(deep=True)

        morphological_graph(
            small_buildings_gdf,
            segments,
            non_movement_barrier_col="is_barrier",
        )

        assert_geodataframe_equal(segments, segments_before)

    def test_duplicate_edges_rejects_as_nx(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """duplicate_edges=True with as_nx=True raises ValueError."""
        with pytest.raises(ValueError, match="not supported with as_nx=True"):
            morphological_graph(
                small_buildings_gdf, small_segments_gdf, as_nx=True, duplicate_edges=True
            )


class TestMorphologicalGraphs:
    """Tests for ``morphological_graphs``."""

    def test_distance_list_returns_dict_per_distance(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A list of distances yields a dict of (nodes, edges) keyed by distance."""
        search = Mock(wraps=nx.multi_source_dijkstra_path_length)
        monkeypatch.setattr(nx, "multi_source_dijkstra_path_length", search)
        distances = [2.0, 20.0]

        result = morphological_graphs(
            small_buildings_gdf,
            small_segments_gdf,
            distances,
            center_point=Point(0, 0),
        )

        assert search.call_count == 1
        assert isinstance(result, dict)
        assert set(result) == set(distances)
        for nodes, edges in result.values():
            _assert_output_structure(nodes, edges, ["place", "movement"])
            for edge_type in [
                ("place", "touched_to", "place"),
                ("movement", "connected_to", "movement"),
                ("place", "faced_to", "movement"),
            ]:
                assert edge_type in edges

        short_nodes, _ = result[2.0]
        long_nodes, _ = result[20.0]
        assert set(short_nodes["movement"].index) == {0, 6}
        assert set(long_nodes["movement"].index) == set(small_segments_gdf["movement_id"])

    def test_distance_list_as_nx_returns_dict_of_graphs(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """With as_nx=True each per-distance value is a NetworkX graph."""
        result = morphological_graphs(
            small_buildings_gdf,
            small_segments_gdf,
            [2.0, 20.0],
            center_point=Point(0, 0),
            as_nx=True,
        )

        assert isinstance(result, dict)
        for graph in result.values():
            assert_valid_nx_graph(graph)

    def test_empty_distance_sequence_raises(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """An empty distance sequence is rejected."""
        with pytest.raises(ValueError, match="distances must contain at least one value"):
            morphological_graphs(
                small_buildings_gdf,
                small_segments_gdf,
                [],
                center_point=Point(2.5, 2.5),
            )

    def test_morphological_graphs_does_not_mutate_inputs(
        self,
        small_buildings_gdf: gpd.GeoDataFrame,
        small_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """The multi-distance pipeline leaves the shared inputs untouched."""
        buildings_before = small_buildings_gdf.copy(deep=True)
        segments_before = small_segments_gdf.copy(deep=True)

        morphological_graphs(
            small_buildings_gdf,
            small_segments_gdf,
            [2.0, 20.0],
            center_point=Point(0, 0),
        )

        assert_geodataframe_equal(small_buildings_gdf, buildings_before)
        assert_geodataframe_equal(small_segments_gdf, segments_before)

    @pytest.mark.parametrize(
        ("single_homes_within", "extent_buffer"), [(0.0, 30.0), (1000.0, 30.0), (0.0, math.inf)]
    )
    def test_skipped_blocks_leave_the_graphs_unchanged(
        self,
        town: tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoSeries],
        monkeypatch: pytest.MonkeyPatch,
        single_homes_within: float,
        extent_buffer: float,
    ) -> None:
        """Every table equals the one made from the cells of every block."""
        buildings, streets, center = town
        # Every block near the centre keeps one of its four buildings.
        near = buildings.distance(center.iloc[0]) < single_homes_within
        buildings = buildings[~near | (np.arange(len(buildings)) % 4 == 0)]
        counts: list[int] = []
        monkeypatch.setattr(
            morph, "create_tessellation", partial(_count_cells, create_tessellation, counts)
        )
        build = partial(
            morphological_graphs,
            buildings,
            streets,
            [60.0, 120.0],
            center,
            clipping_buffer=math.inf if math.isinf(extent_buffer) else 300.0,
            extent_buffer=extent_buffer,
            keep_buildings=True,
        )
        actual = build()
        monkeypatch.setattr(morph, "_enclosures_within_reach", _every_enclosure)
        expected = build()

        skips = extent_buffer == 30.0 and not single_homes_within
        assert (counts[0] < counts[1]) == skips
        assert 0 < len(expected[60.0][0]["place"]) <= len(expected[120.0][0]["place"])
        for distance, tables in expected.items():
            for expected_part, actual_part in zip(tables, actual[distance], strict=True):
                assert expected_part.keys() == actual_part.keys()
                for key, table in expected_part.items():
                    assert_geodataframe_equal(actual_part[key].sort_index(), table.sort_index())


class TestSegmentsToGraph:
    """Tests for ``segments_to_graph``."""

    @pytest.mark.parametrize(
        ("segments_fixture", "expect_empty", "multigraph"),
        [
            ("sample_segments_gdf", False, False),
            ("empty_gdf", True, False),
            ("segments_invalid_geom_gdf", True, False),
            ("sample_segments_gdf", False, True),  # Test multigraph functionality
        ],
    )
    def test_segments_to_graph_conversion(
        self,
        segments_fixture: str,
        expect_empty: bool,
        multigraph: bool,
        request: pytest.FixtureRequest,
    ) -> None:
        """Test conversion of line segments to graph structure."""
        segments_gdf = request.getfixturevalue(segments_fixture)
        nodes_gdf, edges_gdf = segments_to_graph(segments_gdf, multigraph=multigraph)

        helpers.assert_valid_gdf(nodes_gdf, expect_empty)
        helpers.assert_valid_gdf(edges_gdf, expect_empty)
        helpers.assert_crs_consistency(nodes_gdf, edges_gdf)

        if not expect_empty:
            assert nodes_gdf.index.name == "node_id"
            helpers.assert_geometry_types(nodes_gdf, ["Point"])
            assert isinstance(edges_gdf.index, pd.MultiIndex)

            expected_index_names = (
                ["from_node_id", "to_node_id", "edge_key"]
                if multigraph
                else ["from_node_id", "to_node_id"]
            )
            helpers.assert_index_names(edges_gdf, expected_index_names)

    def test_segments_multigraph_duplicate_handling(
        self,
        duplicate_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test multigraph handling of duplicate edge connections."""
        nodes_gdf, edges_gdf = segments_to_graph(duplicate_segments_gdf, multigraph=True)

        assert len(nodes_gdf) == 2  # Two unique points
        assert len(edges_gdf) == 2  # Both edges preserved
        assert edges_gdf.index.names == ["from_node_id", "to_node_id", "edge_key"]

        # Verify edge keys are different for duplicates
        edge_keys = edges_gdf.index.get_level_values("edge_key")
        assert list(edge_keys) == [0, 1]

    def test_segments_to_graph_default_is_multigraph(
        self,
        sample_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """The default output carries a three-level multigraph index."""
        _, edges_gdf = segments_to_graph(sample_segments_gdf)
        assert edges_gdf.index.names == ["from_node_id", "to_node_id", "edge_key"]

    def test_segments_to_graph_multigraph_false_duplicates_raise(
        self,
        duplicate_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """multigraph=False raises on duplicate node pairs instead of passing silently."""
        with pytest.raises(ValueError, match=r"1 duplicate node pair\(s\)"):
            segments_to_graph(duplicate_segments_gdf, multigraph=False)

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ({}, [(0, 1, 0), (1, 0, 0)]),
            ({"directed": False}, [(0, 1, 0), (0, 1, 1)]),
        ],
    )
    def test_reverse_drawn_segments(
        self, sample_crs: str, options: dict[str, Any], expected: list[tuple[int, int, int]]
    ) -> None:
        """Undirected segments share an endpoint pair and preserve their drawn geometries."""
        segments = gpd.GeoDataFrame(
            {"name": ["fwd", "rev"]},
            geometry=[
                LineString([(0, 0), (1, 1)]),
                LineString([(1, 1), (0, 0)]),
            ],
            crs=sample_crs,
        )
        _, edges = segments_to_graph(segments, **options)
        assert edges.index.tolist() == expected
        assert edges.geometry.tolist() == segments.geometry.tolist()

    def test_segments_to_graph_empty_as_nx(
        self,
        empty_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Empty input honors as_nx=True instead of returning a tuple."""
        result = segments_to_graph(empty_gdf, as_nx=True)
        assert isinstance(result, nx.MultiGraph)
        assert result.number_of_nodes() == 0

        simple = segments_to_graph(empty_gdf, multigraph=False, as_nx=True)
        assert isinstance(simple, nx.Graph)
        assert not isinstance(simple, nx.MultiGraph)

    def test_segments_to_graph_as_nx_keeps_parallel_edges(
        self,
        duplicate_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """as_nx=True with the multigraph default preserves parallel edges."""
        graph = segments_to_graph(duplicate_segments_gdf, as_nx=True)
        assert isinstance(graph, nx.MultiGraph)
        assert graph.number_of_edges() == 2

    def test_segments_to_graph_does_not_mutate_input(
        self,
        sample_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """segments_to_graph builds its edge index on a copy of the input."""
        segments_before = sample_segments_gdf.copy(deep=True)

        segments_to_graph(sample_segments_gdf)

        assert_geodataframe_equal(sample_segments_gdf, segments_before)

    def test_segments_to_graph_oneway_col_expansion_and_reversal(
        self,
        sample_crs: str,
    ) -> None:
        """oneway_col expands two-way segments, reverses backward rows, and omits closed ones."""
        segments = gpd.GeoDataFrame(
            {
                "label": ["two_way", "fwd_bool", "bwd_neg1", "closed", "null_two_way", "bwd_int"],
                "oneway": ["no", True, "-1", "none", None, -1],
            },
            geometry=[
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (2, 0)]),
                LineString([(2, 0), (3, 0)]),
                LineString([(3, 0), (4, 0)]),
                LineString([(4, 0), (5, 0)]),
                LineString([(5, 0), (6, 0)]),
            ],
            crs=sample_crs,
        )

        nodes, edges = segments_to_graph(segments, directed=True, oneway_col="oneway")

        assert len(edges) == 7
        assert "closed" not in set(edges["label"])
        for (u, v, _k), row in edges.iterrows():
            start_pt = Point(row.geometry.coords[0])
            end_pt = Point(row.geometry.coords[-1])
            assert start_pt.equals(nodes.loc[u].geometry)
            assert end_pt.equals(nodes.loc[v].geometry)

        bwd_geom = edges.loc[edges["label"] == "bwd_neg1", "geometry"].iloc[0]
        assert list(bwd_geom.coords) == [(3.0, 0.0), (2.0, 0.0)]
        reversed_labels = edges.loc[edges["reversed"], "label"].tolist()
        assert sorted(reversed_labels) == ["bwd_int", "bwd_neg1", "null_two_way", "two_way"]

    @pytest.mark.parametrize(
        ("value", "expected_dirs"),
        [
            (True, [(0, 1, 0)]),
            (False, [(0, 1, 0), (1, 0, 0)]),
            (1, [(0, 1, 0)]),
            (0, [(0, 1, 0), (1, 0, 0)]),
            (-0.0, [(0, 1, 0), (1, 0, 0)]),
            (-1, [(0, 1, 0)]),
            ("yes", [(0, 1, 0)]),
            ("forward", [(0, 1, 0)]),
            ("backward", [(0, 1, 0)]),
            ("reverse", [(0, 1, 0)]),
            ("both", [(0, 1, 0), (1, 0, 0)]),
            ("", [(0, 1, 0), (1, 0, 0)]),
            (float("nan"), [(0, 1, 0), (1, 0, 0)]),
            (pd.NA, [(0, 1, 0), (1, 0, 0)]),
            (pd.NaT, [(0, 1, 0), (1, 0, 0)]),
            ("closed", []),
        ],
    )
    def test_segments_to_graph_oneway_values(
        self,
        sample_crs: str,
        value: object,
        expected_dirs: list[tuple[int, int, int]],
    ) -> None:
        """Recognised oneway values map cleanly to directed edge counts."""
        segments = gpd.GeoDataFrame(
            {"oneway": pd.Series([value], dtype=object)},
            geometry=[LineString([(0, 0), (1, 0)])],
            crs=sample_crs,
        )

        nodes, edges = segments_to_graph(segments, directed=True, oneway_col="oneway")

        assert len(edges) == len(expected_dirs)
        if not expected_dirs:
            assert nodes.empty
        else:
            assert edges.index.tolist() == expected_dirs

    def test_segments_to_graph_oneway_col_validation_and_as_nx(
        self,
        sample_crs: str,
    ) -> None:
        """Validate contradictory options, missing columns, invalid values, and as_nx."""
        segments = gpd.GeoDataFrame(
            {"oneway": ["yes"]},
            geometry=[LineString([(0, 0), (1, 0)])],
            crs=sample_crs,
        )

        with pytest.raises(ValueError, match="cannot be used with directed=False"):
            segments_to_graph(segments, directed=False, oneway_col="oneway")

        with pytest.raises(ValueError, match="not found in segments_gdf"):
            segments_to_graph(segments, directed=True, oneway_col="missing")

        for bad_val in ("sideways", "nan"):
            bad = gpd.GeoDataFrame(
                {"oneway": [bad_val]},
                geometry=[LineString([(0, 0), (1, 0)])],
                crs=sample_crs,
            )
            with pytest.raises(ValueError, match="Unsupported oneway value"):
                segments_to_graph(bad, directed=True, oneway_col="oneway")

        with pytest.warns(DeprecationWarning, match="as_nx"):
            graph = segments_to_graph(segments, directed=True, oneway_col="oneway", as_nx=True)
        assert isinstance(graph, nx.MultiDiGraph)
        assert graph.number_of_edges() == 1

        closed = gpd.GeoDataFrame(
            {"oneway": ["closed"]},
            geometry=[LineString([(0, 0), (1, 0)])],
            crs=sample_crs,
        )
        with pytest.warns(DeprecationWarning, match="as_nx"):
            empty_graph = segments_to_graph(closed, directed=True, oneway_col="oneway", as_nx=True)
        assert isinstance(empty_graph, nx.MultiDiGraph)
        assert empty_graph.number_of_edges() == 0

        empty_input = gpd.GeoDataFrame(
            {"oneway": pd.Series([], dtype=object)},
            geometry=[],
            crs=sample_crs,
        )
        with pytest.warns(DeprecationWarning, match="as_nx"):
            empty_digraph = segments_to_graph(
                empty_input, multigraph=False, directed=True, oneway_col="oneway", as_nx=True
            )
        assert type(empty_digraph) is nx.DiGraph


class TestPlaceToPlaceGraph:
    """Tests for ``place_to_place_graph``."""

    def test_place_to_place_basic(self, sample_tessellation_gdf: gpd.GeoDataFrame) -> None:
        """Test basic place-to-place graph creation."""
        nodes, edges = place_to_place_graph(sample_tessellation_gdf)
        _assert_output_structure(nodes, edges)
        assert nodes.equals(sample_tessellation_gdf)

    def test_place_to_place_networkx(self, sample_tessellation_gdf: gpd.GeoDataFrame) -> None:
        """Test place-to-place NetworkX conversion."""
        graph = place_to_place_graph(sample_tessellation_gdf, as_nx=True)
        assert_valid_nx_graph(graph)

    @pytest.mark.parametrize("contiguity", ["queen", "rook"])
    def test_place_to_place_contiguity(
        self,
        sample_tessellation_gdf: gpd.GeoDataFrame,
        contiguity: str,
    ) -> None:
        """Test place-to-place with different contiguity types."""
        nodes, edges = place_to_place_graph(sample_tessellation_gdf, contiguity=contiguity)
        _assert_output_structure(nodes, edges)
        _assert_edge_columns(edges, ["from_place_id", "to_place_id"])

    def test_place_to_place_duplicate_index(
        self, sample_tessellation_gdf: gpd.GeoDataFrame
    ) -> None:
        """Test place-to-place graph with duplicate indices in input GDF."""
        # Create a GDF with duplicate indices
        gdf_duplicate = sample_tessellation_gdf.copy()
        # Set index to be all 0s (or any duplicate values)
        gdf_duplicate.index = [0] * len(gdf_duplicate)

        # This should not raise ValueError: The argument to the ids parameter contains duplicate entries
        nodes, edges = place_to_place_graph(gdf_duplicate)

        _assert_output_structure(nodes, edges)
        assert not edges.empty
        # Ensure the from/to columns contain the actual place_ids, not the duplicate index values
        assert edges["from_place_id"].isin(sample_tessellation_gdf["place_id"]).all()
        assert edges["to_place_id"].isin(sample_tessellation_gdf["place_id"]).all()

    def test_place_to_place_invalid_contiguity(
        self,
        sample_tessellation_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test invalid contiguity parameter."""
        with pytest.raises(ValueError, match="contiguity must be either 'queen' or 'rook'"):
            place_to_place_graph(sample_tessellation_gdf, contiguity="invalid")

    def test_place_to_place_missing_group_column(
        self,
        sample_tessellation_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test error when specified group column doesn't exist."""
        with pytest.raises(ValueError, match="group_col 'nonexistent_col' not found"):
            place_to_place_graph(sample_tessellation_gdf, group_col="nonexistent_col")

    def test_place_to_place_single_polygon(self, sample_crs: str) -> None:
        """Test with single polygon (insufficient for adjacency)."""
        # Single square polygon tessellation
        single_poly = make_grid_polygons_gdf(1, 1, crs=sample_crs)
        single_poly = single_poly.reset_index().rename(columns={"id": "place_id"})
        nodes, edges = place_to_place_graph(single_poly)
        # Should return empty edges since we need at least 2 polygons for adjacency
        assert edges.empty
        assert len(nodes) == 1

    def test_place_to_place_empty_input(self, sample_crs: str) -> None:
        """Test with empty tessellation."""
        empty_tess = gpd.GeoDataFrame(geometry=[], crs=sample_crs)
        nodes, edges = place_to_place_graph(empty_tess)
        _assert_empty_output(nodes, edges)

    def test_place_to_place_duplicate_edges(
        self, sample_tessellation_gdf: gpd.GeoDataFrame
    ) -> None:
        """duplicate_edges=True doubles rows with swapped place id columns."""
        _, base_edges = place_to_place_graph(sample_tessellation_gdf)
        _, dup_edges = place_to_place_graph(sample_tessellation_gdf, duplicate_edges=True)

        assert len(dup_edges) == 2 * len(base_edges)
        pairs = set(zip(base_edges["from_place_id"], base_edges["to_place_id"], strict=True))
        dup_pairs = set(zip(dup_edges["from_place_id"], dup_edges["to_place_id"], strict=True))
        assert dup_pairs == pairs | {(v, u) for u, v in pairs}

    def test_missing_required_columns(self, sample_buildings_gdf: gpd.GeoDataFrame) -> None:
        """Test handling of missing required columns."""
        # Remove required column
        gdf_no_place_id = sample_buildings_gdf.drop(columns=["place_id"], errors="ignore")

        with pytest.raises((KeyError, ValueError)):
            place_to_place_graph(gdf_no_place_id)

    def test_function_consistency(self, sample_tessellation_gdf: gpd.GeoDataFrame) -> None:
        """Test consistency between different function calls."""
        # Test that place_to_place_graph produces consistent results
        nodes1, edges1 = place_to_place_graph(sample_tessellation_gdf)
        nodes2, edges2 = place_to_place_graph(sample_tessellation_gdf)

        assert nodes1.equals(nodes2)
        assert edges1.equals(edges2)

    def test_group_column_functionality(self, sample_tessellation_gdf: gpd.GeoDataFrame) -> None:
        """Test group column functionality in place-to-place graphs."""
        nodes, edges = place_to_place_graph(
            sample_tessellation_gdf,
            group_col="enclosure_index",
        )
        _assert_output_structure(nodes, edges)
        if not edges.empty:
            assert "enclosure_index" in edges.columns

    def test_empty_adjacency_data_handling(self, sample_crs: str) -> None:
        """Test handling of empty adjacency data in place-to-place graphs."""
        # Create two non-adjacent polygons to test empty adjacency scenario
        non_adjacent_polys = gpd.GeoDataFrame(
            {"place_id": [1, 2], "enclosure_index": [1, 2]},
            geometry=[
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),  # First polygon
                Polygon([(10, 10), (11, 10), (11, 11), (10, 11)]),  # Far away polygon
            ],
            crs=sample_crs,
        )

        nodes, edges = place_to_place_graph(non_adjacent_polys, group_col="enclosure_index")
        # Should handle empty adjacency data gracefully
        _assert_output_structure(nodes, edges)
        assert len(nodes) == 2
        assert edges.empty

    def test_multiindex_edge_case_coverage(self, sample_crs: str) -> None:
        """Test MultiIndex edge cases in graph processing."""
        # Create a simple tessellation that will test MultiIndex handling
        simple_polys = gpd.GeoDataFrame(
            {"place_id": [1, 2]},
            geometry=[
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(1, 0), (2, 0), (2, 1), (1, 1)]),  # Adjacent polygon
            ],
            crs=sample_crs,
        )

        # Test with and without group column to cover different MultiIndex scenarios
        nodes1, edges1 = place_to_place_graph(simple_polys)
        nodes2, edges2 = place_to_place_graph(simple_polys, group_col=None)

        _assert_output_structure(nodes1, edges1)
        _assert_output_structure(nodes2, edges2)

    @pytest.mark.parametrize("as_nx", [False, True])
    def test_place_adjacency_deduplicates_joined_places_without_edges(self, as_nx: bool) -> None:
        """A join cannot reintroduce duplicate node IDs in an empty topology."""
        places = gpd.GeoDataFrame(
            {"place_id": ["west", "west", "east"]},
            geometry=[
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(3, 0), (4, 0), (4, 1), (3, 1)]),
            ],
            crs=3857,
        )
        if as_nx:
            with pytest.warns(DeprecationWarning, match="as_nx"):
                graph = place_to_place_graph(places, as_nx=True)
            assert isinstance(graph, nx.Graph)
            assert len(graph) == 2
            assert graph.number_of_edges() == 0
            assert {data["place_id"] for _, data in graph.nodes(data=True)} == {"west", "east"}
        else:
            nodes, edges = place_to_place_graph(places)
            assert list(nodes["place_id"]) == ["west", "east"]
            assert edges.empty

            single_nodes, single_edges = place_to_place_graph(places.iloc[:2])
            assert list(single_nodes["place_id"]) == ["west"]
            assert single_edges.empty


class TestPlaceToMovementGraph:
    """Tests for ``place_to_movement_graph``."""

    def test_place_to_movement_respects_max_connection_distance(
        self,
        sample_crs: str,
    ) -> None:
        """Fallback connections farther than max_connection_distance are not created."""
        place_gdf = gpd.GeoDataFrame(
            {"place_id": ["near", "far"]},
            geometry=[
                Polygon([(0, 1), (2, 1), (2, 3), (0, 3)]),  # 1 m from the segment
                Polygon([(0, 100), (2, 100), (2, 102), (0, 102)]),  # 100 m from the segment
            ],
            crs=sample_crs,
        )
        movement_gdf = gpd.GeoDataFrame(
            {"movement_id": [0]},
            geometry=[LineString([(0, 0), (50, 0)])],
            crs=sample_crs,
        )

        _, edges = place_to_movement_graph(
            place_gdf,
            movement_gdf,
            max_connection_distance=10.0,
        )

        connected = set(edges["place_id"]) if not edges.empty else set()
        assert "near" in connected
        assert "far" not in connected

    def test_place_to_movement_basic(
        self,
        sample_tessellation_gdf: gpd.GeoDataFrame,
        sample_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test basic place-to-movement graph creation."""
        nodes, edges = place_to_movement_graph(sample_tessellation_gdf, sample_segments_gdf)
        _assert_output_structure(nodes, edges)
        _assert_edge_columns(edges, ["place_id", "movement_id"])

    def test_place_to_movement_networkx(
        self,
        sample_tessellation_gdf: gpd.GeoDataFrame,
        sample_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """Test place-to-movement NetworkX conversion."""
        graph = place_to_movement_graph(sample_tessellation_gdf, sample_segments_gdf, as_nx=True)
        assert_valid_nx_graph(graph)

    @pytest.mark.parametrize("tolerance", [1e-6, 1e-3, 0.1, 1.0])
    def test_place_to_movement_tolerance(
        self,
        sample_tessellation_gdf: gpd.GeoDataFrame,
        sample_segments_gdf: gpd.GeoDataFrame,
        tolerance: float,
    ) -> None:
        """Test place-to-movement with different tolerance values."""
        nodes, edges = place_to_movement_graph(
            sample_tessellation_gdf,
            sample_segments_gdf,
            tolerance=tolerance,
        )
        _assert_output_structure(nodes, edges)

    def test_place_to_movement_missing_id_columns(self, sample_crs: str) -> None:
        """Test error when required ID columns are missing."""
        # Create GeoDataFrames without required ID columns
        place_no_id = gpd.GeoDataFrame(
            geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
            crs=sample_crs,
        )
        movement_no_id = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (2, 0)])],
            crs=sample_crs,
        )

        # Test missing place_id
        with pytest.raises(ValueError, match="Expected ID column 'place_id' not found"):
            place_to_movement_graph(place_no_id, movement_no_id)

        # Test missing movement_id (add place_id but not movement_id)
        place_with_id = place_no_id.copy()
        place_with_id["place_id"] = [1]

        with pytest.raises(ValueError, match="Expected ID column 'movement_id' not found"):
            place_to_movement_graph(place_with_id, movement_no_id)

    def test_place_to_movement_nearest_fallback_for_empty_join_result(
        self,
        sample_crs: str,
    ) -> None:
        """Place spaces missed by dwithin should connect to the nearest movement segment."""
        # Create non-overlapping geometries that won't intersect
        place_gdf = make_grid_polygons_gdf(1, 1, crs=sample_crs)
        place_gdf = place_gdf.reset_index().rename(columns={"id": "place_id"})
        movement_gdf = gpd.GeoDataFrame(
            {"movement_id": [1]},
            geometry=[LineString([(10, 10), (20, 20)])],  # Far away from place geometry
            crs=sample_crs,
        )

        nodes, edges = place_to_movement_graph(place_gdf, movement_gdf, tolerance=0.1)
        assert not edges.empty
        assert set(edges["place_id"]) == set(place_gdf["place_id"])
        assert set(edges["movement_id"]) == {1}
        assert len(nodes) == 2  # Both place and movement nodes combined

    def test_place_to_movement_empty_movement_stays_empty(self, sample_crs: str) -> None:
        """Nearest fallback should not change empty-movement behavior."""
        place_gdf = make_grid_polygons_gdf(1, 1, crs=sample_crs)
        place_gdf = place_gdf.reset_index().rename(columns={"id": "place_id"})
        movement_gdf = gpd.GeoDataFrame({"movement_id": []}, geometry=[], crs=sample_crs)

        nodes, edges = place_to_movement_graph(place_gdf, movement_gdf, tolerance=0.1)

        assert edges.empty
        assert len(nodes) == 1

    def test_place_to_movement_duplicate_edges(
        self,
        sample_tessellation_gdf: gpd.GeoDataFrame,
        sample_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """duplicate_edges=True doubles rows with swapped endpoint columns."""
        _, base_edges = place_to_movement_graph(sample_tessellation_gdf, sample_segments_gdf)
        _, dup_edges = place_to_movement_graph(
            sample_tessellation_gdf, sample_segments_gdf, duplicate_edges=True
        )

        # place and movement ids share the same integer space in the fixtures,
        # so a base pair's reverse may already exist as another connection and
        # the idempotent symmetrization adds no duplicate row for it.
        pairs = set(zip(base_edges["place_id"], base_edges["movement_id"], strict=True))
        expected_pairs = pairs | {(v, u) for u, v in pairs}
        dup_pairs = set(zip(dup_edges["place_id"], dup_edges["movement_id"], strict=True))
        assert dup_pairs == expected_pairs
        assert len(dup_edges) == len(expected_pairs)
        assert len(dup_edges) > len(base_edges)

    def test_barrier_column_handling(
        self,
        sample_tessellation_gdf: gpd.GeoDataFrame,
        segments_gdf_alt_geom: gpd.GeoDataFrame,
    ) -> None:
        """Test handling of alternative barrier columns."""
        nodes, edges = place_to_movement_graph(
            sample_tessellation_gdf,
            segments_gdf_alt_geom,
            primary_barrier_col="barrier_geometry",
        )
        _assert_output_structure(nodes, edges)

    def test_geographic_crs_emits_warning(self) -> None:
        """Distance params are metric, so a geographic CRS input must warn the user.

        Exercised through ``place_to_movement_graph`` because it shares the CRS
        chokepoint (``_ensure_crs_consistency``) with ``morphological_graph`` but
        does not invoke tessellation, which momepy refuses to run on a geographic
        CRS.
        """
        place_gdf = gpd.GeoDataFrame(
            {"place_id": [0]},
            geometry=[Polygon([(0, 0), (0, 0.001), (0.001, 0.001), (0.001, 0)])],
            crs="EPSG:4326",
        )
        movement_gdf = gpd.GeoDataFrame(
            {"movement_id": [10]},
            geometry=[LineString([(0, 0), (0.001, 0.001)])],
            crs="EPSG:4326",
        )

        with pytest.warns(UserWarning, match="geographic CRS"):
            place_to_movement_graph(place_gdf, movement_gdf)

    def test_projected_crs_does_not_emit_geographic_warning(
        self,
        sample_crs: str,
    ) -> None:
        """A projected CRS input must not raise the geographic-CRS warning."""
        place_gdf = gpd.GeoDataFrame(
            {"place_id": [0]},
            geometry=[Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])],
            crs=sample_crs,
        )
        movement_gdf = gpd.GeoDataFrame(
            {"movement_id": [10]},
            geometry=[LineString([(0, 0), (1, 1)])],
            crs=sample_crs,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # Should not raise: inputs are in EPSG:27700 (projected).
            place_to_movement_graph(place_gdf, movement_gdf)

    @pytest.mark.parametrize("typed_barrier", [False, True])
    def test_place_movement_reprojects_secondary_barrier_geometry(
        self, typed_barrier: bool
    ) -> None:
        """The spatial join uses the place CRS for the selected barrier column."""
        place = gpd.GeoDataFrame(
            {"place_id": ["east"]},
            geometry=[
                Polygon([(111300, -10), (111340, -10), (111340, 10), (111300, 10)]),
            ],
            crs=3857,
        )
        degree_line = LineString([(1.0, -0.001), (1.0, 0.001)])
        movement = gpd.GeoDataFrame(
            {"movement_id": ["street"], "barrier": [degree_line]},
            geometry=[degree_line],
            crs=4326,
        )
        if typed_barrier:
            movement["barrier"] = gpd.GeoSeries([degree_line], crs=4326)

        with pytest.warns(RuntimeWarning, match="CRS"):
            _, edges = place_to_movement_graph(
                place, movement, primary_barrier_col="barrier", max_connection_distance=0
            )

        assert list(zip(edges["place_id"], edges["movement_id"], strict=True)) == [
            ("east", "street")
        ]
        assert movement.crs.to_epsg() == 4326
        assert movement.loc[0, "barrier"].equals_exact(degree_line, 0)


class TestMovementToMovementGraph:
    """Tests for ``movement_to_movement_graph``."""

    def test_movement_to_movement_basic(self, sample_segments_gdf: gpd.GeoDataFrame) -> None:
        """Test basic movement-to-movement graph creation."""
        nodes, edges = movement_to_movement_graph(sample_segments_gdf)
        _assert_output_structure(nodes, edges)
        assert nodes.equals(sample_segments_gdf)

    def test_movement_to_movement_networkx(self, sample_segments_gdf: gpd.GeoDataFrame) -> None:
        """Test movement-to-movement NetworkX conversion."""
        graph = movement_to_movement_graph(sample_segments_gdf, as_nx=True)
        assert_valid_nx_graph(graph)

    def test_movement_to_movement_edge_structure(
        self, sample_segments_gdf: gpd.GeoDataFrame
    ) -> None:
        """Test movement-to-movement edge structure."""
        _nodes, edges = movement_to_movement_graph(sample_segments_gdf)
        _assert_edge_columns(edges, ["from_movement_id", "to_movement_id"])

    def test_movement_to_movement_multiindex_handling(self, sample_crs: str) -> None:
        """Test movement-to-movement graph with MultiIndex scenarios."""
        # Create segments with MultiIndex to test line 702-708
        segments_data = []
        for i in range(3):
            line = LineString([(i, 0), (i + 1, 0)])
            segments_data.append(line)

        segments_gdf = gpd.GeoDataFrame(
            {"segment_id": range(len(segments_data))},
            geometry=segments_data,
            crs=sample_crs,
        )

        # Set a MultiIndex to trigger the MultiIndex handling code
        segments_gdf = segments_gdf.set_index([segments_gdf.index, "segment_id"])

        nodes, edges = movement_to_movement_graph(segments_gdf)
        _assert_output_structure(nodes, edges)

    def test_movement_to_movement_duplicate_edges(
        self, sample_segments_gdf: gpd.GeoDataFrame
    ) -> None:
        """duplicate_edges=True doubles rows with swapped movement id columns."""
        _, base_edges = movement_to_movement_graph(sample_segments_gdf)
        _, dup_edges = movement_to_movement_graph(sample_segments_gdf, duplicate_edges=True)

        assert len(dup_edges) == 2 * len(base_edges)
        pairs = set(zip(base_edges["from_movement_id"], base_edges["to_movement_id"], strict=True))
        dup_pairs = set(
            zip(dup_edges["from_movement_id"], dup_edges["to_movement_id"], strict=True)
        )
        assert dup_pairs == pairs | {(v, u) for u, v in pairs}

    def test_movement_graph_without_movement_id_does_not_mutate_input(
        self,
        sample_segments_gdf: gpd.GeoDataFrame,
    ) -> None:
        """The edge-id fallback write happens on a copy, not on the input."""
        segments = sample_segments_gdf.drop(columns=["movement_id"])
        segments_before = segments.copy(deep=True)

        movement_to_movement_graph(segments)

        assert_geodataframe_equal(segments, segments_before)


@pytest.mark.parametrize(
    "call",
    [
        lambda tess, _segs, **kw: place_to_place_graph(tess, **kw),
        place_to_movement_graph,
        lambda _tess, segs, **kw: movement_to_movement_graph(segs, **kw),
    ],
    ids=["place_to_place", "place_to_movement", "movement_to_movement"],
)
def test_duplicate_edges_rejects_as_nx(
    sample_tessellation_gdf: gpd.GeoDataFrame,
    small_segments_gdf: gpd.GeoDataFrame,
    call: Callable[..., object],
) -> None:
    """duplicate_edges=True with as_nx=True raises ValueError."""
    with pytest.raises(ValueError, match="not supported with as_nx=True"):
        call(sample_tessellation_gdf, small_segments_gdf, as_nx=True, duplicate_edges=True)


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (morphological_graph, ("not_gdf", "sample_segments_gdf")),
        (morphological_graph, ("sample_buildings_gdf", "not_gdf")),
        (place_to_place_graph, ("not_gdf",)),
        (place_to_movement_graph, ("not_gdf", "sample_segments_gdf")),
        (place_to_movement_graph, ("sample_tessellation_gdf", "not_gdf")),
        (movement_to_movement_graph, ("not_gdf",)),
    ],
)
def test_invalid_input_types(
    function: Callable[..., Any],
    args: tuple[str, ...],
    request: pytest.FixtureRequest,
) -> None:
    """Test all functions with invalid input types."""
    # Resolve fixture names to actual objects
    resolved_args = []
    for arg in args:
        if arg == "not_gdf":
            resolved_args.append("not a geodataframe")
        else:
            resolved_args.append(request.getfixturevalue(arg))

    with pytest.raises(TypeError):
        function(*resolved_args)


def test_empty_input_handling(empty_gdf: gpd.GeoDataFrame) -> None:
    """Test all functions handle empty inputs gracefully."""
    # Test each function with appropriate empty inputs
    functions_and_args: list[tuple[Callable[..., Any], tuple[gpd.GeoDataFrame, ...]]] = [
        (place_to_place_graph, (empty_gdf,)),
        (place_to_movement_graph, (empty_gdf, empty_gdf)),
        (movement_to_movement_graph, (empty_gdf,)),
        (morphological_graph, (empty_gdf, empty_gdf)),
    ]

    for func, args in functions_and_args:
        nodes, edges = func(*args)
        _assert_empty_output(nodes, edges)


def test_pairwise_graph_functions_do_not_mutate_inputs(
    sample_tessellation_gdf: gpd.GeoDataFrame,
    sample_segments_gdf: gpd.GeoDataFrame,
) -> None:
    """place/movement pairwise builders leave their inputs untouched."""
    tessellation_before = sample_tessellation_gdf.copy(deep=True)
    segments_before = sample_segments_gdf.copy(deep=True)

    place_to_place_graph(sample_tessellation_gdf)
    place_to_movement_graph(sample_tessellation_gdf, sample_segments_gdf)
    movement_to_movement_graph(sample_segments_gdf)

    assert_geodataframe_equal(sample_tessellation_gdf, tessellation_before)
    assert_geodataframe_equal(sample_segments_gdf, segments_before)


@pytest.mark.parametrize("barrier_kind", ["object", "source-crs", "target-crs"])
@pytest.mark.parametrize("multi_distance", [False, True])
def test_morphology_reprojects_secondary_barriers(
    small_buildings_gdf: gpd.GeoDataFrame,
    small_segments_gdf: gpd.GeoDataFrame,
    barrier_kind: str,
    multi_distance: bool,
) -> None:
    """Mixed-CRS inputs match an explicitly projected full-pipeline reference."""
    buildings = small_buildings_gdf.to_crs(3857)
    segments = small_segments_gdf.to_crs(4326)
    projector = Transformer.from_crs(4326, 3857, always_xy=True)
    reference = gpd.GeoDataFrame(
        segments.drop(columns="geometry"),
        geometry=[
            transform(line, projector.transform, interleaved=False) for line in segments.geometry
        ],
        crs=3857,
    )
    reference["barrier"] = reference.geometry.copy()
    barrier = segments.geometry.copy()
    if barrier_kind == "object":
        segments["barrier"] = list(barrier)
    elif barrier_kind == "target-crs":
        segments["barrier"] = reference.geometry.copy()
    else:
        segments["barrier"] = barrier
    before = segments.copy(deep=True)
    buildings_before = buildings.copy(deep=True)
    if multi_distance:
        center = gpd.GeoSeries([reference.geometry.iloc[0].centroid], crs=3857)
        expected = morphological_graphs(
            buildings,
            reference,
            [50.0, 100.0],
            center_point=center,
            primary_barrier_col="barrier",
            tessellation_n_jobs=1,
        )
        actual = morphological_graphs(
            buildings,
            segments,
            [50.0, 100.0],
            center_point=center,
            primary_barrier_col="barrier",
            tessellation_n_jobs=1,
        )
    else:
        expected = {
            0.0: morphological_graph(
                buildings, reference, primary_barrier_col="barrier", tessellation_n_jobs=1
            )
        }
        actual = {
            0.0: morphological_graph(
                buildings, segments, primary_barrier_col="barrier", tessellation_n_jobs=1
            )
        }
    for distance, (expected_nodes, expected_edges) in expected.items():
        nodes, edges = actual[distance]
        assert not expected_nodes["place"].empty
        assert not expected_edges[("place", "faced_to", "movement")].empty
        for key, frame in expected_nodes.items():
            assert_geodataframe_equal(nodes[key], frame, check_less_precise=True)
        for key, frame in expected_edges.items():
            assert_geodataframe_equal(edges[key], frame, check_less_precise=True)
    assert_geodataframe_equal(segments, before)
    assert_geodataframe_equal(buildings, buildings_before)


def test_morphology_as_nx_warning(small_segments_gdf: gpd.GeoDataFrame) -> None:
    """Nested morphology calls leave an omitted as_nx silent."""
    places = make_grid_polygons_gdf(2, 2, crs=small_segments_gdf.crs).reset_index(drop=True)
    places["place_id"] = places.index
    assert_as_nx_deprecation(morphological_graph, places, small_segments_gdf)
    assert_as_nx_deprecation(place_to_place_graph, places)
    assert_as_nx_deprecation(place_to_movement_graph, places, small_segments_gdf)
    assert_as_nx_deprecation(movement_to_movement_graph, small_segments_gdf)
    assert_as_nx_deprecation(segments_to_graph, small_segments_gdf)
