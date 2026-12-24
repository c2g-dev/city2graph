"""Tests for the metapath module."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csgraph
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.geometry import Polygon

from city2graph.metapath import add_metapaths
from city2graph.metapath import add_metapaths_by_weight
from city2graph.utils import gdf_to_nx

METAPATH = [("building", "connects_to", "road"), ("road", "links_to", "road")]
RESULT_KEY = ("building", "metapath_0", "road")

WeightGraphData = tuple[dict[str, gpd.GeoDataFrame], dict[tuple[str, str, str], gpd.GeoDataFrame]]


@pytest.fixture
def sample_weight_graph_data() -> tuple[
    dict[str, gpd.GeoDataFrame], dict[tuple[str, str, str], gpd.GeoDataFrame]
]:
    """Small heterogeneous graph tailored for add_metapaths_by_weight tests."""
    buildings = gpd.GeoDataFrame(
        {
            "geometry": [Point(0, 0), Point(10, 0), Point(20, 0)],
            "node_type": "building",
        },
        index=[1, 2, 3],
        crs="EPSG:4326",
    )

    streets = gpd.GeoDataFrame(
        {
            "geometry": [Point(0, 1), Point(10, 1), Point(20, 1)],
            "node_type": "street",
        },
        index=[101, 102, 103],
        crs="EPSG:4326",
    )

    nodes_dict = {"building": buildings, "street": streets}

    b_s_edges = gpd.GeoDataFrame(
        {
            "weight": [1.0, 1.0, 1.0],
            "edge_type": "access",
            "geometry": [
                LineString([(0, 0), (0, 1)]),
                LineString([(10, 0), (10, 1)]),
                LineString([(20, 0), (20, 1)]),
            ],
        },
        index=pd.MultiIndex.from_tuples([(1, 101), (2, 102), (3, 103)]),
        crs="EPSG:4326",
    )

    s_b_edges = gpd.GeoDataFrame(
        {
            "weight": [1.0, 1.0, 1.0],
            "edge_type": "access",
            "geometry": [
                LineString([(0, 1), (0, 0)]),
                LineString([(10, 1), (10, 0)]),
                LineString([(20, 1), (20, 0)]),
            ],
        },
        index=pd.MultiIndex.from_tuples([(101, 1), (102, 2), (103, 3)]),
        crs="EPSG:4326",
    )

    s_s_edges = gpd.GeoDataFrame(
        {
            "weight": [10.0, 10.0],
            "edge_type": "road",
            "geometry": [
                LineString([(0, 1), (10, 1)]),
                LineString([(10, 1), (20, 1)]),
            ],
        },
        index=pd.MultiIndex.from_tuples([(101, 102), (102, 103)]),
        crs="EPSG:4326",
    )

    s_s_edges_rev = gpd.GeoDataFrame(
        {
            "weight": [10.0, 10.0],
            "edge_type": "road",
            "geometry": [
                LineString([(10, 1), (0, 1)]),
                LineString([(20, 1), (10, 1)]),
            ],
        },
        index=pd.MultiIndex.from_tuples([(102, 101), (103, 102)]),
        crs="EPSG:4326",
    )

    edges_dict = {
        ("building", "access", "street"): b_s_edges,
        ("street", "access", "building"): s_b_edges,
        ("street", "road", "street"): s_s_edges,
        ("street", "road_rev", "street"): s_s_edges_rev,
    }

    return nodes_dict, edges_dict


class TestAddMetapaths:
    """Tests for ``add_metapaths``."""

    @pytest.mark.parametrize("aggregation", ["sum", "mean"])
    @pytest.mark.parametrize("attribute_dtype", [float, str])
    @pytest.mark.parametrize(
        "attributes", [["cost"], ["cost", "src_1", "dst_1", "cost_step1", "hop_src", "hop_dst"]]
    )
    def test_branching_paths_compose_exact_attributes(
        self, aggregation: str, attribute_dtype: type, attributes: list[str]
    ) -> None:
        """Reconverging paths retain counts, attributes and endpoint ordering."""
        sizes = [1, 20, 1, 20, 1]
        nodes = {
            str(i): gpd.GeoDataFrame(geometry=[Point(j, i) for j in range(n)], crs=3857)
            for i, n in enumerate(sizes)
        }
        edges = {}
        sequence = []
        for step in range(4):
            pairs = [(u, v) for u in range(sizes[step]) for v in range(sizes[step + 1])]
            key = (str(step), "link", str(step + 1))
            sequence.append(key)
            edges[key] = gpd.GeoDataFrame(
                {
                    attr: np.full(len(pairs), step + 1).astype(attribute_dtype)
                    for attr in attributes
                },
                geometry=[None] * len(pairs),
                index=pd.MultiIndex.from_tuples(pairs, names=["u", "v"]),
                crs=3857,
            )
        _, result = add_metapaths(
            nodes=nodes,
            edges=edges,
            sequence=sequence,
            directed=True,
            edge_attr=attributes,
            edge_attr_agg=aggregation,
        )
        output = result[("0", "metapath_0", "4")]
        assert list(output.index) == [(0, 0)]
        assert output.iloc[0]["weight"] == 400
        for attr in attributes:
            assert output.iloc[0][attr] == (4000 if aggregation == "sum" else 2.5)
        assert output.index.names == ["u", "v"]

    @pytest.mark.parametrize("attribute", [None, "cost"])
    def test_disconnected_metapath_stops_before_later_id_type_mismatch(
        self, attribute: str | None
    ) -> None:
        """A disconnected prefix keeps the empty schema without joining later hops."""
        nodes = {str(i): gpd.GeoDataFrame(geometry=[Point(i, 0)], crs=3857) for i in range(4)}
        sequence = [(str(i), "link", str(i + 1)) for i in range(3)]
        edges = {
            key: gpd.GeoDataFrame(
                {"cost": [1]},
                geometry=[None],
                index=pd.MultiIndex.from_tuples([pair], names=["u", "v"]),
                crs=3857,
            )
            for key, pair in zip(sequence, [(0, 1), (2, "x"), (0, 0)], strict=True)
        }
        _, result = add_metapaths(
            nodes=nodes, edges=edges, sequence=sequence, directed=True, edge_attr=attribute
        )
        output = result[("0", "metapath_0", "3")]
        assert output.empty
        assert output.index.names == ["u", "v"]
        assert list(output.columns) == ["weight", *([attribute] if attribute else []), "geometry"]
        assert output.crs == nodes["0"].crs

    @pytest.mark.parametrize("aggregation", ["sum", "mean"])
    @pytest.mark.parametrize(
        ("costs", "expected_sum", "expected_mean"),
        [([np.nan, 2.0], 4.0, 1.25), ([float(2**53), -float(2**53)], 1.0, 0.25)],
    )
    def test_directed_metapath_preserves_pathwise_numeric_reduction(
        self, aggregation: str, costs: list[float], expected_sum: float, expected_mean: float
    ) -> None:
        """Missing-value means and cancelling large sums retain pathwise semantics."""
        nodes = {
            str(i): gpd.GeoDataFrame(geometry=[Point(j, i) for j in range(n)], crs=3857)
            for i, n in enumerate([1, 2, 1])
        }
        sequence = [("0", "link", "1"), ("1", "link", "2")]
        edges = {
            sequence[0]: gpd.GeoDataFrame(
                {"cost": costs},
                geometry=[None, None],
                index=pd.MultiIndex.from_tuples([(0, 0), (0, 1)]),
                crs=3857,
            ),
            sequence[1]: gpd.GeoDataFrame(
                {"cost": [1.0, 1.0]},
                geometry=[None, None],
                index=pd.MultiIndex.from_tuples([(0, 0), (1, 0)]),
                crs=3857,
            ),
        }
        _, result = add_metapaths(
            nodes=nodes,
            edges=edges,
            sequence=sequence,
            directed=True,
            edge_attr="cost",
            edge_attr_agg=aggregation,
        )
        output = result[("0", "metapath_0", "2")]
        assert list(output.index) == [(0, 0)]
        assert output.iloc[0]["weight"] == 2
        assert output.iloc[0]["cost"] == (expected_sum if aggregation == "sum" else expected_mean)

    @pytest.mark.parametrize(
        ("aggregation", "values", "expected"),
        [
            pytest.param("sum", [10.0, 20.0, 30.0, 5.0], [15.0, 25.0], id="sum"),
            pytest.param("mean", [10.0, 20.0, 30.0, 5.0], [7.5, 12.5], id="mean"),
            pytest.param(np.nanmax, [10.0, 20.0, 30.0, 5.0], [10.0, 20.0], id="callable"),
            pytest.param(np.nanmax, [np.nan] * 4, [np.nan] * 2, id="callable-all-nan"),
        ],
    )
    def test_add_metapaths_basic_aggregations(
        self,
        aggregation: object,
        values: list[float],
        expected: list[float],
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Each two-hop path preserves its endpoints, count and aggregate value."""
        edges_with_attr = {key: frame.copy() for key, frame in sample_hetero_edges_dict.items()}
        edges_with_attr[METAPATH[0]]["travel_time"] = values[:3]
        edges_with_attr[METAPATH[1]]["travel_time"] = values[3:]
        nodes, edges = add_metapaths(
            (sample_hetero_nodes_dict, edges_with_attr),
            sequence=METAPATH,
            edge_attr="travel_time",
            edge_attr_agg=aggregation,
        )
        result = edges[RESULT_KEY].sort_index()
        assert nodes is sample_hetero_nodes_dict
        # Only r1 -> r2 is supplied, so b3 -> r2 cannot complete this sequence.
        assert list(result.index) == [("b1", "r2"), ("b2", "r2")]
        assert result["weight"].tolist() == [1, 1]
        assert pd.api.types.is_integer_dtype(result["weight"].dtype)
        np.testing.assert_allclose(result["travel_time"], expected, equal_nan=True)
        assert result.crs == sample_hetero_nodes_dict["building"].crs
        for (source, target), geometry in result.geometry.items():
            expected_geometry = LineString(
                [
                    sample_hetero_nodes_dict["building"].loc[source, "geometry"],
                    sample_hetero_nodes_dict["road"].loc[target, "geometry"],
                ]
            )
            assert geometry.equals(expected_geometry)

    def test_add_metapaths_edge_attr_list(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Passing ``edge_attr`` as a list should aggregate each requested column."""
        edges_with_attr = {k: v.copy() for k, v in sample_hetero_edges_dict.items()}
        for gdf in edges_with_attr.values():
            gdf["travel_time"] = 1.0

        _, edges_out = add_metapaths(
            (sample_hetero_nodes_dict, edges_with_attr),
            sequence=METAPATH,
            edge_attr=["travel_time"],
            edge_attr_agg="sum",
        )

        result = edges_out[RESULT_KEY]
        assert "travel_time" in result.columns
        assert result["travel_time"].to_dict() == {
            ("b1", "r2"): 2.0,
            ("b2", "r2"): 2.0,
        }

    @pytest.mark.parametrize("mode", ["as_nx", "networkx_input", "metadata_merge"])
    def test_add_metapaths_return_formats(
        self,
        mode: str,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Cover return as NetworkX, accepting NX input, and metadata merge behavior."""
        edges_with_attr = {k: v.copy() for k, v in sample_hetero_edges_dict.items()}
        for ek in list(edges_with_attr):
            edges_with_attr[ek]["travel_time"] = 1.0

        if mode == "as_nx":
            g = add_metapaths(
                (sample_hetero_nodes_dict, edges_with_attr),
                sequence=METAPATH,
                edge_attr="travel_time",
                edge_attr_agg="sum",
                trace_path=True,
                as_nx=True,
                multigraph=True,
            )
            assert isinstance(g, nx.MultiGraph)
            assert RESULT_KEY in g.graph.get("metapath_dict", {})
        elif mode == "networkx_input":
            hetero_graph = gdf_to_nx(
                nodes=sample_hetero_nodes_dict, edges=sample_hetero_edges_dict, multigraph=True
            )
            _, edges_out = add_metapaths(hetero_graph, sequence=METAPATH)
            assert RESULT_KEY in edges_out
        else:

            def fake_gdf_to_nx(*_a: object, **_k: object) -> nx.Graph:
                g = nx.MultiGraph()
                g.graph["metapath_dict"] = {"legacy": {"tag": 1}}
                return g

            monkeypatch.setattr("city2graph.metapath.gdf_to_nx", fake_gdf_to_nx)
            g = add_metapaths(
                (sample_hetero_nodes_dict, sample_hetero_edges_dict),
                sequence=METAPATH,
                as_nx=True,
                multigraph=True,
            )
            assert isinstance(g, nx.MultiGraph)
            assert "legacy" in g.graph["metapath_dict"]

    def test_add_metapaths_index_name_fallback(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Unnamed hop indices should fall back to sensible identifiers."""
        edges_no_names = {k: v.copy() for k, v in sample_hetero_edges_dict.items()}
        for gdf in edges_no_names.values():
            gdf.index = gdf.index.set_names([None, None])

        _, edges_out = add_metapaths(
            (sample_hetero_nodes_dict, edges_no_names),
            sequence=METAPATH,
        )

        result = edges_out[RESULT_KEY]
        assert result.index.names == ["building_id", "road_id"]

    def test_add_metapaths_nx_edges_none(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When ``nx_to_gdf`` returns ``None`` for edges, it should normalise to {}."""
        hetero_graph = gdf_to_nx(
            nodes=sample_hetero_nodes_dict,
            edges=sample_hetero_edges_dict,
            multigraph=True,
        )

        monkeypatch.setattr(
            "city2graph.metapath.nx_to_gdf",
            lambda _g: (sample_hetero_nodes_dict, None),
        )

        nodes_out, edges_out = add_metapaths(hetero_graph, sequence=METAPATH)
        assert nodes_out is sample_hetero_nodes_dict
        assert edges_out == {}

    def test_add_metapaths_nx_edges_wrong_type(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Non-dict edge data from ``nx_to_gdf`` should raise ``TypeError``."""
        hetero_graph = gdf_to_nx(
            nodes=sample_hetero_nodes_dict,
            edges=sample_hetero_edges_dict,
            multigraph=True,
        )

        monkeypatch.setattr(
            "city2graph.metapath.nx_to_gdf",
            lambda _g: (sample_hetero_nodes_dict, [1, 2, 3]),
        )

        with pytest.raises(TypeError, match="typed edges"):
            add_metapaths(hetero_graph, sequence=METAPATH)

    @pytest.mark.parametrize("early", ["empty_metapaths", "empty_edges", "raw_edges_none"])
    def test_add_metapaths_input_normalization(
        self,
        early: str,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Validate early-return normalization paths for empty inputs and None edges."""
        if early == "empty_metapaths":
            nodes_out, edges_out = add_metapaths(
                (sample_hetero_nodes_dict, sample_hetero_edges_dict), sequence=[]
            )
            assert nodes_out is sample_hetero_nodes_dict
            assert edges_out is sample_hetero_edges_dict
        elif early == "empty_edges":
            nodes_out, edges_out = add_metapaths((sample_hetero_nodes_dict, {}), sequence=METAPATH)
            assert nodes_out is sample_hetero_nodes_dict
            assert edges_out == {}
        else:
            nodes_out, edges_out = add_metapaths(
                (sample_hetero_nodes_dict, None), sequence=METAPATH
            )
            assert nodes_out is sample_hetero_nodes_dict
            assert edges_out == {}

    @pytest.mark.parametrize(
        "direction_case", ["directed_true", "reverse_lookup", "edge_type_missing_directed"]
    )
    def test_add_metapaths_edge_direction_and_lookup(
        self,
        direction_case: str,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Check directed lookup, reverse fallback, and directed missing-edge error."""
        if direction_case == "directed_true":
            _, edges_out = add_metapaths(
                (sample_hetero_nodes_dict, sample_hetero_edges_dict),
                sequence=METAPATH,
                directed=True,
            )
            assert RESULT_KEY in edges_out
        elif direction_case == "reverse_lookup":
            mp_rev = [("road", "connects_to", "building"), ("building", "connects_to", "road")]
            _, edges_rev = add_metapaths(
                (sample_hetero_nodes_dict, sample_hetero_edges_dict),
                sequence=mp_rev,
                directed=False,
            )
            assert ("road", "metapath_0", "road") in edges_rev
        else:
            bad_mp = [("x", "y", "z"), ("z", "y", "x")]
            with pytest.raises(KeyError, match=r"Edge type .* not found"):
                add_metapaths(
                    (sample_hetero_nodes_dict, sample_hetero_edges_dict),
                    sequence=bad_mp,
                    directed=True,
                )

    def test_add_metapaths_undirected_deduplicates_mirrored_paths(self) -> None:
        """Undirected metapaths should not materialize mirrored terminal pairs twice."""
        buildings = gpd.GeoDataFrame(
            {
                "geometry": [Point(0, 0), Point(10, 0)],
                "node_type": "building",
            },
            index=[1, 2],
            crs="EPSG:4326",
        )
        streets = gpd.GeoDataFrame(
            {
                "geometry": [Point(0, 1), Point(10, 1)],
                "node_type": "street",
            },
            index=[101, 102],
            crs="EPSG:4326",
        )
        nodes = {"building": buildings, "street": streets}
        edges = {
            ("building", "access", "street"): gpd.GeoDataFrame(
                {
                    "edge_type": "access",
                    "geometry": [
                        LineString([(0, 0), (0, 1)]),
                        LineString([(10, 0), (10, 1)]),
                    ],
                },
                index=pd.MultiIndex.from_tuples([(1, 101), (2, 102)]),
                crs="EPSG:4326",
            ),
            ("street", "access", "building"): gpd.GeoDataFrame(
                {
                    "edge_type": "access",
                    "geometry": [
                        LineString([(0, 1), (0, 0)]),
                        LineString([(10, 1), (10, 0)]),
                    ],
                },
                index=pd.MultiIndex.from_tuples([(101, 1), (102, 2)]),
                crs="EPSG:4326",
            ),
            ("street", "road", "street"): gpd.GeoDataFrame(
                {
                    "edge_type": "road",
                    "geometry": [
                        LineString([(0, 1), (10, 1)]),
                        LineString([(10, 1), (0, 1)]),
                    ],
                },
                index=pd.MultiIndex.from_tuples([(101, 102), (102, 101)]),
                crs="EPSG:4326",
            ),
        }
        sequence = [
            ("building", "access", "street"),
            ("street", "road", "street"),
            ("street", "access", "building"),
        ]
        relation = ("building", "metapath_0", "building")

        _, undirected_edges = add_metapaths((nodes, edges), sequence=sequence, directed=False)
        undirected_pairs = set(undirected_edges[relation].index.tolist())
        assert undirected_pairs == {(1, 2)}
        assert undirected_edges[relation].loc[(1, 2), "weight"] == 1

        _, directed_edges = add_metapaths((nodes, edges), sequence=sequence, directed=True)
        directed_pairs = set(directed_edges[relation].index.tolist())
        assert directed_pairs == {(1, 2), (2, 1)}

    @pytest.mark.parametrize("directed", [True, False])
    def test_add_metapaths_three_hop_duplicate_routes(self, directed: bool) -> None:
        """Three-hop metapaths count duplicate intermediate routes and reduce attributes."""
        buildings = gpd.GeoDataFrame(
            {"geometry": [Point(0, 0), Point(30, 0)], "node_type": "building"},
            index=[1, 2],
            crs="EPSG:4326",
        )
        streets = gpd.GeoDataFrame(
            {
                "geometry": [Point(0, 1), Point(10, 1), Point(0, 2), Point(10, 2)],
                "node_type": "street",
            },
            index=[101, 102, 103, 104],
            crs="EPSG:4326",
        )
        nodes = {"building": buildings, "street": streets}
        edges = {
            ("building", "access", "street"): gpd.GeoDataFrame(
                {
                    "travel_time": [10.0, 40.0],
                    "geometry": [
                        LineString([(0, 0), (0, 1)]),
                        LineString([(0, 0), (0, 2)]),
                    ],
                },
                index=pd.MultiIndex.from_tuples([(1, 101), (1, 103)]),
                crs="EPSG:4326",
            ),
            ("street", "road", "street"): gpd.GeoDataFrame(
                {
                    "travel_time": [20.0, 50.0],
                    "geometry": [
                        LineString([(0, 1), (10, 1)]),
                        LineString([(0, 2), (10, 2)]),
                    ],
                },
                index=pd.MultiIndex.from_tuples([(101, 102), (103, 104)]),
                crs="EPSG:4326",
            ),
            ("street", "access", "building"): gpd.GeoDataFrame(
                {
                    "travel_time": [30.0, 60.0],
                    "geometry": [
                        LineString([(10, 1), (30, 0)]),
                        LineString([(10, 2), (30, 0)]),
                    ],
                },
                index=pd.MultiIndex.from_tuples([(102, 2), (104, 2)]),
                crs="EPSG:4326",
            ),
        }
        sequence = [
            ("building", "access", "street"),
            ("street", "road", "street"),
            ("street", "access", "building"),
        ]
        relation = ("building", "metapath_0", "building")

        _, edges_out = add_metapaths(
            (nodes, edges),
            sequence=sequence,
            edge_attr="travel_time",
            edge_attr_agg=np.nanmax,
            directed=directed,
        )

        result = edges_out[relation]
        # Two distinct routes (via 101-102 and via 103-104) between the same pair.
        assert result.loc[(1, 2), "weight"] == 2
        # Per-path maxima are 30 (route one) and 60 (route two); nanmax across paths.
        assert result.loc[(1, 2), "travel_time"] == 60.0

    def test_add_metapaths_undirected_parallel_edges_extra_index_level(self) -> None:
        """Parallel edges on a three-level MultiIndex keep distinct undirected paths."""
        buildings = gpd.GeoDataFrame(
            {"geometry": [Point(0, 0), Point(10, 0)], "node_type": "building"},
            index=[1, 2],
            crs="EPSG:4326",
        )
        streets = gpd.GeoDataFrame(
            {"geometry": [Point(0, 1), Point(10, 1)], "node_type": "street"},
            index=[101, 102],
            crs="EPSG:4326",
        )
        nodes = {"building": buildings, "street": streets}
        edges = {
            ("building", "access", "street"): gpd.GeoDataFrame(
                {
                    "geometry": [
                        LineString([(0, 0), (0, 1)]),
                        LineString([(10, 0), (10, 1)]),
                    ],
                },
                index=pd.MultiIndex.from_tuples([(1, 101), (2, 102)]),
                crs="EPSG:4326",
            ),
            ("street", "road", "street"): gpd.GeoDataFrame(
                {
                    "geometry": [
                        LineString([(0, 1), (10, 1)]),
                        LineString([(0, 1), (5, 2), (10, 1)]),
                        LineString([(10, 1), (0, 1)]),
                    ],
                },
                index=pd.MultiIndex.from_tuples(
                    [(101, 102, "a"), (101, 102, "b"), (102, 101, "a")]
                ),
                crs="EPSG:4326",
            ),
            ("street", "access", "building"): gpd.GeoDataFrame(
                {
                    "geometry": [
                        LineString([(0, 1), (0, 0)]),
                        LineString([(10, 1), (10, 0)]),
                    ],
                },
                index=pd.MultiIndex.from_tuples([(101, 1), (102, 2)]),
                crs="EPSG:4326",
            ),
        }
        sequence = [
            ("building", "access", "street"),
            ("street", "road", "street"),
            ("street", "access", "building"),
        ]
        relation = ("building", "metapath_0", "building")

        _, edges_out = add_metapaths((nodes, edges), sequence=sequence, directed=False)

        result = edges_out[relation]
        # Parallel edges "a" and "b" are distinct paths, while the mirrored
        # traversal of edge "a" collapses onto its forward counterpart.
        assert set(result.index.tolist()) == {(1, 2)}
        assert result.loc[(1, 2), "weight"] == 2

    @pytest.mark.parametrize(
        "join_case", ["empty_hop", "disjoint", "nan_sources", "index_normalization"]
    )
    def test_add_metapaths_join_and_index_cases(
        self,
        join_case: str,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Cover empty hop, disjoint joins, NaN sources, and index name normalization."""
        if join_case == "empty_hop":
            edges_empty = {k: v.copy() for k, v in sample_hetero_edges_dict.items()}
            edges_empty[("road", "links_to", "road")] = (
                edges_empty[("road", "links_to", "road")].head(0).copy()
            )
            nodes = {"road": sample_hetero_nodes_dict["road"]}
            _, edges_out = add_metapaths((nodes, edges_empty), sequence=METAPATH)
            res = edges_out[RESULT_KEY]
            assert res.empty
            assert res.crs == sample_hetero_nodes_dict["road"].crs
        elif join_case == "disjoint":
            edges_disjoint = {k: v.copy() for k, v in sample_hetero_edges_dict.items()}
            rl = edges_disjoint[("road", "links_to", "road")].copy()
            # The road->road fixture has a single row; replace its index with a
            # disjoint pair whose endpoints do not appear in the road nodes
            # fixture so the metapath join produces an empty result.
            rl.index = pd.MultiIndex.from_tuples([("r10", "r11")], names=rl.index.names)
            edges_disjoint[("road", "links_to", "road")] = rl
            _, edges_out = add_metapaths(
                (sample_hetero_nodes_dict, edges_disjoint), sequence=METAPATH
            )
            assert edges_out[RESULT_KEY].empty
        elif join_case == "nan_sources":
            edges_nan = {k: v.copy() for k, v in sample_hetero_edges_dict.items()}
            con = edges_nan[("building", "connects_to", "road")].copy()
            con.index = pd.MultiIndex.from_arrays(
                [np.array([np.nan, np.nan, np.nan]), con.index.get_level_values(1)],
                names=con.index.names,
            )
            edges_nan[("building", "connects_to", "road")] = con
            _, edges_out = add_metapaths((sample_hetero_nodes_dict, edges_nan), sequence=METAPATH)
            assert edges_out[RESULT_KEY].empty
        else:
            edges_named = {k: v.copy() for k, v in sample_hetero_edges_dict.items()}
            e0 = edges_named[("building", "connects_to", "road")]
            e1 = edges_named[("road", "links_to", "road")]
            e0.index = pd.MultiIndex.from_tuples(list(e0.index), names=[1, 2])
            e1.index = pd.MultiIndex.from_tuples(list(e1.index), names=[3, 4])
            edges_named[("building", "connects_to", "road")] = e0
            edges_named[("road", "links_to", "road")] = e1
            _, edges_norm = add_metapaths(
                (sample_hetero_nodes_dict, edges_named), sequence=METAPATH
            )
            res_norm = edges_norm[RESULT_KEY]
            assert all(isinstance(n, str) for n in res_norm.index.names)

    @pytest.mark.parametrize("geom_case", ["geometry_fallback", "safe_linestring_error"])
    def test_add_metapaths_geometry_edge_cases(
        self,
        geom_case: str,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Exercise geometry fallbacks and exception-safe linestring creation."""
        if geom_case == "geometry_fallback":
            nodes_geom = {k: v.copy() for k, v in sample_hetero_nodes_dict.items()}
            nodes_geom["building"].loc["b1", "geometry"] = None
            nodes_geom["building"].loc["b2", "geometry"] = Point()
            nodes_geom["road"].loc["r1", "geometry"] = Polygon(
                [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            )
            _, edges_out = add_metapaths((nodes_geom, sample_hetero_edges_dict), sequence=METAPATH)
            result = edges_out[RESULT_KEY].sort_index()
            assert result["geometry"].isna().any() or result.empty
        else:
            bad_nodes = {k: v.copy() for k, v in sample_hetero_nodes_dict.items()}
            b_first = bad_nodes["building"].index[0]
            bad_nodes["building"].loc[b_first, "geometry"] = Polygon(
                [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
            )
            _, edges_badgeom = add_metapaths(
                (bad_nodes, sample_hetero_edges_dict), sequence=METAPATH
            )
            res_badgeom = edges_badgeom[RESULT_KEY]
            assert res_badgeom["geometry"].isna().any() or res_badgeom.empty

    def test_add_metapaths_tuple_length_error(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Tuple with invalid length should trigger ValueError in normalization."""
        with pytest.raises(ValueError, match="Graph tuple must contain"):
            add_metapaths(
                (sample_hetero_nodes_dict, sample_hetero_edges_dict, {}), sequence=METAPATH
            )

    def test_add_metapaths_nodes_dict_type_error(
        self,
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Non-dict nodes argument should raise TypeError."""
        with pytest.raises(TypeError, match="nodes_dict must be a dictionary"):
            add_metapaths(([1, 2, 3], sample_hetero_edges_dict), sequence=METAPATH)

    def test_add_metapaths_edges_dict_type_error(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
    ) -> None:
        """Non-dict edges argument should raise TypeError."""
        with pytest.raises(TypeError, match="edges_dict must be a dictionary"):
            add_metapaths((sample_hetero_nodes_dict, [1, 2, 3]), sequence=METAPATH)

    def test_add_metapaths_nx_nodes_not_dict(self) -> None:
        """Homogeneous NetworkX graph should fail due to missing typed nodes."""
        g = nx.Graph()
        g.add_node(1, pos=(0.0, 0.0))
        g.add_node(2, pos=(1.0, 1.0))
        g.add_edge(1, 2)
        g.graph["is_hetero"] = False
        g.graph["crs"] = "EPSG:4326"
        with pytest.raises(TypeError, match="requires a heterogeneous graph with typed nodes"):
            add_metapaths(g, sequence=METAPATH)

    def test_add_metapaths_unsupported_input_type(self) -> None:
        """Unsupported input type should raise TypeError in _ensure_hetero_dict."""
        with pytest.raises(TypeError, match="Unsupported graph input type"):
            add_metapaths(12345, sequence=METAPATH)

    def test_add_metapaths_neither_graph_nor_nodes(self) -> None:
        """Test add_metapaths raises error when neither graph nor nodes provided."""
        with pytest.raises(ValueError, match="Either 'graph' or 'nodes'"):
            add_metapaths(sequence=METAPATH)

    def test_add_metapaths_sequence_none(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Test add_metapaths raises ValueError when sequence is None."""
        with pytest.raises(ValueError, match="sequence must be provided"):
            add_metapaths((sample_hetero_nodes_dict, sample_hetero_edges_dict), sequence=None)

    def test_add_metapaths_short_metapath_error(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Metapath shorter than two hops should raise ValueError."""
        with pytest.raises(ValueError, match="at least two edge types"):
            add_metapaths(
                (sample_hetero_nodes_dict, sample_hetero_edges_dict), sequence=[("a", "b", "c")]
            )

    def test_add_metapaths_invalid_index_error(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Edge frame without MultiIndex must raise ValueError in materialization."""
        edges_bad_index = {k: v.copy() for k, v in sample_hetero_edges_dict.items()}

        e0 = edges_bad_index[("building", "connects_to", "road")].reset_index(drop=True)
        edges_bad_index[("building", "connects_to", "road")] = e0
        with pytest.raises(ValueError, match="must have a two-level MultiIndex"):
            add_metapaths((sample_hetero_nodes_dict, edges_bad_index), sequence=METAPATH)

    def test_add_metapaths_missing_edge_attr_error(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Missing edge attribute at hop level should raise KeyError."""
        with pytest.raises(KeyError, match=r"Edge attribute\(s\)"):
            add_metapaths(
                (sample_hetero_nodes_dict, sample_hetero_edges_dict),
                sequence=METAPATH,
                edge_attr="missing_attr",
            )

    def test_add_metapaths_missing_join_attr_error(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Edge attribute missing in some steps should raise KeyError in join reduction."""
        edges_partial_attr = {k: v.copy() for k, v in sample_hetero_edges_dict.items()}
        edges_partial_attr[("building", "connects_to", "road")]["travel_time"] = [1.0] * len(
            edges_partial_attr[("building", "connects_to", "road")]
        )
        with pytest.raises(KeyError, match="missing in metapath steps"):
            add_metapaths(
                (sample_hetero_nodes_dict, edges_partial_attr),
                sequence=METAPATH,
                edge_attr="travel_time",
            )

    @pytest.mark.parametrize(
        ("aggregation", "error", "message"),
        [
            ("median", ValueError, "Unsupported edge_attr_agg"),
            (123, TypeError, "edge_attr_agg must be"),
        ],
    )
    def test_invalid_edge_aggregation(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
        aggregation: str | int,
        error: type[Exception],
        message: str,
    ) -> None:
        """Unknown reducers and non-callable values report distinct input errors."""
        with pytest.raises(error, match=message):
            add_metapaths(
                (sample_hetero_nodes_dict, sample_hetero_edges_dict),
                sequence=METAPATH,
                edge_attr_agg=aggregation,
            )

    def test_add_metapaths_attach_geometry_missing_nodes(
        self,
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
    ) -> None:
        """Missing node GeoDataFrame for start or end types should raise KeyError."""
        nodes_missing = {k: v for k, v in sample_hetero_nodes_dict.items() if k != "road"}
        with pytest.raises(KeyError, match="Missing node GeoDataFrame"):
            add_metapaths((nodes_missing, sample_hetero_edges_dict), sequence=METAPATH)

    def test_add_metapaths_with_graph_and_nodes_error(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Test add_metapaths raises error when both graph and nodes provided."""
        with pytest.raises(ValueError, match="Cannot provide both"):
            add_metapaths(
                graph=(sample_hetero_nodes_dict, sample_hetero_edges_dict),
                nodes=sample_hetero_nodes_dict,
                sequence=METAPATH,
            )

    def test_add_metapaths_with_nodes_only(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Test add_metapaths with nodes parameter only (no graph)."""
        _, edges_out = add_metapaths(
            nodes=sample_hetero_nodes_dict,
            edges=sample_hetero_edges_dict,
            sequence=METAPATH,
        )
        assert RESULT_KEY in edges_out

    def test_add_metapaths_with_new_relation_name(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Test add_metapaths with custom new_relation_name."""
        _, edges_out = add_metapaths(
            (sample_hetero_nodes_dict, sample_hetero_edges_dict),
            sequence=METAPATH,
            new_relation_name="custom_path",
        )
        custom_key = ("building", "custom_path", "road")
        assert custom_key in edges_out

    def test_add_metapaths_rejects_unknown_keywords(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """A misspelt option must not be ignored."""
        misspelt: dict[str, Any] = {"edge_atr": "travel_time"}
        with pytest.raises(TypeError, match="edge_atr"):
            add_metapaths(
                (sample_hetero_nodes_dict, sample_hetero_edges_dict), sequence=METAPATH, **misspelt
            )

    def test_add_metapaths_trace_path_logging(
        self,
        sample_hetero_nodes_dict: dict[str, gpd.GeoDataFrame],
        sample_hetero_edges_dict: dict[tuple[str, str, str], gpd.GeoDataFrame],
    ) -> None:
        """Test add_metapaths with trace_path=True triggers debug logging."""
        # trace_path=True should just log and continue without error
        _, edges_out = add_metapaths(
            (sample_hetero_nodes_dict, sample_hetero_edges_dict),
            sequence=METAPATH,
            trace_path=True,
        )
        assert RESULT_KEY in edges_out


class TestAddMetapathsByWeight:
    """Tests for ``add_metapaths_by_weight``."""

    def test_weighted_sources_cross_batch_boundaries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Global source positions and undirected deduplication survive batching."""
        n = 270
        nodes = {"a": gpd.GeoDataFrame(geometry=[Point(i, 0) for i in range(n)], crs=3857)}
        edges = {
            ("a", "link", "a"): gpd.GeoDataFrame(
                {"weight": np.ones(n - 1)},
                geometry=[None] * (n - 1),
                index=pd.MultiIndex.from_arrays([np.arange(n - 1), np.arange(1, n)]),
                crs=3857,
            )
        }
        search = Mock(wraps=csgraph.dijkstra)
        monkeypatch.setattr(csgraph, "dijkstra", search)
        _, result = add_metapaths_by_weight(
            nodes=nodes, edges=edges, endpoint_type="a", threshold=1, weight="weight"
        )
        output = list(result.values())[-1]
        assert len(output) == n - 1
        assert (output["weight"] == 1).all()
        assert search.call_count > 1
        assert sum(len(call.kwargs["indices"]) for call in search.call_args_list) == n

    def test_add_metapaths_by_weight_basic(self, sample_weight_graph_data: WeightGraphData) -> None:
        """Connect buildings within a threshold and materialize geometry."""
        nodes_dict, edges_dict = sample_weight_graph_data
        nodes_out, edges_out = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            directed=True,
        )

        relation = ("building", "connected_within_0.0_15.0", "building")
        assert nodes_out is nodes_dict
        assert relation in edges_out

        new_edges = edges_out[relation]
        pairs = set(new_edges.index.tolist())
        assert pairs == {(1, 2), (2, 1), (2, 3), (3, 2)}
        assert new_edges.loc[(1, 2), "weight"] == pytest.approx(12.0)
        geom = new_edges.loc[(1, 2), "geometry"]
        assert isinstance(geom, LineString)
        assert list(geom.coords) == [(0.0, 0.0), (10.0, 0.0)]

    def test_add_metapaths_by_weight_undirected_deduplicates_pairs(
        self,
        sample_weight_graph_data: WeightGraphData,
    ) -> None:
        """Undirected weighted metapaths should emit each endpoint pair once."""
        nodes_dict, edges_dict = sample_weight_graph_data

        _, edges_out = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            directed=False,
        )

        relation = ("building", "connected_within_0.0_15.0", "building")
        assert relation in edges_out

        new_edges = edges_out[relation]
        pairs = set(new_edges.index.tolist())
        assert pairs == {(1, 2), (2, 3)}
        assert (2, 1) not in pairs
        assert (3, 2) not in pairs
        assert new_edges.loc[(1, 2), "weight"] == pytest.approx(12.0)
        assert new_edges.loc[(2, 3), "weight"] == pytest.approx(12.0)

    def test_add_metapaths_by_weight_threshold_controls(
        self,
        sample_weight_graph_data: WeightGraphData,
    ) -> None:
        """Threshold and min_threshold bounds should gate which pairs are emitted."""
        nodes_dict, edges_dict = sample_weight_graph_data

        _, edges_threshold = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=12.0,
            directed=True,
        )
        rel_max = ("building", "connected_within_0.0_12.0", "building")
        assert rel_max in edges_threshold
        assert (1, 2) in set(edges_threshold[rel_max].index.tolist())

        _, edges_filtered = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=20.0,
            min_threshold=13.0,
            directed=True,
        )
        rel_min = ("building", "connected_within_13.0_20.0", "building")
        if rel_min in edges_filtered:
            assert edges_filtered[rel_min].empty

    def test_add_metapaths_by_weight_edge_types_and_custom_name(
        self,
        sample_weight_graph_data: WeightGraphData,
    ) -> None:
        """Ensure edge filters and friendly relation labels behave as expected."""
        nodes_dict, edges_dict = sample_weight_graph_data

        _, edges_custom = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            new_relation_name="accessible",
        )
        custom_rel = ("building", "accessible", "building")
        assert custom_rel in edges_custom

        _, edges_filtered = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=100.0,
            edge_types=[
                ("building", "access", "street"),
                ("street", "access", "building"),
            ],
        )
        filtered_rel = ("building", "connected_within_0.0_100.0", "building")
        assert filtered_rel not in edges_filtered

    def test_add_metapaths_by_weight_networkx_io(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Cover NetworkX round-trips both as input and output."""
        nodes_dict, edges_dict = sample_weight_graph_data

        nx_result = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            as_nx=True,
        )
        assert isinstance(nx_result, nx.Graph)
        assert any(
            data.get("edge_type") == ("building", "connected_within_0.0_15.0", "building")
            for _, _, data in nx_result.edges(data=True)
        )

        hetero_graph = gdf_to_nx(nodes=nodes_dict, edges=edges_dict)
        nx_roundtrip = add_metapaths_by_weight(
            hetero_graph,
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            as_nx=True,
        )
        assert isinstance(nx_roundtrip, nx.Graph)
        assert any(
            data.get("edge_type") == ("building", "connected_within_0.0_15.0", "building")
            for _, _, data in nx_roundtrip.edges(data=True)
        )

    def test_add_metapaths_by_weight_networkx_multigraph_undirected_deduplicates(
        self,
        sample_weight_graph_data: WeightGraphData,
    ) -> None:
        """Undirected MultiGraph output should not include mirrored metapath duplicates."""
        nodes_dict, edges_dict = sample_weight_graph_data
        nx_multigraph = gdf_to_nx(nodes=nodes_dict, edges=edges_dict, multigraph=True)

        nx_result = add_metapaths_by_weight(
            nx_multigraph,
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            directed=False,
            as_nx=True,
            multigraph=True,
        )

        assert isinstance(nx_result, nx.MultiGraph)
        metapath_edges = [
            (u, v, data)
            for u, v, _, data in nx_result.edges(data=True, keys=True)
            if data.get("edge_type") == ("building", "connected_within_0.0_15.0", "building")
        ]
        endpoint_pairs = {
            tuple(
                sorted(
                    (
                        nx_result.nodes[u].get("_original_index", u),
                        nx_result.nodes[v].get("_original_index", v),
                    )
                )
            )
            for u, v, _ in metapath_edges
        }

        assert endpoint_pairs == {(1, 2), (2, 3)}
        assert len(metapath_edges) == 2

    def test_add_metapaths_by_weight_missing_endpoint(
        self,
        sample_weight_graph_data: WeightGraphData,
    ) -> None:
        """Unknown endpoint types should short-circuit and return originals."""
        nodes_dict, edges_dict = sample_weight_graph_data

        nodes_out, edges_out = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="nonexistent",
            weight="weight",
            threshold=15.0,
        )

        assert nodes_out is nodes_dict
        assert len(edges_out) == len(edges_dict)

    def test_add_metapaths_by_weight_value_errors(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Test ValueError cases for add_metapaths_by_weight."""
        nodes_dict, edges_dict = sample_weight_graph_data

        # Missing weight parameter
        with pytest.raises(ValueError, match="weight must be provided"):
            add_metapaths_by_weight(
                (nodes_dict, edges_dict),
                endpoint_type="building",
                threshold=15.0,
            )

        # Weight named like the column that stores the relation
        with pytest.raises(ValueError, match="weight cannot be 'edge_type'"):
            add_metapaths_by_weight(
                (nodes_dict, edges_dict),
                endpoint_type="building",
                weight="edge_type",
                threshold=15.0,
            )

        # Missing threshold parameter
        with pytest.raises(ValueError, match="threshold must be provided"):
            add_metapaths_by_weight(
                (nodes_dict, edges_dict),
                endpoint_type="building",
                weight="weight",
            )

        # Both graph and nodes provided
        with pytest.raises(ValueError, match="Cannot provide both"):
            add_metapaths_by_weight(
                (nodes_dict, edges_dict),
                nodes=nodes_dict,
                endpoint_type="building",
                weight="weight",
                threshold=15.0,
            )

        # Neither graph nor nodes provided
        with pytest.raises(ValueError, match="Either 'graph' or 'nodes'"):
            add_metapaths_by_weight(
                endpoint_type="building",
                weight="weight",
                threshold=15.0,
            )

    def test_add_metapaths_by_weight_endpoint_type_none(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Test that endpoint_type=None returns original graph with warning."""
        nodes_dict, edges_dict = sample_weight_graph_data

        # endpoint_type is None - should return original graph
        nodes_out, edges_out = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type=None,
            weight="weight",
            threshold=15.0,
        )
        assert nodes_out is nodes_dict
        assert edges_out is edges_dict

    def test_add_metapaths_by_weight_empty_data(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Test add_metapaths_by_weight with no valid edges (empty data list)."""
        nodes_dict, edges_dict = sample_weight_graph_data

        # Filter out all edges by specifying non-matching edge types
        nodes_out, edges_out = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            edge_types=[("nonexistent", "nonexistent", "nonexistent")],
        )
        # Should return original graph since no data for sparse matrix
        assert nodes_out is nodes_dict
        assert edges_out is edges_dict

    def test_add_metapaths_by_weight_multigraph_input(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Test add_metapaths_by_weight with MultiGraph input."""
        nodes_dict, edges_dict = sample_weight_graph_data

        # Convert to MultiGraph
        nx_multigraph = gdf_to_nx(nodes=nodes_dict, edges=edges_dict, multigraph=True)

        result = add_metapaths_by_weight(
            nx_multigraph,
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            as_nx=True,
            multigraph=True,
        )
        assert isinstance(result, (nx.Graph, nx.MultiGraph))

    def test_add_metapaths_by_weight_as_nx_from_tuple(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Test add_metapaths_by_weight with as_nx=True from tuple input."""
        nodes_dict, edges_dict = sample_weight_graph_data

        result = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            as_nx=True,
            multigraph=False,
        )
        assert isinstance(result, nx.Graph)

    def test_add_metapaths_by_weight_nodes_param(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Test add_metapaths_by_weight using nodes/edges params instead of graph."""
        nodes_dict, edges_dict = sample_weight_graph_data

        # Use nodes parameter instead of graph
        nodes_out, edges_out = add_metapaths_by_weight(
            nodes=nodes_dict,
            edges=edges_dict,
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
        )

        relation = ("building", "connected_within_0.0_15.0", "building")
        assert nodes_out is nodes_dict
        assert relation in edges_out

    @pytest.mark.parametrize("multigraph", [False, True])
    @pytest.mark.parametrize("ids", [[2, 0, 1], ["x", "y", "z"]])
    def test_add_metapaths_by_weight_gdf_output_matches_across_inputs(
        self,
        sample_weight_graph_data: WeightGraphData,
        ids: list[int] | list[str],
        multigraph: bool,
    ) -> None:
        """NetworkX input must give the same ids, costs and geometries as GeoDataFrame input."""
        nodes_dict, edges_dict = sample_weight_graph_data
        renamed = dict(zip([1, 2, 3], ids, strict=True))
        nodes_dict["building"].index = ids
        for edge_type, edge_gdf in edges_dict.items():
            edge_gdf.index = pd.MultiIndex.from_tuples(
                [
                    (
                        renamed[u] if edge_type[0] == "building" else u,
                        renamed[v] if edge_type[2] == "building" else v,
                    )
                    for u, v in edge_gdf.index
                ]
            )
        graph = gdf_to_nx(nodes=nodes_dict, edges=edges_dict, multigraph=multigraph)

        results = [
            add_metapaths_by_weight(
                source,
                endpoint_type="building",
                weight="weight",
                threshold=15.0,
                new_relation_name="near",
            )[1][("building", "near", "building")]
            for source in ((nodes_dict, edges_dict), graph)
        ]

        records = [
            {
                pair: (cost, geometry.wkt)
                for pair, cost, geometry in zip(
                    result.index, result["weight"], result.geometry, strict=True
                )
            }
            for result in results
        ]
        assert set(map(frozenset, records[0])) == {frozenset(ids[:2]), frozenset(ids[1:])}
        assert records[1] == records[0]

    @pytest.mark.parametrize("directed", [False, True])
    @pytest.mark.parametrize("multigraph", [False, True])
    @pytest.mark.parametrize("ids", [[103, 101, 102], ["x", "y", "z"]])
    def test_add_metapaths_by_weight_nx_output_connects_the_endpoints(
        self,
        sample_weight_graph_data: WeightGraphData,
        ids: list[int] | list[str],
        multigraph: bool,
        directed: bool,
    ) -> None:
        """NetworkX output joins existing endpoints, also when types share node ids."""
        nodes_dict, edges_dict = sample_weight_graph_data
        renamed = dict(zip([1, 2, 3], ids, strict=True))
        nodes_dict["building"].index = ids
        for edge_type, edge_gdf in edges_dict.items():
            edge_gdf.index = pd.MultiIndex.from_tuples(
                [
                    (
                        renamed[u] if edge_type[0] == "building" else u,
                        renamed[v] if edge_type[2] == "building" else v,
                    )
                    for u, v in edge_gdf.index
                ]
            )
        relation = ("building", "near", "building")
        options: dict[str, Any] = {
            "endpoint_type": "building",
            "weight": "weight",
            "threshold": 15.0,
            "new_relation_name": "near",
            "directed": directed,
        }

        _, edges_out = add_metapaths_by_weight((nodes_dict, edges_dict), **options)
        graph = add_metapaths_by_weight(
            (nodes_dict, edges_dict), as_nx=True, multigraph=multigraph, **options
        )

        assert isinstance(graph, nx.Graph)
        assert graph.number_of_nodes() == 6
        costs = {}
        for u, v, attrs in graph.edges(data=True):
            if attrs["edge_type"] == relation:
                assert graph.nodes[u]["node_type"] == graph.nodes[v]["node_type"] == "building"
                ends = [graph.nodes[node]["_original_index"] for node in (u, v)]
                costs[frozenset(ends)] = attrs["weight"]
        expected = edges_out[relation]["weight"]
        assert len(costs) == 2
        assert costs == {frozenset(pair): cost for pair, cost in expected.items()}

    def test_add_metapaths_by_weight_nx_output_skips_endpoints_without_geometry(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Endpoints that the conversion leaves out are not added back by new edges."""
        nodes_dict, edges_dict = sample_weight_graph_data
        nodes_dict["building"].loc[1, "geometry"] = None

        graph = add_metapaths_by_weight(
            (nodes_dict, edges_dict),
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            new_relation_name="near",
            as_nx=True,
        )

        assert isinstance(graph, nx.Graph)
        assert graph.number_of_nodes() == 5
        near = [
            attrs["_original_edge_index"]
            for *_, attrs in graph.edges(data=True)
            if attrs["edge_type"] == ("building", "near", "building")
        ]
        assert near == [(2, 3)]

    @pytest.mark.parametrize("as_nx", [False, True])
    @pytest.mark.parametrize("name", ["u", "v"])
    def test_add_metapaths_by_weight_accepts_any_weight_name(
        self, sample_weight_graph_data: WeightGraphData, name: str, as_nx: bool
    ) -> None:
        """A weight named like an edge endpoint still holds the costs."""
        nodes_dict, edges_dict = sample_weight_graph_data
        renamed = {key: gdf.rename(columns={"weight": name}) for key, gdf in edges_dict.items()}
        relation = ("building", "near", "building")

        result = add_metapaths_by_weight(
            (nodes_dict, renamed),
            endpoint_type="building",
            weight=name,
            threshold=15.0,
            new_relation_name="near",
            as_nx=as_nx,
        )

        if isinstance(result, nx.Graph):
            costs = [
                attrs[name]
                for *_, attrs in result.edges(data=True)
                if attrs["edge_type"] == relation
            ]
        else:
            costs = result[1][relation][name].tolist()
            assert result[1][relation].index.tolist() == [(1, 2), (2, 3)]
        assert costs == [12.0, 12.0]

    @pytest.mark.parametrize("directed", [False, True])
    @pytest.mark.parametrize("from_nx", [False, True])
    def test_add_metapaths_by_weight_rejects_negative_weights(
        self, sample_weight_graph_data: WeightGraphData, from_nx: bool, directed: bool
    ) -> None:
        """Negative weights are refused, unless their edge type is not traversed."""
        nodes_dict, edges_dict = sample_weight_graph_data
        road = ("street", "road", "street")
        edges_dict[road].loc[(101, 102), "weight"] = -1.0
        source = (
            gdf_to_nx(nodes_dict, edges_dict, directed=True)
            if from_nx
            else (nodes_dict, edges_dict)
        )
        options: dict[str, Any] = {
            "endpoint_type": "building",
            "weight": "weight",
            "threshold": 15.0,
            "directed": directed,
        }

        with pytest.raises(ValueError, match="'weight' must be non-negative"):
            add_metapaths_by_weight(source, **options)

        used = [edge_type for edge_type in edges_dict if edge_type != road]
        _, edges_out = add_metapaths_by_weight(source, edge_types=used, **options)
        assert ("building", "connected_within_0.0_15.0", "building") in edges_out

    def test_add_metapaths_by_weight_leaves_inputs_unchanged(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Neither the edge dictionary nor the NetworkX graph of the caller may change."""
        nodes_dict, edges_dict = sample_weight_graph_data
        edge_types = list(edges_dict)
        graph = gdf_to_nx(nodes=nodes_dict, edges=edges_dict)
        num_edges = graph.number_of_edges()
        relation = ("building", "near", "building")
        options: dict[str, Any] = {
            "endpoint_type": "building",
            "weight": "weight",
            "threshold": 15.0,
            "new_relation_name": "near",
        }

        _, edges_out = add_metapaths_by_weight((nodes_dict, edges_dict), **options)
        graph_out = add_metapaths_by_weight(graph, as_nx=True, **options)

        assert isinstance(graph_out, nx.Graph)
        assert relation in edges_out
        assert list(edges_dict) == edge_types
        assert graph_out.number_of_edges() == num_edges + 2
        assert relation in graph_out.graph["edge_types"]
        assert graph.number_of_edges() == num_edges
        assert list(graph.graph["edge_types"]) == edge_types

    def test_add_metapaths_by_weight_without_paths_respects_output_format(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """The requested format must be returned even when no edges can be added."""
        nodes_dict, edges_dict = sample_weight_graph_data
        graph = gdf_to_nx(nodes=nodes_dict, edges=edges_dict)
        options: dict[str, Any] = {
            "endpoint_type": "nonexistent",
            "weight": "weight",
            "threshold": 15.0,
        }

        converted = add_metapaths_by_weight(
            (nodes_dict, edges_dict), as_nx=True, multigraph=True, **options
        )
        nodes_out, edges_out = add_metapaths_by_weight(graph, **options)

        assert isinstance(converted, nx.MultiGraph)
        assert add_metapaths_by_weight(graph, as_nx=True, **options) is graph
        assert set(nodes_out) == set(nodes_dict)
        assert set(edges_out) == set(edges_dict)

    def test_add_metapaths_by_weight_edge_type_filter_nx(
        self, sample_weight_graph_data: WeightGraphData
    ) -> None:
        """Test add_metapaths_by_weight edge_types filter with NetworkX input."""
        nodes_dict, edges_dict = sample_weight_graph_data

        # Convert to NetworkX (non-multigraph to hit the else branch in line 2716)
        nx_graph = gdf_to_nx(nodes=nodes_dict, edges=edges_dict, multigraph=False)

        # Filter to only use specific edge types
        result = add_metapaths_by_weight(
            nx_graph,
            endpoint_type="building",
            weight="weight",
            threshold=15.0,
            edge_types=[("building", "access", "street"), ("street", "access", "building")],
            as_nx=True,
        )
        assert isinstance(result, nx.Graph)

    @pytest.mark.parametrize("directed", [True, False])
    @pytest.mark.parametrize("threshold", [3.0, 10.0])
    @pytest.mark.parametrize("costs", [[2.0, 5.0], [np.nan, 2.0], [2.0, np.nan]])
    def test_parallel_costs_match_across_representations(
        self, directed: bool, threshold: float, costs: list[float]
    ) -> None:
        """Shortest paths use the cheapest known parallel edge for either input format."""
        nodes = {"place": gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 0)], crs=3857)}
        edge_type = ("place", "road", "place")
        edges = {
            edge_type: gpd.GeoDataFrame(
                {"cost": costs},
                geometry=[LineString([(0, 0), (1, 0)])] * 2,
                index=pd.MultiIndex.from_tuples([(0, 1, 0), (0, 1, 1)], names=["u", "v", "key"]),
                crs=3857,
            )
        }
        graph = gdf_to_nx(nodes, edges, multigraph=True, directed=directed)
        for source in ((nodes, edges.copy()), graph):
            _, result = add_metapaths_by_weight(
                graph=source,
                weight="cost",
                threshold=threshold,
                endpoint_type="place",
                new_relation_name="reachable",
                directed=directed,
            )
            assert result[("place", "reachable", "place")]["cost"].tolist() == [2.0]
