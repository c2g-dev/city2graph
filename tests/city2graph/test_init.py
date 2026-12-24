"""Tests for the public exports of city2graph."""

from __future__ import annotations

import subprocess
import sys

import pytest

import city2graph
from city2graph import graph as graph_module


def _run_in_new_interpreter(code: str) -> None:
    """Run code in a new interpreter, where nothing has been imported yet."""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


class TestPackageExports:
    """Verify that deferred imports keep the package interface unchanged."""

    def test_import_defers_slow_dependencies(self) -> None:
        """Importing the package should not import PyTorch, libpysal or momepy."""
        _run_in_new_interpreter(
            "import sys, city2graph\n"
            "slow = {'torch', 'torch_geometric', 'libpysal', 'momepy'}\n"
            "assert not slow & set(sys.modules), slow & set(sys.modules)\n"
        )

    def test_missing_torch_is_reported_on_use(self) -> None:
        """Without PyTorch, conversions should raise the documented error."""
        _run_in_new_interpreter(
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "import city2graph\n"
            "assert city2graph.is_torch_available() is False\n"
            "assert city2graph.graph.TORCH_AVAILABLE is False\n"
            "try:\n"
            "    city2graph.gdf_to_pyg(None)\n"
            "except ImportError as error:\n"
            "    assert str(error) == city2graph.graph.TORCH_ERROR_MSG\n"
            "else:\n"
            "    raise AssertionError('ImportError not raised')\n"
        )

    @pytest.mark.parametrize("name", graph_module.__all__)
    def test_graph_functions_are_direct_aliases(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each graph function should load on first use and be the original object."""
        monkeypatch.delitem(vars(city2graph), name, raising=False)

        assert name in dir(city2graph)
        assert getattr(city2graph, name) is getattr(graph_module, name)
        assert name in vars(city2graph)

    def test_graph_module_loads_on_first_use(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The graph module should be available without importing it explicitly."""
        monkeypatch.delitem(vars(city2graph), "graph")

        assert city2graph.graph is graph_module

    def test_wildcard_import_includes_graph_functions(self) -> None:
        """A wildcard import should provide the same functions as attribute access."""
        namespace: dict[str, object] = {}
        exec("from city2graph import *", namespace)  # noqa: S102 - not allowed in a function

        for name in [*graph_module.__all__, "gdf_to_nx", "knn_graph"]:
            assert namespace[name] is getattr(city2graph, name)

    def test_unknown_attribute_raises(self) -> None:
        """Unknown names should raise the usual error."""
        with pytest.raises(
            AttributeError, match="module 'city2graph' has no attribute 'missing_name'"
        ):
            _ = city2graph.missing_name
