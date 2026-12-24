"""
City2Graph: A comprehensive package for constructing graphs from geospatial datasets.

This package provides tools for converting geospatial data into graph representations
suitable for network analysis and graph neural networks. It supports various graph
types including proximity-based, morphological, and transportation networks.

Notes
-----
Main modules include:
- data : Loading and processing geospatial data from sources like Overture Maps
- graph : Converting between GeoDataFrames and PyTorch Geometric objects
- morphology : Creating morphological graphs from urban data
- proximity : Generating proximity-based graph networks
- transportation : Generating, loading, inspecting and saving public transport feeds
- utils : Core utilities for graph conversion and validation

Author: Yuta Sato
"""

# Standard library imports
import contextlib
from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
from typing import TYPE_CHECKING as _TYPE_CHECKING

# Import all public APIs from submodules
from .data import *  # noqa: F403
from .metapath import *  # noqa: F403

# Explicit re-export to preserve typing information for mypy on public API
from .mobility import *  # noqa: F403
from .morphology import *  # noqa: F403
from .proximity import *  # noqa: F403
from .transportation import *  # noqa: F403
from .utils import *  # noqa: F403

# Package metadata
__author__ = "Yuta Sato"

# Version handling with graceful fallback
with contextlib.suppress(PackageNotFoundError):
    __version__ = version("city2graph")

# PyTorch takes seconds to import, so the graph module is loaded on first use
if _TYPE_CHECKING:  # pragma: no cover
    from .graph import *  # noqa: F403
else:
    _GRAPH_NAMES = (
        "graph",
        "gdf_to_pyg",
        "is_torch_available",
        "nx_to_pyg",
        "pyg_to_gdf",
        "pyg_to_nx",
        "validate_pyg",
    )

    # Wildcard imports skip names that are not loaded yet unless they are listed
    __all__ = [  # noqa: PLE0604 - every collected name is a string
        *(name for name in globals() if not name.startswith("_")),
        *_GRAPH_NAMES,
    ]

    def __getattr__(name: str) -> object:
        """
        Load the graph module when one of its public names is first used.

        Parameters
        ----------
        name : str
            Attribute that is not yet defined on the package.

        Returns
        -------
        object
            The graph module or the requested function from it.

        Raises
        ------
        AttributeError
            If the package has no such attribute.
        """
        if name not in _GRAPH_NAMES:
            msg = f"module {__name__!r} has no attribute {name!r}"
            raise AttributeError(msg)
        module = _import_module(".graph", __name__)
        value = module if name == "graph" else getattr(module, name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        """
        List the package attributes, including those not loaded yet.

        Returns
        -------
        list[str]
            Sorted attribute names.
        """
        return sorted({*globals(), *__all__})
