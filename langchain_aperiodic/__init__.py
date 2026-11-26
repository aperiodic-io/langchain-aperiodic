"""LangChain tools for Aperiodic point-in-time market data."""

from importlib import metadata

from langchain_aperiodic.toolkits import AperiodicToolkit
from langchain_aperiodic.tools import (
    AperiodicBaseTool,
    AperiodicDerivatives,
    AperiodicDerivativesInput,
    AperiodicMetrics,
    AperiodicMetricsInput,
    AperiodicOHLCV,
    AperiodicOHLCVInput,
    AperiodicSymbolSearch,
    AperiodicSymbolSearchInput,
)

try:
    __version__ = metadata.version(__package__ or "langchain-aperiodic")
except metadata.PackageNotFoundError:
    # Case where package metadata is not available.
    __version__ = ""
del metadata  # optional, avoids polluting the results of dir(__package__)

__all__ = [
    "AperiodicBaseTool",
    "AperiodicDerivatives",
    "AperiodicDerivativesInput",
    "AperiodicMetrics",
    "AperiodicMetricsInput",
    "AperiodicOHLCV",
    "AperiodicOHLCVInput",
    "AperiodicSymbolSearch",
    "AperiodicSymbolSearchInput",
    "AperiodicToolkit",
    "__version__",
]
