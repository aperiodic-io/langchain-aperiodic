"""LangChain's standard integration tests for tools, against the public preview."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_aperiodic import (
    AperiodicDerivatives,
    AperiodicMetrics,
    AperiodicOHLCV,
    AperiodicSymbolSearch,
)

# The public preview slice: no API key needed.
PREVIEW_RANGE = {
    "exchange": "binance-futures",
    "symbol": "perpetual-BTC-USDT:USDT",
    "interval": "5m",
    "timestamp": "exchange",
    "start_date": "2025-05-01",
    "end_date": "2025-05-07",
}


class _AperiodicIntegrationTests(ToolsIntegrationTests):
    tool_class: type[BaseTool]
    invoke_example: dict[str, Any]

    @property
    def tool_constructor(self) -> type[BaseTool]:
        return self.tool_class

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"preview": True, "handle_tool_error": False}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return self.invoke_example


class TestAperiodicSymbolSearchIntegration(_AperiodicIntegrationTests):
    tool_class = AperiodicSymbolSearch
    invoke_example = {"query": "BTC", "exchange": "binance-futures"}


class TestAperiodicOHLCVIntegration(_AperiodicIntegrationTests):
    tool_class = AperiodicOHLCV
    invoke_example = PREVIEW_RANGE


class TestAperiodicDerivativesIntegration(_AperiodicIntegrationTests):
    tool_class = AperiodicDerivatives
    invoke_example = {**PREVIEW_RANGE, "metric": "funding"}


class TestAperiodicMetricsIntegration(_AperiodicIntegrationTests):
    tool_class = AperiodicMetrics
    invoke_example = {**PREVIEW_RANGE, "metric": "flow", "columns": ["volume_delta"]}
