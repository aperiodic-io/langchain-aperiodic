"""LangChain's standard unit tests for tools (langchain-tests), one class per tool."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_aperiodic import (
    AperiodicDerivatives,
    AperiodicMetrics,
    AperiodicOHLCV,
    AperiodicSymbolSearch,
)

from .conftest import API_KEY

RANGE = {
    "exchange": "binance-futures",
    "symbol": "perpetual-BTC-USDT:USDT",
    "interval": "5m",
    "start_date": "2025-05-01",
    "end_date": "2025-05-31",
}


class _AperiodicUnitTests(ToolsUnitTests):
    tool_class: type[BaseTool]
    invoke_example: dict[str, Any]

    @property
    def tool_constructor(self) -> type[BaseTool]:
        return self.tool_class

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": API_KEY}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return self.invoke_example

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return {"APERIODIC_API_KEY": "env-key"}, {}, {"api_key": "env-key"}


class TestAperiodicSymbolSearchUnit(_AperiodicUnitTests):
    tool_class = AperiodicSymbolSearch
    invoke_example = {"query": "TSLA"}


class TestAperiodicOHLCVUnit(_AperiodicUnitTests):
    tool_class = AperiodicOHLCV
    invoke_example = RANGE


class TestAperiodicDerivativesUnit(_AperiodicUnitTests):
    tool_class = AperiodicDerivatives
    invoke_example = {**RANGE, "metric": "funding"}


class TestAperiodicMetricsUnit(_AperiodicUnitTests):
    tool_class = AperiodicMetrics
    invoke_example = {**RANGE, "metric": "flow", "columns": ["volume_delta"]}
