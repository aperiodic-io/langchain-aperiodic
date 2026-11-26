"""Live checks of what the tools return. Row counts only; no data is asserted."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool

from langchain_aperiodic import (
    AperiodicDerivatives,
    AperiodicMetrics,
    AperiodicOHLCV,
    AperiodicSymbolSearch,
    AperiodicToolkit,
)

PREVIEW_MONTH = {
    "exchange": "binance-futures",
    "symbol": "perpetual-BTC-USDT:USDT",
    "interval": "5m",
    "timestamp": "exchange",
    "start_date": "2025-05-01",
    "end_date": "2025-05-31",
}
BARS_IN_MAY_AT_5M = 31 * 288


def call(tool: BaseTool, args: dict[str, Any]) -> ToolMessage:
    message = tool.invoke(
        {"args": args, "id": "live-1", "name": tool.name, "type": "tool_call"}
    )
    assert isinstance(message, ToolMessage)
    return message


def call_json(tool: BaseTool, args: dict[str, Any]) -> dict[str, Any]:
    message = call(tool, args)
    assert message.status == "success", message.content
    result = json.loads(str(message.content))
    assert isinstance(result, dict)
    return result


@pytest.mark.parametrize(
    ("tool", "extra"),
    [
        (AperiodicOHLCV(preview=True), {}),
        (AperiodicDerivatives(preview=True), {"metric": "open_interest"}),
        (AperiodicMetrics(preview=True), {"metric": "l1_liquidity"}),
    ],
    ids=["ohlcv", "open_interest", "l1_liquidity"],
)
def test_preview_month(tool: BaseTool, extra: dict[str, Any]) -> None:
    result = call_json(tool, {**PREVIEW_MONTH, **extra})
    assert result["rows"] == BARS_IN_MAY_AT_5M
    assert result["first_time"] == "2025-05-01 00:00"
    assert result["last_time"] == "2025-05-31 23:55"
    assert result["access"] == "public preview (no API key)"
    assert len(result["last_rows"]["rows"]) == 10


def test_preview_refusal_is_explained() -> None:
    message = call(AperiodicOHLCV(preview=True), {**PREVIEW_MONTH, "interval": "1h"})
    assert message.status == "error"
    assert "aperiodic.io/catalog#preview" in str(message.content)


def test_preview_artifact() -> None:
    tool = AperiodicOHLCV(preview=True, response_format="content_and_artifact")
    message = call(tool, {**PREVIEW_MONTH, "end_date": "2025-05-01"})
    assert isinstance(message.artifact, pd.DataFrame)
    assert len(message.artifact) == 288


def test_symbol_search_without_key() -> None:
    result = call_json(AperiodicSymbolSearch(preview=True), {"query": "TSLA"})
    symbols = {(m["exchange"], m["symbol"]) for m in result["matches"]}
    assert ("binance-futures", "perpetual-TSLA-USDT:USDT") in symbols
    assert ("hyperliquid-perps", "perpetual-XYZ:TSLA-USDC:USDC") in symbols


@pytest.mark.requires_key
def test_symbol_search_with_key() -> None:
    result = call_json(AperiodicSymbolSearch(preview=False), {"query": "BTC"})
    assert "symbol_list" not in result
    assert result["matches"][0]["symbol"].startswith("perpetual-BTC-")


@pytest.mark.requires_key
def test_keyed_hip3_month() -> None:
    tools = {tool.name: tool for tool in AperiodicToolkit(preview=False).get_tools()}
    result = call_json(
        tools["aperiodic_ohlcv"],
        {
            "exchange": "hyperliquid-perps",
            "symbol": "perpetual-XYZ:TSLA-USDC:USDC",
            "interval": "1h",
            "start_date": "2026-10-01",
            "end_date": "2026-10-31",
        },
    )
    assert result["rows"] == 31 * 24
    assert "access" not in result
