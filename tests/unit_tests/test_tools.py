"""Tool behaviour with the SDK replaced by a fake (see conftest.py)."""

from __future__ import annotations

import json
from datetime import date
from typing import Any, get_args

import aperiodic
import httpx
import pandas as pd
import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool

from langchain_aperiodic import (
    AperiodicDerivatives,
    AperiodicMetrics,
    AperiodicOHLCV,
    AperiodicSymbolSearch,
    AperiodicToolkit,
)
from langchain_aperiodic import tools as tools_module
from langchain_aperiodic._client import PREVIEW_URL, PRICING_URL, describe_error
from langchain_aperiodic.tools import estimate_bars

from .conftest import API_KEY, FakeSDK, wide_frame

RANGE: dict[str, Any] = {
    "exchange": "binance-futures",
    "symbol": "perpetual-BTC-USDT:USDT",
    "interval": "5m",
    "start_date": "2025-05-01",
    "end_date": "2025-05-01",
}


def call(tool: BaseTool, args: dict[str, Any]) -> ToolMessage:
    message = tool.invoke(
        {"args": args, "id": "call-1", "name": tool.name, "type": "tool_call"}
    )
    assert isinstance(message, ToolMessage)
    return message


def call_json(tool: BaseTool, args: dict[str, Any]) -> dict[str, Any]:
    message = call(tool, args)
    assert message.status == "success", message.content
    assert isinstance(message.content, str)
    result = json.loads(message.content)
    assert isinstance(result, dict)
    return result


# --- enums stay in step with the SDK -------------------------------------------


@pytest.mark.parametrize(
    ("ours", "sdk"),
    [
        (tools_module.ExchangeName, aperiodic.Exchange),
        (tools_module.IntervalName, aperiodic.Interval),
        (tools_module.TimestampName, aperiodic.TimestampType),
        (tools_module.DerivativeMetricName, aperiodic.DerivativeMetric),
        (
            tools_module.MetricName,
            get_args(aperiodic.TradeMetric)
            + get_args(aperiodic.L1Metric)
            + get_args(aperiodic.L2Metric),
        ),
    ],
)
def test_literals_match_sdk(ours: Any, sdk: Any) -> None:
    expected = sdk if isinstance(sdk, tuple) else get_args(sdk)
    assert set(get_args(ours)) == set(expected)


# --- data tools ----------------------------------------------------------------


def test_ohlcv_summary(fake_sdk: FakeSDK) -> None:
    tool = AperiodicOHLCV(api_key=API_KEY)
    result = call_json(tool, {**RANGE, "last_n": 3})

    assert result["rows"] == 288
    assert result["first_time"] == "2025-05-01 00:00"
    assert result["last_time"] == "2025-05-01 23:55"
    assert result["dataset"] == "ohlcv"
    assert "access" not in result
    assert result["period"] == {
        "open": 99.5,
        "high": 388.0,
        "low": 99.0,
        "close": 387.0,
        "change_pct": pytest.approx(288.9447, rel=1e-6),
        "volume": 576.0,
        "volume_notional": 140256.0,
    }
    tail = result["last_rows"]
    assert tail["columns"][0] == "time"
    assert len(tail["rows"]) == 3
    assert tail["rows"][-1][0] == "2025-05-01 23:55"
    assert result["rows_note"] == "Showing the last 3 of 288 rows."

    name, kwargs = fake_sdk.calls[-1]
    assert name == "get_ohlcv_async"
    assert kwargs["api_key"] == API_KEY
    assert kwargs["preview"] is False
    assert kwargs["start_date"] == date(2025, 5, 1)
    assert kwargs["output"] == "pandas"
    assert kwargs["show_progress"] is False
    assert kwargs["timestamp"] == "exchange"


def test_output_is_compact(fake_sdk: FakeSDK) -> None:
    fake_sdk.frame = wide_frame(columns=40, rows=5000)
    message = call(
        AperiodicMetrics(api_key=API_KEY),
        {**RANGE, "metric": "flow", "last_n": 50},
    )
    assert isinstance(message.content, str)
    assert len(message.content) < 12_000
    result = json.loads(message.content)
    assert len(result["last_rows"]["rows"]) == 50


def test_defaults_are_applied(fake_sdk: FakeSDK) -> None:
    tool = AperiodicOHLCV(api_key=API_KEY)
    call_json(tool, {key: RANGE[key] for key in RANGE if key != "interval"})
    _, kwargs = fake_sdk.calls[-1]
    assert kwargs["interval"] == "1h"
    assert kwargs["timestamp"] == "exchange"


def test_derivatives_pass_metric(fake_sdk: FakeSDK) -> None:
    fake_sdk.frame = pd.DataFrame(
        {
            "time": pd.date_range("2025-05-01", periods=4, freq="1h"),
            "funding_rate": [0.0001, None, -0.0002, 0.00005],
        }
    )
    result = call_json(
        AperiodicDerivatives(api_key=API_KEY), {**RANGE, "metric": "funding"}
    )
    assert fake_sdk.calls[-1][0] == "get_derivative_metrics_async"
    assert fake_sdk.calls[-1][1]["metric"] == "funding"
    stats = result["stats"]["funding_rate"]
    assert stats == {
        "first": 0.0001,
        "last": 5e-05,
        "min": -0.0002,
        "max": 0.0001,
        "mean": pytest.approx(-1.666667e-05),
    }
    assert result["last_rows"]["rows"][1] == ["2025-05-01 01:00", None]


def test_metrics_default_columns_are_capped(fake_sdk: FakeSDK) -> None:
    fake_sdk.frame = wide_frame(columns=12)
    result = call_json(AperiodicMetrics(api_key=API_KEY), {**RANGE, "metric": "flow"})
    assert fake_sdk.calls[-1][1]["metric"] == "flow"
    assert list(result["stats"]) == [f"col_{index}" for index in range(8)]
    assert len(result["all_columns"]) == 12
    assert "columns=" in result["columns_note"]


def test_metrics_chosen_columns(fake_sdk: FakeSDK) -> None:
    fake_sdk.frame = wide_frame(columns=12)
    result = call_json(
        AperiodicMetrics(api_key=API_KEY),
        {**RANGE, "metric": "flow", "columns": ["col_11", "col_3"]},
    )
    assert list(result["stats"]) == ["col_11", "col_3"]
    assert result["last_rows"]["columns"] == ["time", "col_11", "col_3"]


def test_unknown_column_is_reported(fake_sdk: FakeSDK) -> None:
    fake_sdk.frame = wide_frame(columns=3)
    message = call(
        AperiodicMetrics(api_key=API_KEY),
        {**RANGE, "metric": "flow", "columns": ["nope"]},
    )
    assert message.status == "error"
    assert "Unknown column(s): nope" in str(message.content)
    assert "col_0, col_1, col_2" in str(message.content)


def test_empty_result_explains_itself(fake_sdk: FakeSDK) -> None:
    fake_sdk.frame = pd.DataFrame()
    result = call_json(AperiodicOHLCV(api_key=API_KEY), RANGE)
    assert result["rows"] == 0
    assert "aperiodic_symbol_search" in result["note"]


def test_no_key_falls_back_to_preview(fake_sdk: FakeSDK) -> None:
    result = call_json(AperiodicOHLCV(), RANGE)
    _, kwargs = fake_sdk.calls[-1]
    assert kwargs["preview"] is True
    assert kwargs["api_key"] is None
    assert result["access"] == "public preview (no API key)"


def test_env_key_is_used(fake_sdk: FakeSDK, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APERIODIC_API_KEY", "env-key")
    call_json(AperiodicOHLCV(), RANGE)
    assert fake_sdk.calls[-1][1]["api_key"] == "env-key"
    assert fake_sdk.calls[-1][1]["preview"] is False


def test_saved_login_key_is_used(
    fake_sdk: FakeSDK, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(aperiodic, "default_api_key", lambda: "saved-key")
    call_json(AperiodicOHLCV(), RANGE)
    assert fake_sdk.calls[-1][1]["api_key"] == "saved-key"
    assert fake_sdk.calls[-1][1]["preview"] is False


def test_preview_true_ignores_the_key(fake_sdk: FakeSDK) -> None:
    call_json(AperiodicOHLCV(api_key=API_KEY, preview=True), RANGE)
    assert fake_sdk.calls[-1][1]["api_key"] is None
    assert fake_sdk.calls[-1][1]["preview"] is True


def test_preview_false_requires_a_key(fake_sdk: FakeSDK) -> None:
    message = call(AperiodicOHLCV(preview=False), RANGE)
    assert message.status == "error"
    assert "No Aperiodic API key" in str(message.content)
    assert PRICING_URL in str(message.content)
    assert fake_sdk.calls == []


def test_api_refusal_is_returned_as_text(fake_sdk: FakeSDK) -> None:
    fake_sdk.error = aperiodic.APIError(
        "Interval 15s requires an Institutional plan", 403
    )
    message = call(AperiodicOHLCV(api_key=API_KEY), {**RANGE, "interval": "15s"})
    assert message.status == "error"
    assert "Aperiodic API error 403" in str(message.content)
    assert PRICING_URL in str(message.content)


def test_preview_refusal_points_to_the_catalog(fake_sdk: FakeSDK) -> None:
    fake_sdk.error = aperiodic.APIError(
        "Requested parameters do not match any available preview data", 400
    )
    message = call(AperiodicOHLCV(), {**RANGE, "interval": "1h"})
    assert message.status == "error"
    assert PREVIEW_URL in str(message.content)
    assert "free account key" in str(message.content)


def test_errors_can_raise(fake_sdk: FakeSDK) -> None:
    fake_sdk.error = aperiodic.APIError("Authorization Required", 401)
    tool = AperiodicOHLCV(api_key=API_KEY, handle_tool_error=False)
    with pytest.raises(ToolException, match="401"):
        tool.invoke(RANGE)


def test_unexpected_errors_propagate(fake_sdk: FakeSDK) -> None:
    fake_sdk.error = RuntimeError("bug")
    with pytest.raises(RuntimeError, match="bug"):
        AperiodicOHLCV(api_key=API_KEY).invoke(RANGE)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({**RANGE, "end_date": "2025-04-30"}, "end_date must be on or after"),
        ({**RANGE, "last_n": 51}, "last_n"),
        ({**RANGE, "exchange": "kraken"}, "exchange"),
        ({**RANGE, "interval": "2h"}, "interval"),
        ({**RANGE, "start_date": "May 1"}, "start_date"),
    ],
)
def test_bad_arguments_are_returned_as_text(
    fake_sdk: FakeSDK, args: dict[str, Any], expected: str
) -> None:
    message = call(AperiodicOHLCV(api_key=API_KEY), args)
    assert message.status == "error"
    assert str(message.content).startswith("Invalid arguments:")
    assert expected in str(message.content)
    assert fake_sdk.calls == []


def test_oversized_request_is_refused(fake_sdk: FakeSDK) -> None:
    message = call(
        AperiodicOHLCV(api_key=API_KEY, max_bars=1000),
        {
            **RANGE,
            "interval": "1m",
            "start_date": "2025-01-01",
            "end_date": "2025-01-02",
        },
    )
    assert message.status == "error"
    assert "2,880 1m intervals" in str(message.content)
    assert fake_sdk.calls == []


def test_estimate_bars() -> None:
    assert estimate_bars(date(2025, 5, 1), date(2025, 5, 31), "5m") == 8928
    assert estimate_bars(date(2025, 5, 1), date(2025, 5, 1), "15s") == 5760
    assert estimate_bars(date(2025, 1, 1), date(2025, 12, 31), "1d") == 365


def test_artifact_carries_the_full_frame(fake_sdk: FakeSDK) -> None:
    tool = AperiodicOHLCV(api_key=API_KEY, response_format="content_and_artifact")
    message = call(tool, RANGE)
    assert isinstance(message.artifact, pd.DataFrame)
    assert len(message.artifact) == 288
    assert json.loads(str(message.content))["rows"] == 288


async def test_async_invoke(fake_sdk: FakeSDK) -> None:
    tool = AperiodicMetrics(api_key=API_KEY)
    message = await tool.ainvoke(
        {
            "args": {**RANGE, "metric": "flow"},
            "id": "call-2",
            "name": tool.name,
            "type": "tool_call",
        }
    )
    assert message.status == "success"
    assert fake_sdk.calls[-1][0] == "get_metrics_async"


async def test_sync_invoke_inside_a_running_loop(fake_sdk: FakeSDK) -> None:
    result = AperiodicOHLCV(api_key=API_KEY).invoke(RANGE)
    assert json.loads(result)["rows"] == 288


def test_key_is_never_shown() -> None:
    tool = AperiodicOHLCV(api_key=API_KEY)
    assert API_KEY not in repr(tool)
    assert API_KEY not in str(tool.model_dump())
    assert API_KEY not in json.dumps(convert_to_openai_tool(tool))


def test_model_facing_schemas() -> None:
    for tool in AperiodicToolkit(api_key=API_KEY).get_tools():
        function = convert_to_openai_tool(tool)["function"]
        properties = function["parameters"]["properties"]
        assert "api_key" not in properties
        assert all(spec.get("description") for spec in properties.values())
    metrics = convert_to_openai_tool(AperiodicMetrics())["function"]["parameters"]
    assert metrics["required"] == [
        "exchange",
        "symbol",
        "start_date",
        "end_date",
        "metric",
    ]
    assert len(metrics["properties"]["metric"]["enum"]) == 14


def test_describe_error_wording() -> None:
    assert "Retry later" in describe_error(httpx.ConnectError("refused"), preview=False)
    assert "Retry later" in describe_error(
        aperiodic.DownloadError(2025, 5, RuntimeError("timeout")), preview=False
    )
    detailed = describe_error(
        aperiodic.APIError(
            "Invalid query parameters", 400, details=["symbol: must be an Atlas ID"]
        ),
        preview=False,
    )
    assert detailed == (
        "Aperiodic API error 400: Invalid query parameters "
        "(symbol: must be an Atlas ID)"
    )


# --- symbol search -------------------------------------------------------------


def search(tool: AperiodicSymbolSearch, **args: Any) -> dict[str, Any]:
    return call_json(tool, args)


def symbols_of(result: dict[str, Any]) -> list[tuple[str, str]]:
    return [(match["exchange"], match["symbol"]) for match in result["matches"]]


def test_search_with_key_uses_the_symbol_list(fake_sdk: FakeSDK) -> None:
    result = search(AperiodicSymbolSearch(api_key=API_KEY), query="TSLA")
    assert "symbol_list" not in result
    assert symbols_of(result)[:3] == [
        ("binance-futures", "perpetual-TSLA-USDT:USDT"),
        ("hyperliquid-perps", "perpetual-XYZ:TSLA-USDC:USDC"),
        ("okx-perps", "perpetual-TSLA-USDT:USDT"),
    ]
    # The contract that stopped trading comes after the live ones.
    assert symbols_of(result)[-1] == (
        "hyperliquid-perps",
        "perpetual-CASH:TSLA-USDT0:USDT0",
    )
    assert result["matches"][0]["first_day"] == "2026-02-01"
    assert result["total"] == 4
    symbol_calls = [kw for name, kw in fake_sdk.calls if name == "get_symbols_async"]
    assert {kw["exchange"] for kw in symbol_calls} == {
        "binance-futures",
        "okx-perps",
        "hyperliquid-perps",
    }
    assert all(kw["api_key"] == API_KEY for kw in symbol_calls)


def test_search_without_key_uses_public_coverage(fake_sdk: FakeSDK) -> None:
    result = search(AperiodicSymbolSearch(), query="BTC", exchange="binance-futures")
    assert "get_symbols_async" not in fake_sdk.names()
    assert "public coverage listing" in result["symbol_list"]
    assert symbols_of(result)[:2] == [
        ("binance-futures", "perpetual-BTC-USDC:USDC"),
        ("binance-futures", "perpetual-BTC-USDT:USDT"),
    ]
    # Days are merged across datasets: quotes start a day before trades.
    btc = next(m for m in result["matches"] if m["symbol"] == "perpetual-BTC-USDT:USDT")
    assert btc["first_day"] == "2019-12-31"


def test_search_ranks_exact_tickers_first(fake_sdk: FakeSDK) -> None:
    result = search(AperiodicSymbolSearch(api_key=API_KEY), query="btc")
    ranked = [symbol for _, symbol in symbols_of(result)]
    assert ranked.index("perpetual-BTCDOM-USDT:USDT") > ranked.index(
        "perpetual-BTC-USD:BTC"
    )
    assert "future-BTC-USDT:USDT-20250926" not in ranked


def test_search_dated_futures_on_request(fake_sdk: FakeSDK) -> None:
    result = search(
        AperiodicSymbolSearch(api_key=API_KEY),
        query="BTC",
        exchange="binance-futures",
        include_dated_futures=True,
    )
    ranked = [symbol for _, symbol in symbols_of(result)]
    assert "future-BTC-USDT:USDT-20250926" in ranked
    assert ranked.index("future-BTC-USDT:USDT-20250926") > ranked.index(
        "perpetual-BTC-USDT:USDT"
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("gold", {"perpetual-XAU-USDT:USDT", "perpetual-PAXG-USDT:USDT"}),
        ("S&P 500", {"perpetual-XYZ:SP500-USDC:USDC"}),
        ("BTCUSDT", {"perpetual-BTC-USDT:USDT"}),
        ("btc-usdc", {"perpetual-BTC-USDC:USDC"}),
        ("BTC/USDT perp", {"perpetual-BTC-USDT:USDT"}),
        ("XYZ:TSLA", {"perpetual-XYZ:TSLA-USDC:USDC"}),
        ("pepe", {"perpetual-1000PEPE-USDT:USDT"}),
        ("perpetual-xyz:tsla-usdc:usdc", {"perpetual-XYZ:TSLA-USDC:USDC"}),
    ],
)
def test_search_understands_queries(
    fake_sdk: FakeSDK, query: str, expected: set[str]
) -> None:
    result = search(AperiodicSymbolSearch(api_key=API_KEY), query=query)
    assert expected <= {symbol for _, symbol in symbols_of(result)}


def test_search_limit_and_no_match(fake_sdk: FakeSDK) -> None:
    tool = AperiodicSymbolSearch(api_key=API_KEY)
    limited = search(tool, query="BTC", limit=2)
    assert len(limited["matches"]) == 2
    assert limited["total"] > 2
    assert "Showing the best 2" in limited["note"]

    nothing = search(tool, query="ZZZZ")
    assert nothing["matches"] == []
    assert "No symbol matched" in nothing["note"]


def test_search_caches_symbol_lists(fake_sdk: FakeSDK) -> None:
    tool = AperiodicSymbolSearch(api_key=API_KEY)
    search(tool, query="BTC")
    search(tool, query="TSLA")
    assert fake_sdk.names().count("get_symbols_async") == 3
    assert fake_sdk.names().count("get_raw_coverage_async") == 1


def test_search_survives_missing_coverage_with_a_key(fake_sdk: FakeSDK) -> None:
    fake_sdk.coverage_error = aperiodic.APIError("Unavailable", 503)
    result = search(AperiodicSymbolSearch(api_key=API_KEY), query="TSLA")
    assert result["total"] == 4
    assert "first_day" not in result["matches"][0]


def test_search_without_key_reports_coverage_errors(fake_sdk: FakeSDK) -> None:
    fake_sdk.coverage_error = httpx.ConnectError("offline")
    message = call(AperiodicSymbolSearch(), {"query": "TSLA"})
    assert message.status == "error"
    assert "Could not reach Aperiodic" in str(message.content)


# --- toolkit -------------------------------------------------------------------


def test_toolkit_shares_settings() -> None:
    toolkit = AperiodicToolkit(api_key=API_KEY, preview=False, max_bars=10)
    tools = toolkit.get_tools()
    assert [tool.name for tool in tools] == [
        "aperiodic_symbol_search",
        "aperiodic_ohlcv",
        "aperiodic_derivatives",
        "aperiodic_metrics",
    ]
    for tool in tools:
        assert isinstance(tool, tools_module.AperiodicBaseTool)
        assert tool.api_key is not None
        assert tool.api_key.get_secret_value() == API_KEY
        assert tool.preview is False
    assert all(
        tool.max_bars == 10
        for tool in tools
        if isinstance(tool, tools_module._AperiodicDataTool)
    )


def test_toolkit_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APERIODIC_API_KEY", "env-key")
    tool = AperiodicToolkit().get_tools()[1]
    assert isinstance(tool, tools_module.AperiodicBaseTool)
    assert tool.api_key is not None
    assert tool.api_key.get_secret_value() == "env-key"


def test_descriptions_guide_the_model() -> None:
    for tool in AperiodicToolkit().get_tools():
        assert len(tool.description) < 1024
        if tool.name != "aperiodic_symbol_search":
            assert "aperiodic_symbol_search" in tool.description
            assert "perpetual-BTC-USDT:USDT" in tool.description
            for exchange in ("binance-futures", "okx-perps", "hyperliquid-perps"):
                assert exchange in tool.description
