"""Aperiodic tools for LangChain.

Each tool fetches one dataset through the ``aperiodic`` SDK and answers with a
compact JSON summary (row count, first and last interval, statistics and the
last few rows), never the full series, so a result fits in a model's context.

To work with the full data, call the SDK directly (``aperiodic.get_ohlcv``,
``aperiodic.get_derivative_metrics``, ``aperiodic.get_metrics``), or construct a
tool with ``response_format="content_and_artifact"``: invoked with a tool call,
it returns a ``ToolMessage`` whose ``artifact`` is the full pandas DataFrame,
while the model still sees only the summary.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from datetime import date
from typing import Any, ClassVar, Literal, Self

import pandas as pd
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool, ToolException
from langchain_core.utils import secret_from_env
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    SecretStr,
    ValidationError,
    model_validator,
)
from pydantic.v1 import ValidationError as ValidationErrorV1

from langchain_aperiodic._client import (
    API_KEY_ENV,
    Coverage,
    Dataset,
    fetch_coverage,
    fetch_frame,
    fetch_symbols,
    resolve_access,
    run_sync,
)
from langchain_aperiodic._summary import (
    DEFAULT_LAST_ROWS,
    MAX_LAST_ROWS,
    summarize_frame,
)
from langchain_aperiodic._symbols import find_matches

ExchangeName = Literal["binance-futures", "okx-perps", "hyperliquid-perps"]
IntervalName = Literal["15s", "30s", "1m", "5m", "15m", "30m", "1h", "4h", "1d"]
TimestampName = Literal["exchange", "true"]
DerivativeMetricName = Literal["funding", "open_interest", "basis", "derivative_price"]
MetricName = Literal[
    "flow",
    "trade_size",
    "impact",
    "slippage",
    "vtwap",
    "range",
    "returns",
    "updownticks",
    "run_structure",
    "l1_price",
    "l1_imbalance",
    "l1_liquidity",
    "l2_imbalance",
    "l2_liquidity",
]

EXCHANGES: tuple[ExchangeName, ...] = (
    "binance-futures",
    "okx-perps",
    "hyperliquid-perps",
)

MAX_SEARCH_RESULTS = 50

SYMBOL_HELP = (
    "Symbols are Atlas ids: perpetual-BTC-USDT:USDT (binance-futures, okx-perps), "
    "perpetual-BTC-USDC:USDC (hyperliquid-perps), perpetual-XYZ:TSLA-USDC:USDC (a "
    "Hyperliquid HIP-3 market; XYZ is its dex). If unsure of a symbol or its dates, "
    "call aperiodic_symbol_search first."
)

RANGE_HELP = (
    "Exchanges: binance-futures, okx-perps, hyperliquid-perps. Dates are UTC days, "
    "end_date inclusive; result times are UTC interval starts. Use a coarse interval "
    "(1h, 4h, 1d) for long ranges."
)

SUMMARY_HELP = (
    "Returns a compact JSON summary, not the full series: row count, first/last "
    "time, per-column first/last/min/max/mean and the last_n rows. Refusals (plan "
    "or preview limits) come back as an error message."
)


def _validation_error_message(error: ValidationError | ValidationErrorV1) -> str:
    if isinstance(error, ValidationError):
        problems = "; ".join(
            ": ".join(
                part
                for part in (".".join(str(p) for p in item["loc"]), item["msg"])
                if part
            )
            for item in error.errors()
        )
        return f"Invalid arguments: {problems}"
    return f"Invalid arguments: {error}"


class AperiodicBaseTool(BaseTool):
    """Shared settings of the Aperiodic tools: the API key and preview mode.

    Setup:
        Install ``langchain-aperiodic`` and set ``APERIODIC_API_KEY`` (make a key at
        https://aperiodic.io/home/api). Without a key the tools use Aperiodic's
        public preview, which serves only a small fixed sample.

        .. code-block:: bash

            pip install -U langchain-aperiodic
            export APERIODIC_API_KEY="your-api-key"

    Errors from the API (an unknown symbol format, a request outside the key's
    plan, a preview refusal) are returned to the model as the tool's output, so an
    agent can correct its next call. Set ``handle_tool_error=False`` to raise
    ``ToolException`` instead.
    """

    api_key: SecretStr | None = Field(
        default_factory=secret_from_env(API_KEY_ENV, default=None)
    )
    """Aperiodic API key. Read from ``APERIODIC_API_KEY`` when not passed; the key
    saved by ``aperiodic.login()`` is used when neither is set."""

    preview: bool | None = None
    """``None``: use the key when one is found, else the public preview.
    ``True``: always use the public preview. ``False``: require a key."""

    handle_tool_error: bool | str | Callable[[ToolException], str] | None = True
    handle_validation_error: (
        bool | str | Callable[[ValidationError | ValidationErrorV1], str] | None
    ) = _validation_error_message

    def _access(self) -> tuple[str | None, bool]:
        key = self.api_key.get_secret_value() if self.api_key else None
        return resolve_access(key, self.preview)


class _RangeInput(BaseModel):
    exchange: ExchangeName = Field(
        description="Venue: binance-futures, okx-perps or hyperliquid-perps."
    )
    symbol: str = Field(
        description=(
            "Atlas symbol id, e.g. perpetual-BTC-USDT:USDT (Binance, OKX), "
            "perpetual-BTC-USDC:USDC (Hyperliquid) or perpetual-XYZ:TSLA-USDC:USDC "
            "(Hyperliquid HIP-3). Find it with aperiodic_symbol_search."
        )
    )
    start_date: date = Field(description="First UTC day, YYYY-MM-DD.")
    end_date: date = Field(description="Last UTC day, YYYY-MM-DD (inclusive).")
    interval: IntervalName = Field(
        default="1h",
        description="Bar length. 15s and 30s are not available on every plan.",
    )
    timestamp: TimestampName = Field(
        default="exchange",
        description=(
            "'exchange': times reported by the venue. 'true': when the data reached "
            "Aperiodic's servers."
        ),
    )
    last_n: int = Field(
        default=DEFAULT_LAST_ROWS,
        ge=0,
        le=MAX_LAST_ROWS,
        description=f"How many of the latest rows to include (0-{MAX_LAST_ROWS}).",
    )

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        return self


class AperiodicOHLCVInput(_RangeInput):
    """Arguments of aperiodic_ohlcv."""


class AperiodicDerivativesInput(_RangeInput):
    """Arguments of aperiodic_derivatives."""

    metric: DerivativeMetricName = Field(
        description=(
            "funding: funding rate. open_interest: open interest in contracts and "
            "notional. basis: perpetual vs index price, also in bps. "
            "derivative_price: last, mark and index prices."
        )
    )
    columns: list[str] | None = Field(
        default=None,
        description="Columns to summarize; all of them when left out.",
    )


class AperiodicMetricsInput(_RangeInput):
    """Arguments of aperiodic_metrics."""

    metric: MetricName = Field(
        description=(
            "flow: taker buy/sell volume and counts, volume delta, flow toxicity, by "
            "order size. trade_size: volume and counts by order size. impact: price "
            "impact (Amihud, Kyle lambda). slippage: taker slippage in bps. vtwap: "
            "VWAP and TWAP. range: high-low range and price distribution. returns: "
            "realized volatility, jumps, autocorrelation. updownticks: uptick and "
            "downtick counts and volumes. run_structure: runs of same-side trades. "
            "l1_price: best bid/ask and mid. l1_imbalance: top-of-book imbalance. "
            "l1_liquidity: spread and top-of-book depth. l2_imbalance and "
            "l2_liquidity: order book imbalance and depth at several levels."
        )
    )
    columns: list[str] | None = Field(
        default=None,
        description=(
            "Columns to summarize. Left out, the first 8 are summarized and the "
            "result lists all column names."
        ),
    )


_INTERVAL_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def estimate_bars(start_date: date, end_date: date, interval: str) -> int:
    """Upper bound on the rows a request returns."""
    match = re.fullmatch(r"(\d+)([smhd])", interval)
    if not match:
        return 0
    seconds = int(match.group(1)) * _INTERVAL_SECONDS[match.group(2)]
    days = (end_date - start_date).days + 1
    return days * 86400 // seconds


class _AperiodicDataTool(AperiodicBaseTool):
    """A tool that fetches one dataset and answers with its summary."""

    max_bars: int = 250_000
    """Refuse requests that would return more rows than this (``days`` times
    bars per day), so one call cannot download months of 1-minute data."""

    dataset: ClassVar[Dataset]

    async def _summarize(
        self,
        *,
        metric: str | None,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str,
        timestamp: str,
        last_n: int,
        columns: list[str] | None = None,
    ) -> str | tuple[str, pd.DataFrame]:
        bars = estimate_bars(start_date, end_date, interval)
        if bars > self.max_bars:
            raise ToolException(
                f"This request spans about {bars:,} {interval} intervals, more than "
                f"this tool's limit of {self.max_bars:,}. Use a coarser interval or a "
                "shorter date range."
            )
        api_key, preview = self._access()
        frame = await fetch_frame(
            self.dataset,
            metric=metric,
            exchange=exchange,
            symbol=symbol,
            interval=interval,
            timestamp=timestamp,
            start_date=start_date,
            end_date=end_date,
            api_key=api_key,
            preview=preview,
        )
        request: dict[str, Any] = {
            "exchange": exchange,
            "symbol": symbol,
            "dataset": metric or self.dataset,
            "interval": interval,
            "timestamp": timestamp,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
        }
        if preview:
            request["access"] = "public preview (no API key)"
        summary = summarize_frame(
            frame,
            request=request,
            last_n=last_n,
            columns=columns,
            ohlcv=self.dataset == "ohlcv",
        )
        content = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
        if self.response_format == "content_and_artifact":
            return content, frame
        return content


class AperiodicOHLCV(_AperiodicDataTool):
    """OHLCV price bars for a perpetual futures contract.

    Setup:
        Install ``langchain-aperiodic`` and set ``APERIODIC_API_KEY``. Without a key
        only the public preview sample is served.

        .. code-block:: bash

            pip install -U langchain-aperiodic
            export APERIODIC_API_KEY="your-api-key"

    Instantiation:
        .. code-block:: python

            from langchain_aperiodic import AperiodicOHLCV

            tool = AperiodicOHLCV()

    Invocation with args:
        .. code-block:: python

            tool.invoke(
                {
                    "exchange": "binance-futures",
                    "symbol": "perpetual-BTC-USDT:USDT",
                    "interval": "5m",
                    "start_date": "2025-05-01",
                    "end_date": "2025-05-31",
                    "last_n": 3,
                }
            )

        .. code-block:: none

            {"exchange":"binance-futures","symbol":"perpetual-BTC-USDT:USDT",
             "dataset":"ohlcv","interval":"5m",...,"rows":8928,
             "first_time":"2025-05-01 00:00","last_time":"2025-05-31 23:55",
             "period":{"open":...,"high":...,"low":...,"close":...,
             "change_pct":...,"volume":...},"last_rows":{...}}

    Invocation with ToolCall:
        .. code-block:: python

            tool.invoke(
                {
                    "args": {
                        "exchange": "binance-futures",
                        "symbol": "perpetual-BTC-USDT:USDT",
                        "interval": "5m",
                        "start_date": "2025-05-01",
                        "end_date": "2025-05-31",
                    },
                    "id": "1",
                    "name": tool.name,
                    "type": "tool_call",
                }
            )

    The full DataFrame:
        Construct the tool with ``response_format="content_and_artifact"`` to get it
        as ``ToolMessage.artifact`` (the model sees only the summary), or call
        ``aperiodic.get_ohlcv(..., output="pandas")`` directly.
    """

    name: str = "aperiodic_ohlcv"
    description: str = (
        "Get OHLCV price bars for a perpetual futures contract from Aperiodic: "
        "crypto, tokenized stocks, indices and commodities on Binance, OKX and "
        "Hyperliquid, delisted contracts included. The result's period block is the "
        "whole range as one bar (open, high, low, close, change_pct, volume). "
        f"{SUMMARY_HELP} {SYMBOL_HELP} {RANGE_HELP}"
    )
    args_schema: type[BaseModel] = AperiodicOHLCVInput
    dataset: ClassVar[Dataset] = "ohlcv"

    def _run(
        self,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> str | tuple[str, pd.DataFrame]:
        return run_sync(
            self._summarize(
                metric=None,
                exchange=exchange,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                interval=interval,
                timestamp=timestamp,
                last_n=last_n,
            )
        )

    async def _arun(
        self,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> str | tuple[str, pd.DataFrame]:
        return await self._summarize(
            metric=None,
            exchange=exchange,
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            interval=interval,
            timestamp=timestamp,
            last_n=last_n,
        )


class AperiodicDerivatives(_AperiodicDataTool):
    """Funding rate, open interest, basis and mark/index prices of a perpetual.

    Setup:
        Install ``langchain-aperiodic`` and set ``APERIODIC_API_KEY``. Without a key
        only the public preview sample is served.

        .. code-block:: bash

            pip install -U langchain-aperiodic
            export APERIODIC_API_KEY="your-api-key"

    Instantiation:
        .. code-block:: python

            from langchain_aperiodic import AperiodicDerivatives

            tool = AperiodicDerivatives()

    Invocation with args:
        .. code-block:: python

            tool.invoke(
                {
                    "metric": "funding",
                    "exchange": "binance-futures",
                    "symbol": "perpetual-BTC-USDT:USDT",
                    "interval": "5m",
                    "start_date": "2025-05-01",
                    "end_date": "2025-05-31",
                }
            )

        .. code-block:: none

            {"exchange":"binance-futures",...,"dataset":"funding","rows":8928,
             "stats":{"funding_rate":{"first":...,"last":...,"min":...,"max":...,
             "mean":...},...},"last_rows":{...}}

    The full DataFrame:
        Construct the tool with ``response_format="content_and_artifact"``, or call
        ``aperiodic.get_derivative_metrics(..., output="pandas")`` directly.
    """

    name: str = "aperiodic_derivatives"
    description: str = (
        "Get derivatives data for a perpetual futures contract from Aperiodic: "
        "funding (funding rate), open_interest (contracts and notional), basis "
        "(perpetual vs index price) or derivative_price (last, mark and index "
        f"prices). {SUMMARY_HELP} {SYMBOL_HELP} {RANGE_HELP}"
    )
    args_schema: type[BaseModel] = AperiodicDerivativesInput
    dataset: ClassVar[Dataset] = "derivatives"

    def _run(
        self,
        metric: str,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: list[str] | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> str | tuple[str, pd.DataFrame]:
        return run_sync(
            self._summarize(
                metric=metric,
                exchange=exchange,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                interval=interval,
                timestamp=timestamp,
                last_n=last_n,
                columns=columns,
            )
        )

    async def _arun(
        self,
        metric: str,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: list[str] | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> str | tuple[str, pd.DataFrame]:
        return await self._summarize(
            metric=metric,
            exchange=exchange,
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            interval=interval,
            timestamp=timestamp,
            last_n=last_n,
            columns=columns,
        )


class AperiodicMetrics(_AperiodicDataTool):
    """Order flow, liquidity and market microstructure metrics of a perpetual.

    Setup:
        Install ``langchain-aperiodic`` and set ``APERIODIC_API_KEY``. Without a key
        only the public preview sample is served.

        .. code-block:: bash

            pip install -U langchain-aperiodic
            export APERIODIC_API_KEY="your-api-key"

    Instantiation:
        .. code-block:: python

            from langchain_aperiodic import AperiodicMetrics

            tool = AperiodicMetrics()

    Invocation with args:
        .. code-block:: python

            tool.invoke(
                {
                    "metric": "l1_liquidity",
                    "exchange": "binance-futures",
                    "symbol": "perpetual-BTC-USDT:USDT",
                    "interval": "5m",
                    "start_date": "2025-05-01",
                    "end_date": "2025-05-31",
                    "columns": ["spread_bps", "total_dollar_depth"],
                }
            )

        .. code-block:: none

            {"exchange":"binance-futures",...,"dataset":"l1_liquidity","rows":8928,
             "stats":{"spread_bps":{...},"total_dollar_depth":{...}},
             "last_rows":{...}}

    The full DataFrame:
        Construct the tool with ``response_format="content_and_artifact"``, or call
        ``aperiodic.get_metrics(..., output="pandas")`` directly.
    """

    name: str = "aperiodic_metrics"
    description: str = (
        "Get order flow, liquidity and market microstructure metrics for a "
        "perpetual futures contract from Aperiodic, computed per interval from "
        "trades and the order book (see metric). Datasets have many columns: pass "
        "columns to pick the ones you need (the result lists all of them). "
        f"{SUMMARY_HELP} {SYMBOL_HELP} {RANGE_HELP}"
    )
    args_schema: type[BaseModel] = AperiodicMetricsInput
    dataset: ClassVar[Dataset] = "metrics"

    def _run(
        self,
        metric: str,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: list[str] | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> str | tuple[str, pd.DataFrame]:
        return run_sync(
            self._summarize(
                metric=metric,
                exchange=exchange,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                interval=interval,
                timestamp=timestamp,
                last_n=last_n,
                columns=columns,
            )
        )

    async def _arun(
        self,
        metric: str,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: list[str] | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> str | tuple[str, pd.DataFrame]:
        return await self._summarize(
            metric=metric,
            exchange=exchange,
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            interval=interval,
            timestamp=timestamp,
            last_n=last_n,
            columns=columns,
        )


class AperiodicSymbolSearchInput(BaseModel):
    """Arguments of aperiodic_symbol_search."""

    query: str = Field(
        min_length=1,
        description=(
            "Asset ticker or name, e.g. 'BTC', 'TSLA', 'XAU', 'gold', 'S&P 500', or "
            "'BTC-USDT' to fix the quote currency. A full Atlas id checks that it "
            "exists."
        ),
    )
    exchange: ExchangeName | None = Field(
        default=None,
        description="Limit to one venue; all three when left out.",
    )
    include_dated_futures: bool = Field(
        default=False,
        description="Also list dated (expiring) futures, e.g. Binance quarterlies.",
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=MAX_SEARCH_RESULTS,
        description=f"Most matches to return (1-{MAX_SEARCH_RESULTS}).",
    )


class AperiodicSymbolSearch(AperiodicBaseTool):
    """Find the Atlas symbol ids of an asset's perpetual contracts on each venue.

    With an API key it searches the symbol list Aperiodic serves for each venue;
    without one it searches the public coverage listing, which holds nearly all of
    the same contracts. Lists are cached for ``cache_seconds``.

    Setup:
        .. code-block:: bash

            pip install -U langchain-aperiodic
            export APERIODIC_API_KEY="your-api-key"  # optional for this tool

    Instantiation:
        .. code-block:: python

            from langchain_aperiodic import AperiodicSymbolSearch

            tool = AperiodicSymbolSearch()

    Invocation with args:
        .. code-block:: python

            tool.invoke({"query": "TSLA"})

        .. code-block:: none

            {"query":"TSLA","matches":[{"exchange":"binance-futures",
             "symbol":"perpetual-TSLA-USDT:USDT","first_day":"2026-02-01",
             "last_day":"..."},{"exchange":"hyperliquid-perps",
             "symbol":"perpetual-XYZ:TSLA-USDC:USDC",...},...],"total":...}
    """

    name: str = "aperiodic_symbol_search"
    description: str = (
        "Find Aperiodic symbol ids for an asset across perpetual futures on "
        "binance-futures, okx-perps and hyperliquid-perps: crypto, tokenized stocks "
        "(TSLA, NVDA, AAPL), indices (SPX, US500) and commodities (XAU, GOLD, WTI), "
        "delisted contracts included. Search by ticker or common name. Returns "
        "exchange, symbol id and first_day/last_day, the first and last UTC day "
        "Aperiodic has data for the contract (a last_day in the past means it "
        "stopped trading). Call this before the other Aperiodic tools when unsure of "
        "a symbol id or its dates."
    )
    args_schema: type[BaseModel] = AperiodicSymbolSearchInput

    cache_seconds: float = 3600.0
    """How long symbol lists are reused before being fetched again."""

    _symbol_cache: dict[str, tuple[float, list[str]]] = PrivateAttr(
        default_factory=dict
    )
    _coverage_cache: tuple[float, Coverage] | None = PrivateAttr(default=None)

    def _fresh(self, fetched_at: float) -> bool:
        return time.monotonic() - fetched_at < self.cache_seconds

    async def _symbols(self, exchange: str, api_key: str) -> list[str]:
        cached = self._symbol_cache.get(exchange)
        if cached and self._fresh(cached[0]):
            return cached[1]
        symbols = await fetch_symbols(exchange, api_key)
        self._symbol_cache[exchange] = (time.monotonic(), symbols)
        return symbols

    async def _coverage(self, *, required: bool) -> Coverage:
        cached = self._coverage_cache
        if cached and self._fresh(cached[0]):
            return cached[1]
        try:
            coverage = await fetch_coverage()
        except ToolException:
            if required:
                raise
            return {}
        self._coverage_cache = (time.monotonic(), coverage)
        return coverage

    async def _search(
        self,
        query: str,
        exchange: str | None,
        include_dated_futures: bool,
        limit: int,
    ) -> str:
        api_key, preview = self._access()
        venues: list[str] = [exchange] if exchange else list(EXCHANGES)
        if api_key and not preview:
            coverage, lists = await asyncio.gather(
                self._coverage(required=False),
                asyncio.gather(*(self._symbols(venue, api_key) for venue in venues)),
            )
            symbols = dict(zip(venues, lists, strict=True))
        else:
            coverage = await self._coverage(required=True)
            symbols = {venue: list(coverage.get(venue, {})) for venue in venues}

        matches = find_matches(
            query, symbols, coverage, include_dated_futures=include_dated_futures
        )
        result: dict[str, Any] = {"query": query}
        if preview:
            result["symbol_list"] = (
                "public coverage listing (no API key set); it may miss a few "
                "contracts the full symbol list has"
            )
        result["matches"] = [
            {
                key: value
                for key, value in (
                    ("exchange", match.exchange),
                    ("symbol", match.symbol),
                    ("first_day", match.first_day),
                    ("last_day", match.last_day),
                )
                if value is not None
            }
            for match in matches[:limit]
        ]
        result["total"] = len(matches)
        if not matches:
            result["note"] = (
                "No symbol matched. Search by ticker without the quote currency "
                "(BTC, ETH, TSLA, XAU, GOLD). Hyperliquid HIP-3 markets carry a dex "
                "prefix, e.g. XYZ:TSLA."
            )
        elif len(matches) > limit:
            result["note"] = (
                f"Showing the best {limit} of {len(matches)}. Narrow by exchange or "
                "quote currency (e.g. 'BTC-USDT'), or raise limit."
            )
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

    def _run(
        self,
        query: str,
        exchange: str | None = None,
        include_dated_futures: bool = False,
        limit: int = 20,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> str:
        return run_sync(self._search(query, exchange, include_dated_futures, limit))

    async def _arun(
        self,
        query: str,
        exchange: str | None = None,
        include_dated_futures: bool = False,
        limit: int = 20,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> str:
        return await self._search(query, exchange, include_dated_futures, limit)
