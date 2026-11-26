"""The Aperiodic tools as one toolkit."""

from __future__ import annotations

from langchain_core.tools import BaseTool, BaseToolkit
from langchain_core.utils import secret_from_env
from pydantic import Field, SecretStr

from langchain_aperiodic._client import API_KEY_ENV
from langchain_aperiodic.tools import (
    AperiodicDerivatives,
    AperiodicMetrics,
    AperiodicOHLCV,
    AperiodicSymbolSearch,
)


class AperiodicToolkit(BaseToolkit):
    """Aperiodic market data tools: symbol search, OHLCV, derivatives and metrics.

    Point-in-time market data for perpetual futures on Binance, OKX and
    Hyperliquid: crypto, tokenized stocks, indices and commodities, delisted
    contracts included. Every tool answers with a compact JSON summary sized for a
    model's context, not the full series.

    Setup:
        Install ``langchain-aperiodic`` and set ``APERIODIC_API_KEY`` (make a key at
        https://aperiodic.io/home/api). Without a key the tools use Aperiodic's
        public preview, which serves only a small fixed sample.

        .. code-block:: bash

            pip install -U langchain-aperiodic
            export APERIODIC_API_KEY="your-api-key"

    Key init args:
        api_key: SecretStr | None
            Aperiodic API key. Read from ``APERIODIC_API_KEY`` when not passed.
        preview: bool | None
            ``None`` uses a key when one is found, else the public preview.
            ``True`` always uses the preview; ``False`` requires a key.
        max_bars: int
            Largest request (in intervals) the data tools accept.

    Instantiate:
        .. code-block:: python

            from langchain_aperiodic import AperiodicToolkit

            toolkit = AperiodicToolkit()

    Tools:
        .. code-block:: python

            toolkit.get_tools()

        .. code-block:: none

            [AperiodicSymbolSearch(name='aperiodic_symbol_search', ...),
             AperiodicOHLCV(name='aperiodic_ohlcv', ...),
             AperiodicDerivatives(name='aperiodic_derivatives', ...),
             AperiodicMetrics(name='aperiodic_metrics', ...)]

    Use within an agent:
        .. code-block:: python

            from langchain.agents import create_agent

            agent = create_agent(model, toolkit.get_tools())
            result = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "How did BTC funding on Binance move in "
                            "May 2025?",
                        }
                    ]
                }
            )
    """

    api_key: SecretStr | None = Field(
        default_factory=secret_from_env(API_KEY_ENV, default=None)
    )
    """Aperiodic API key. Read from ``APERIODIC_API_KEY`` when not passed."""

    preview: bool | None = None
    """``None``: use the key when one is found, else the public preview."""

    max_bars: int = 250_000
    """Largest request, in intervals, the data tools accept."""

    def get_tools(self) -> list[BaseTool]:
        """The symbol search tool first, then the data tools."""
        return [
            AperiodicSymbolSearch(api_key=self.api_key, preview=self.preview),
            AperiodicOHLCV(
                api_key=self.api_key, preview=self.preview, max_bars=self.max_bars
            ),
            AperiodicDerivatives(
                api_key=self.api_key, preview=self.preview, max_bars=self.max_bars
            ),
            AperiodicMetrics(
                api_key=self.api_key, preview=self.preview, max_bars=self.max_bars
            ),
        ]
