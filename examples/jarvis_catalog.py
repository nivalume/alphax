"""Backtest bars from a Jarvis catalog: Jarvis stores the data, alphax reads and runs it.

    python examples/jarvis_catalog.py                                    # synthetic bars, temporary catalog
    python examples/jarvis_catalog.py --catalog DIR                      # an existing catalog; DIR is only read
    python examples/jarvis_catalog.py --catalog DIR --sync --start 2024-01-01   # fetch Binance bars into DIR first

A catalog is the directory Jarvis writes Parquet bars into: ``BinanceClient``
syncs public Binance bars without a server, ``JarvisClient.data.sync_bars``
downloads from a Jarvis server, and ``LocalMarketData`` reads either back.
Instrument IDs follow Jarvis: ``BTCUSDT.BINANCE`` is spot,
``BTCUSDT-PERP.BINANCE`` the USD-M perpetual.
"""
import argparse
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import alphax
import numpy as np
import pyarrow as pa
from jarvis.io import BAR_SCHEMA
from jarvis.sdk import BinanceClient, DataQuery, LocalMarketData

SPEC = "1-DAY-LAST"
DAY = 86_400 * 10**9
PAIRS = ((5, 20), (10, 50), (20, 100))


@alphax.strategy
def ma_cross(data, fast=10, slow=50):
    values = alphax.factors(
        data,
        fast=f"Mean($close, {fast})",
        slow=f"Mean($close, {slow})",
    )
    return (
        alphax.crossed_above(values["fast"], values["slow"]),
        alphax.crossed_above(values["slow"], values["fast"]),
    )


def write_synthetic(catalog_dir, symbols, days=400):
    """Random-walk daily bars, written through Jarvis as any client would write them."""
    rng = np.random.default_rng(20261212)
    local = LocalMarketData(catalog_dir)
    for symbol in symbols:
        close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, days))
        open_ = np.concatenate(([close[0]], close[:-1]))
        price = lambda values: [Decimal(f"{value:.8f}") for value in values]  # noqa: E731
        local.write_bars(symbol, SPEC, pa.table(
            {
                "instrument_id": [symbol] * days,
                "open": price(open_),
                "high": price(np.maximum(open_, close) * 1.01),
                "low": price(np.minimum(open_, close) * 0.99),
                "close": price(close),
                "volume": price(rng.uniform(1_000.0, 2_000.0, days)),
                "ts_open": [day * DAY for day in range(days)],
                "ts_close": [(day + 1) * DAY for day in range(days)],
            },
            schema=BAR_SCHEMA,
        ))


def run(catalog_dir, symbols, start=None, end=None):
    """Read the symbols' bars from the catalog and sweep the moving-average pairs."""
    query = DataQuery(instrument_ids=symbols, start=start, end=end)
    panel = alphax.data.load_bars(LocalMarketData(catalog_dir), SPEC, query)
    coverage = ", ".join(f"{one}={share:.0%}" for one, share in zip(panel.instruments, panel.coverage()))
    # Trade only the days every symbol has a bar, so no column trades on a gap.
    panel = panel.drop_missing()
    portfolio = ma_cross.sweep(
        panel,
        params=[{"fast": fast, "slow": slow} for fast, slow in PAIRS],
        init_cash=10_000.0,
        fees=0.001,
    )
    labels = [(fast, slow, str(one)) for fast, slow in PAIRS for one in panel.instruments]
    sharpe = portfolio.traded_only(portfolio.sharpe_ratio())
    best = int(np.nanargmax(sharpe))
    fast, slow, symbol = labels[best]
    print(f"{panel.n_rows} {panel.bar_spec} bars x {panel.n_cols} symbols, coverage={coverage}")
    print(f"best: fast={fast}, slow={slow}, symbol={symbol}, sharpe={sharpe[best]:.2f}, "
          f"return={portfolio.total_return()[best]:.1%}")
    return portfolio


def _day(value):
    return datetime.fromisoformat(value).replace(tzinfo=UTC) if value else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default="BTCUSDT.BINANCE,ETHUSDT.BINANCE")
    parser.add_argument("--catalog", type=Path, help="Jarvis catalog directory; synthetic data when omitted")
    parser.add_argument("--sync", action="store_true", help="download Binance bars into --catalog first")
    parser.add_argument("--start", help="first UTC day, e.g. 2024-01-01")
    parser.add_argument("--end", help="UTC day after the last one")
    args = parser.parse_args()
    symbols = [one.strip() for one in args.symbols.split(",") if one.strip()]
    start, end = _day(args.start), _day(args.end)

    if args.catalog is None:
        if args.sync:
            parser.error("--sync needs --catalog")
        with TemporaryDirectory() as directory:
            write_synthetic(directory, symbols)
            run(directory, symbols, start, end)
        print("synthetic prices: these numbers demonstrate the pipeline, not a strategy result")
        return
    if args.sync:
        with BinanceClient(args.catalog) as client:
            client.sync_bars(SPEC, DataQuery(instrument_ids=symbols, start=start, end=end))
    run(args.catalog, symbols, start, end)


if __name__ == "__main__":
    main()
