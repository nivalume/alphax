"""Jarvis bars read into the engine's panel."""
import subprocess
import sys
from decimal import Decimal

import alphax
import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("jarvis.sdk")
from jarvis.io import BAR_SCHEMA  # noqa: E402 - skipped above without alphax-trader[data]
from jarvis.models import BarSpecification, InstrumentId  # noqa: E402 - skipped above without alphax-trader[data]
from jarvis.sdk import DataQuery, LocalMarketData  # noqa: E402 - skipped above without alphax-trader[data]

N = np.nan
DAY = 86_400 * 10**9
SPEC = "1-DAY-LAST"
BTC, ETH = "BTCUSDT.BINANCE", "ETHUSDT.BINANCE"


def bars(instrument, days, closes, volumes=None):
    """Daily Jarvis bars opening at the given day numbers and closing a day later."""
    prices = [Decimal(str(close)) for close in closes]
    return pa.table(
        {
            "instrument_id": [instrument] * len(days),
            "open": prices,
            "high": [price + 1 for price in prices],
            "low": [price - 1 for price in prices],
            "close": prices,
            "volume": volumes if volumes is not None else [Decimal(1)] * len(days),
            "ts_open": [day * DAY for day in days],
            "ts_close": [(day + 1) * DAY for day in days],
        },
        schema=BAR_SCHEMA,
    )


class Returns:
    """A source that hands back a fixed table whatever is asked, as a faulty provider might."""

    def __init__(self, table):
        self.table = table

    def bars(self, bar_spec, query):
        return self.table


@pytest.fixture
def catalog(tmp_path):
    local = LocalMarketData(tmp_path)
    local.write_bars(BTC, SPEC, bars(BTC, [0, 1, 2], [100.0, 101.5, 99.0]))
    # ETH skips day 1, and its venue reported no volume on day 0.
    local.write_bars(ETH, SPEC, bars(ETH, [0, 2], [10.0, 12.0], volumes=[None, Decimal(3)]))
    return local


def test_jarvis_bars_become_a_panel_on_their_close_times(catalog):
    panel = alphax.data.load_bars(catalog, SPEC, DataQuery(instrument_ids=[ETH, BTC]))

    assert panel.instruments == (InstrumentId.from_str(ETH), InstrumentId.from_str(BTC))
    assert panel.bar_spec == BarSpecification.from_str(SPEC)
    np.testing.assert_array_equal(panel.time, [DAY, 2 * DAY, 3 * DAY])
    np.testing.assert_array_equal(panel.close, [[10.0, 100.0], [N, 101.5], [12.0, 99.0]])
    np.testing.assert_array_equal(panel.high[:, 1], [101.0, 102.5, 100.0])
    np.testing.assert_array_equal(panel.volume, [[N, 1.0], [N, 1.0], [3.0, 1.0]])
    assert panel.close.dtype == np.float64 and panel.close.flags.f_contiguous
    np.testing.assert_array_equal(panel.coverage(), [2 / 3, 1.0])

    dropped = panel.drop_missing()
    np.testing.assert_array_equal(dropped.time, [DAY, 3 * DAY])
    np.testing.assert_array_equal(dropped.close, [[10.0, 100.0], [12.0, 99.0]])
    assert dropped.instruments == panel.instruments and dropped.bar_spec == panel.bar_spec


def test_the_query_window_and_repeated_ids_pass_through(catalog):
    query = DataQuery(instrument_ids=[BTC, InstrumentId.from_str(BTC)], start=DAY, end=3 * DAY)
    panel = alphax.data.load_bars(catalog, BarSpecification.from_str(SPEC), query)

    assert panel.instruments == (InstrumentId.from_str(BTC),)
    # Jarvis windows by open time; the panel's rows are the matching close times.
    np.testing.assert_array_equal(panel.time, [2 * DAY, 3 * DAY])
    np.testing.assert_array_equal(panel.close[:, 0], [101.5, 99.0])


def test_a_universe_or_an_instrument_without_bars_is_refused(catalog):
    with pytest.raises(ValueError, match="instrument_ids"):
        alphax.data.load_bars(catalog, SPEC, DataQuery(universe="majors"))
    with pytest.raises(ValueError, match=r"no 1-DAY-LAST bars for \['SOLUSDT.BINANCE'\]"):
        alphax.data.load_bars(catalog, SPEC, DataQuery(instrument_ids=[BTC, "SOLUSDT.BINANCE"]))


def test_unrequested_bars_and_two_closes_at_one_time_are_errors():
    query = DataQuery(instrument_ids=[BTC])
    extra = pa.concat_tables([bars(BTC, [0], [1.0]), bars(ETH, [0], [1.0])])
    with pytest.raises(ValueError, match=r"bars for \['ETHUSDT.BINANCE'\] were not requested"):
        alphax.data.load_bars(Returns(extra), SPEC, query)
    twice = pa.concat_tables([bars(BTC, [0, 1], [1.0, 2.0]), bars(BTC, [1], [3.0])])
    with pytest.raises(ValueError, match=f"two 1-DAY-LAST bars of {BTC} close at {2 * DAY}"):
        alphax.data.load_bars(Returns(twice), SPEC, query)


def test_a_strategy_trades_a_jarvis_panel_at_its_opens(catalog):
    panel = alphax.data.load_bars(catalog, SPEC, DataQuery(instrument_ids=[BTC]))

    @alphax.strategy
    def buy_first_bar(data):
        entries = np.zeros(data.close.shape, dtype=bool)
        entries[0] = True
        return entries, np.zeros_like(entries)

    orders = buy_first_bar.run(panel, init_cash=1000.0, price="open").orders()
    # The signal on bar 0 fills on bar 1, at that bar's open.
    np.testing.assert_array_equal(orders["idx"], [1])
    np.testing.assert_allclose(orders["price"], [101.5])


def test_alphax_defines_no_identity_types_and_imports_without_jarvis():
    assert not hasattr(alphax, "InstrumentId") and not hasattr(alphax, "BarType")
    assert not hasattr(alphax._alphax, "InstrumentId") and not hasattr(alphax.data, "Source")
    code = "import sys, alphax; sys.exit(any(name.split('.')[0] == 'jarvis' for name in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
