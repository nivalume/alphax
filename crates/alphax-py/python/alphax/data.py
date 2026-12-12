"""Jarvis bars as the column-major panel the simulation reads.

Jarvis owns instrument identities, bar specifications and storage; this module
only turns its bar tables into float64 arrays. Install ``alphax-trader[data]``
for the Jarvis SDK: importing alphax and running NumPy-only simulations does
not need it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from jarvis.models import BarSpecification, InstrumentId
    from jarvis.sdk import BinanceClient, DataQuery, LocalMarketData, MarketDataClient

_FIELDS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class BarPanel:
    """OHLCV of several instruments on one time axis, one column per instrument.

    ``time`` is int64 UTC nanoseconds at which each row's bars closed, the
    first moment they could be traded on. A row has NaN in the columns of
    instruments that have no bar closing then.
    """
    time: np.ndarray
    instruments: tuple[InstrumentId, ...]
    bar_spec: BarSpecification
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    @property
    def shape(self):
        return self.close.shape

    @property
    def n_rows(self):
        return self.shape[0]

    @property
    def n_cols(self):
        return self.shape[1]

    def coverage(self):
        return np.isfinite(self.close).sum(axis=0) / self.n_rows if self.n_rows else np.zeros(self.n_cols)

    def drop_missing(self):
        """The panel without the times any instrument has no bar at.

        A panel of several instruments has a row for every time any of them
        traded, NaN where one did not. Dropping those rows leaves only the
        times all of them have, as ``missing_index="drop"`` does elsewhere;
        leaving them is ``"nan"``, the panel as it comes.
        """
        keep = np.isfinite(self.close).all(axis=1)
        return replace(
            self,
            time=self.time[keep],
            **{name: getattr(self, name)[keep] for name in _FIELDS},
        )


def load_bars(
    source: LocalMarketData | MarketDataClient | BinanceClient,
    bar_spec: BarSpecification | str,
    query: DataQuery,
) -> BarPanel:
    """Read Jarvis bars into a panel whose rows are the times bars closed.

    ``source`` is anything with Jarvis's ``bars(bar_spec, query)``: a local
    catalog, the server-backed client's ``data``, or the Binance client.
    Columns follow ``query.instrument_ids``, which must be given because a
    universe has no column order; repeated IDs keep their first position.

    Raises:
        ValueError: The query names a universe, the source returns an
            instrument the query did not ask for or none of an instrument's
            bars, or two bars of one instrument close at the same time.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    from jarvis.models import BarSpecification, InstrumentId

    if query.instrument_ids is None:
        raise ValueError("load_bars needs query.instrument_ids: they fix the panel's column order")
    spec = bar_spec if isinstance(bar_spec, BarSpecification) else BarSpecification.from_str(bar_spec)
    instruments = tuple(dict.fromkeys(
        one if isinstance(one, InstrumentId) else InstrumentId.from_str(one) for one in query.instrument_ids
    ))
    names = [str(one) for one in instruments]
    table = source.bars(spec, replace(query, columns=("instrument_id", "ts_close", *_FIELDS)))

    columns = pc.index_in(table["instrument_id"], value_set=pa.array(names))
    if columns.null_count:
        extra = pc.filter(table["instrument_id"], pc.is_null(columns)).unique().to_pylist()
        raise ValueError(f"{spec} bars for {extra} were not requested")
    columns = columns.to_numpy(zero_copy_only=False).astype(np.int64)
    missing = [name for at, name in enumerate(names) if not np.any(columns == at)]
    if missing:
        raise ValueError(f"no {spec} bars for {missing} in the query window; sync them into the catalog first")

    time, rows = np.unique(table["ts_close"].to_numpy(zero_copy_only=False), return_inverse=True)
    cells = columns * time.size + rows
    order = np.argsort(cells, kind="stable")
    repeated = order[1:][np.diff(cells[order]) == 0]
    if repeated.size:
        at = repeated[0]
        raise ValueError(f"two {spec} bars of {names[columns[at]]} close at {time[rows[at]]}")

    fields = {}
    for name in _FIELDS:
        # A null volume (the venue did not report one) reads as NaN, as a missing bar does.
        values = np.full(time.size * len(names), np.nan)
        values[cells] = table[name].cast(pa.float64()).to_numpy(zero_copy_only=False)
        fields[name] = values.reshape((time.size, len(names)), order="F")
    return BarPanel(time=time, instruments=instruments, bar_spec=spec, **fields)
