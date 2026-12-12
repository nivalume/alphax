//! Bar / OHLCV data.
//!
//! The engine is bar-only by design. The simulation loops read OHLCV as four
//! parallel column-major `f64` arrays rather than as a struct per row — a
//! struct-of-arrays layout, because the stop engine touches `open`, `high` and
//! `low` in separate passes and an array-of-structs layout would pull the whole
//! row into cache for each.
//!
//! Instrument and bar identities belong to the data provider (Jarvis), not to
//! the engine: the Python layer reads Jarvis bars into this panel.

/// Column-major OHLCV panel: the shape the simulation loops actually consume.
///
/// Each field is `n_rows * n_cols` elements, column-major, so one column's
/// full history is contiguous.
#[derive(Debug, Clone, Default)]
pub struct OhlcvPanel {
    /// Opening prices.
    pub open: Vec<f64>,
    /// Highest prices.
    pub high: Vec<f64>,
    /// Lowest prices.
    pub low: Vec<f64>,
    /// Closing prices.
    pub close: Vec<f64>,
    /// Traded volumes.
    pub volume: Vec<f64>,
    /// Number of bars.
    pub n_rows: usize,
    /// Number of columns.
    pub n_cols: usize,
}
