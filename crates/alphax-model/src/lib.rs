//! Domain model: the OHLCV panel layout and the enums that drive the
//! execution state machine.
//!
//! The *execution* enums ([`enums`]) drive the order state machine; their
//! discriminants are pinned because they are written into record arrays.
//! Instrument identities, bar specifications and prices as stored belong to
//! the data provider (Jarvis), so this crate defines none of them.

pub mod bar;
pub mod enums;

pub use bar::OhlcvPanel;
pub use enums::{
    AccountType, AccumulationMode, CashFlowKind, ConflictMode, DeltaFormat, Direction,
    DirectionConflictMode, LeverageMode, LimitOrderPrice, MarginBasis, MarginMode,
    OppositeEntryMode, OrderSide, OrderStatus, OrderType, PendingConflictMode, PriceAreaVioMode,
    PriceType, SizeType, StatusInfo, StopEntryPrice, StopExitMode, StopExitPrice, StopLadderMode,
    StopUpdateMode, TradeDirection, TradeStatus, TradesType,
};
