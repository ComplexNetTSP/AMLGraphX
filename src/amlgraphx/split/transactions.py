"""Chronological transaction targets and cumulative graph context."""

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True, slots=True)
class TransactionPartition:
    """Prediction targets and all observations through the partition end.

    Context includes later transactions within the same partition, so this is
    a batch/transductive protocol, not a per-transaction causal protocol.
    """

    targets: pl.DataFrame
    context: pl.DataFrame


def split_transactions_by_time(
    transactions: pl.DataFrame | pl.LazyFrame,
    *,
    train_ratio: float = 0.6,
    validation_ratio: float = 0.2,
    timestamp_column: str = "timestamp",
) -> tuple[TransactionPartition, TransactionPartition, TransactionPartition]:
    """Split sorted rows by count; ties retain input order and can cross splits.

    Context is cumulative, including all targets in the current partition.
    Ratios determine floor(N * ratio) rows, matching the paper's IBM protocol.
    """
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("train_ratio and validation_ratio must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1")
    frame = (
        transactions.collect()
        if isinstance(transactions, pl.LazyFrame)
        else transactions
    )
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("transactions must be a Polars DataFrame or LazyFrame")
    if timestamp_column not in frame.columns:
        raise ValueError(f"missing timestamp column: {timestamp_column}")
    if frame.schema[timestamp_column].base_type() not in (pl.Date, pl.Datetime):
        raise TypeError("timestamp column must be a Polars Date or Datetime")
    if frame[timestamp_column].null_count():
        raise ValueError("timestamp column must not contain null values")
    frame = frame.sort(timestamp_column, maintain_order=True)
    train_end = int(frame.height * train_ratio)
    validation_end = train_end + int(frame.height * validation_ratio)
    return (
        TransactionPartition(frame.slice(0, train_end), frame.slice(0, train_end)),
        TransactionPartition(
            frame.slice(train_end, validation_end - train_end),
            frame.slice(0, validation_end),
        ),
        TransactionPartition(frame.slice(validation_end), frame),
    )
