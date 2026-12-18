"""Shared input sampling for the IBM HI-Small examples."""

from datetime import timedelta

import polars as pl

TEMPORAL_BANDS = 6


def temporal_sample(transactions: pl.LazyFrame, limit: int) -> pl.DataFrame:
    """Sample six chronological bands from IBM HI-Small transactions."""
    if limit == 0:
        return transactions.sort("timestamp").collect()
    if limit < 0:
        raise ValueError("limit must be non-negative")

    bounds = (
        transactions.select(
            pl.col("timestamp").min().alias("minimum"),
            pl.col("timestamp").max().alias("maximum"),
        )
        .collect()
        .row(0)
    )
    minimum, maximum = bounds
    if minimum is None or maximum is None:
        raise ValueError("IBM HI-Small contains no timestamped transactions")

    per_band = max(1, limit // TEMPORAL_BANDS)
    span = maximum - minimum
    pieces: list[pl.DataFrame] = []
    for band in range(TEMPORAL_BANDS):
        start = minimum + span * band / TEMPORAL_BANDS
        end = (
            minimum + span * (band + 1) / TEMPORAL_BANDS
            if band + 1 < TEMPORAL_BANDS
            else maximum + timedelta(microseconds=1)
        )
        piece = (
            transactions.filter(
                (pl.col("timestamp") >= start) & (pl.col("timestamp") < end)
            )
            .sort("timestamp", "transaction_id")
            .limit(per_band)
            .collect()
        )
        if not piece.is_empty():
            pieces.append(piece)
    if not pieces:
        raise ValueError("the selected IBM time bands contain no transactions")
    return pl.concat(pieces, how="vertical_relaxed").sort("timestamp", "transaction_id")
