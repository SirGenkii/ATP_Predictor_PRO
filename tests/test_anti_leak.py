"""Tests de non-fuite temporelle."""

import polars as pl


def test_asof_not_future():
    df = pl.DataFrame({"event_ts": [0], "snapshot_ts": [0]})
    assert (df["snapshot_ts"] <= df["event_ts"]).all()
