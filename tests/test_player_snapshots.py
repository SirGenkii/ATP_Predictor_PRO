import polars as pl

from src.snapshots.player_surface_snapshots import build_player_snapshots


def make_match(tourney_id, date, surface, winner_id, loser_id, winner_stats, loser_stats):
    data = {
        "tourney_id": [tourney_id],
        "tourney_date": [date],
        "surface": [surface],
        "winner_id": [winner_id],
        "loser_id": [loser_id],
    }
    for key, value in winner_stats.items():
        data[f"winner_{key}"] = [value]
    for key, value in loser_stats.items():
        data[f"loser_{key}"] = [value]
    return pl.DataFrame(data)


def test_build_player_snapshots_basic(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.snapshots.player_surface_snapshots.load_settings",
        lambda: {
            "paths": {"gold": str(tmp_path)},
            "windows": {"rolling_days": [30, 90, 365]},
        },
    )
    match1 = make_match(
        "A",
        20230101,
        "Hard",
        "P1",
        "P2",
        {
            "ace": 5,
            "df": 2,
            "svpt": 60,
            "1stIn": 40,
            "1stWon": 30,
            "2ndWon": 15,
            "bpSaved": 4,
            "bpFaced": 5,
        },
        {
            "ace": 3,
            "df": 1,
            "svpt": 55,
            "1stIn": 35,
            "1stWon": 20,
            "2ndWon": 10,
            "bpSaved": 1,
            "bpFaced": 4,
        },
    )
    match2 = make_match(
        "B",
        20230201,
        "Hard",
        "P1",
        "P3",
        {
            "ace": 4,
            "df": 1,
            "svpt": 58,
            "1stIn": 38,
            "1stWon": 28,
            "2ndWon": 15,
            "bpSaved": 3,
            "bpFaced": 4,
        },
        {
            "ace": 2,
            "df": 2,
            "svpt": 54,
            "1stIn": 32,
            "1stWon": 18,
            "2ndWon": 12,
            "bpSaved": 2,
            "bpFaced": 5,
        },
    )

    raw = pl.concat([match1, match2], how="vertical")

    snapshots = build_player_snapshots(raw)

    # P1 should have two rows on Hard surface
    p1 = snapshots.filter((pl.col("player_id") == "P1") & (pl.col("surface") == "Hard"))
    assert p1.height == 2
    assert "hold_pct_30" in snapshots.columns
    # Second match should have non-null rolling stats
    latest = p1.sort("event_ts").tail(1)
    assert latest.select("hold_pct_30").to_series().item() is not None
