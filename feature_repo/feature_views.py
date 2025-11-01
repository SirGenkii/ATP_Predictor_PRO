"""Feature views Feast pour les snapshots joueurs et les features match-up."""

from feast import FeatureView, Field
from feast.types import Float32, String

from feature_repo import data_sources, entities

player_surface_view = FeatureView(
    name="player_surface_stats",
    ttl=None,
    entities=[entities.player],
    schema=[
        Field(name="surface", dtype=String),
        Field(name="hold_pct_30", dtype=Float32),
        Field(name="hold_pct_90", dtype=Float32),
        Field(name="hold_pct_365", dtype=Float32),
        Field(name="break_pct_30", dtype=Float32),
        Field(name="break_pct_90", dtype=Float32),
        Field(name="break_pct_365", dtype=Float32),
    ],
    source=data_sources.player_snapshots,
)

matchup_view = FeatureView(
    name="matchup_features",
    ttl=None,
    entities=[entities.match],
    schema=[
        Field(name="delta_hold_90", dtype=Float32),
        Field(name="delta_break_90", dtype=Float32),
        Field(name="delta_serve_points_won_90", dtype=Float32),
        Field(name="fatigue_diff", dtype=Float32),
    ],
    source=data_sources.match_features,
)
