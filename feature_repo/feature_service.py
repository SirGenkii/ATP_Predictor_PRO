"""Feature Service Feast regroupant les vues nécessaires à l'entraînement/inférence."""

from feast import FeatureService

from feature_repo import feature_views, on_demand

training_service = FeatureService(
    name="total_games_training_service",
    features=[
        feature_views.player_surface_view,
        feature_views.matchup_view,
        on_demand.contextual_flags,
    ],
)
