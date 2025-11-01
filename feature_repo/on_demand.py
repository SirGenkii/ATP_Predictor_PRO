"""Fonctions on-demand Feast (calculs légers au moment de la requête)."""

from feast import on_demand_feature_view, RequestSource
from feast.types import Float32

request_schema = {
    "match_id": Float32,
    "player_a_id": Float32,
    "player_b_id": Float32,
}

request_source = RequestSource(name="prematch_request", schema=request_schema)


@on_demand_feature_view(
    sources=[request_source],
    schema={
        "is_same_hand": Float32,
        "is_same_country": Float32,
    },
)
def contextual_flags(inputs):
    """Exemple de feature calculée à la volée."""

    # TODO: remplacer par de vraies règles basées sur metadata
    return {
        "is_same_hand": 0.0,
        "is_same_country": 0.0,
    }
