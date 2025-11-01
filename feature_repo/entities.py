"""Définition des entités Feast (joueurs, matches, tournois)."""

from feast import Entity

player = Entity(name="player_id", join_keys=["player_id"], description="Identifiant joueur canonique")
match = Entity(name="match_id", join_keys=["match_id"], description="Identifiant de match unique")
tournament = Entity(
    name="tournament_id",
    join_keys=["tournament_id"],
    description="Identifiant de tournoi compatible SCD2",
)
