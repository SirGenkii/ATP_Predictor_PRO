from __future__ import annotations
import os
from pathlib import Path
from typing import List, Tuple
from git import Repo, InvalidGitRepositoryError, NoSuchPathError, GitCommandError
import pandas as pd
import numpy as np


# ---------------------------
# Helpers
# ---------------------------
def ensure_repo(repo_dir: str, url: str) -> Repo:
    """Clone if missing, else open existing repo."""
    Path(repo_dir).mkdir(parents=True, exist_ok=True)
    try:
        repo = Repo(repo_dir)
        assert not repo.bare
        return repo
    except (InvalidGitRepositoryError, NoSuchPathError):
        print(f"[git] Cloning {url} -> {repo_dir} (shallow)...")
        return Repo.clone_from(url, repo_dir, depth=1)

def update_repo(repo: Repo) -> Tuple[str, str]:
    """
    Fetch + pull. Return (old_head, new_head).
    Keeps the previous HEAD so we can diff what changed.
    """
    old_head = repo.head.commit.hexsha if repo.head.is_valid() else None
    print(f"[git] Current HEAD: {old_head}")
    # Ensure we have the remote
    new_head = old_head
    try:
        origin = repo.remotes.origin
        origin.fetch()  # fetch new commits
        branch_name = "master" if "master" in origin.refs else "main"
        repo.git.checkout(branch_name)
        origin.pull()
        new_head = repo.head.commit.hexsha
        print(f"[git] New HEAD: {new_head}")
    except GitCommandError as exc:
        print(f"[git] Fetch/pull failed ({exc}); continuing with local data.")
        if repo.head.is_valid():
            new_head = repo.head.commit.hexsha
    return old_head, new_head

def changed_csvs(repo: Repo, old_sha: str|None, new_sha: str) -> List[str]:
    """
    Return paths of CSVs changed between old_sha and new_sha.
    On first run (old_sha None), just return a short list (e.g. 2025 & ongoing)
    to avoid reading the entire history.
    """
    if old_sha is None:
        # first run: limit to essential files; you can also ingest all years once
        return ["2025.csv", "ongoing_tourneys.csv"]
    diff = repo.git.diff("--name-only", f"{old_sha}..{new_sha}", "*.csv")
    files = [p.strip() for p in diff.splitlines() if p.strip().endswith(".csv")]
    return files

def read_csv_from_repo(repo_dir: str, rel_path: str) -> pd.DataFrame:
    path = os.path.join(repo_dir, rel_path)
    return pd.read_csv(path, low_memory=False)

def list_year_files(repo_dir: str, first_year: int) -> List[str]:
    """Return ['2000.csv','2001.csv', ... existing in repo]."""
    years = []
    for p in Path(repo_dir).glob("*.csv"):
        name = p.name
        if name[:4].isdigit():
            y = int(name[:4])
            if y >= first_year:
                years.append(name)
    return sorted(years)



def normalize_types(df: pd.DataFrame, *, verbose: bool = False) -> pd.DataFrame:
    """
    Normalise les types en gardant les IDs en string et en gérant tourney_date ici.
    - winner_id / loser_id / tourney_id : string propre (pas de numérisation)
    - tourney_date : parse robuste (YYYYMMDD, YYYY-MM-DD, etc.) -> datetime64[ns]
    - match_num, draw_size, best_of, minutes, ranks, stats : numériques (coerce)
    """
    df = df.copy()

    # --- IDs: garder en string, nettoyer les blancs ---
    for c in ("winner_id", "loser_id", "tourney_id"):
        if c in df.columns:
            df[c] = df[c].astype("string").str.strip()
            df.loc[df[c].isin([None, "", "nan", "NaN", "<NA>"]), c] = pd.NA

    # --- Surface/round/name -> string "propre" (optionnel mais pratique) ---
    for c in ("surface", "round", "winner_name", "loser_name"):
        if c in df.columns:
            df[c] = df[c].astype("string").str.strip()

    # --- draw_size : corrige valeurs textuelles puis Int64 ---
    if "draw_size" in df.columns:
        repl = {"Tabellone": 64, "tabellone": 64, "Qualif": 32, "Qualifying": 32, "Q": 32}
        df["draw_size"] = df["draw_size"].replace(repl)
        df["draw_size"] = pd.to_numeric(df["draw_size"], errors="coerce").astype("Int64")

    # --- match_num : entier nullable ---
    if "match_num" in df.columns:
        df["match_num"] = pd.to_numeric(df["match_num"], errors="coerce").astype("Int64")

    # --- tourney_date : parse robuste (gère 19990104, '1999-01-04', etc.) ---
    if "tourney_date" in df.columns:
        s = df["tourney_date"]

        # Cas 1 : numérique (ex: 19990104) -> %Y%m%d
        if np.issubdtype(s.dtype, np.number):
            # NB: on passe par string pour conserver les 8 chiffres (évite 1.99901e+07)
            df["tourney_date"] = pd.to_datetime(s.astype("Int64").astype("string"),
                                                format="%Y%m%d", errors="coerce")
        else:
            # Cas 2 : chaîne ; on sépare 8 chiffres stricts vs le reste
            s_str = s.astype("string").str.strip()
            mask_8 = s_str.str.fullmatch(r"\d{8}")
            out = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
            # 8 chiffres -> format fixe
            out.loc[mask_8] = pd.to_datetime(s_str[mask_8], format="%Y%m%d", errors="coerce")
            # sinon -> laisser pandas inférer (YYYY-MM-DD, etc.)
            out.loc[~mask_8] = pd.to_datetime(s_str[~mask_8], errors="coerce")
            df["tourney_date"] = out

    # --- Numériques utiles (rangs, bio, stats) ---
    numeric_cols = [
        "best_of", "minutes",
        "winner_rank", "loser_rank",
        "winner_rank_points", "loser_rank_points",
        "winner_age", "loser_age",
        "winner_ht", "loser_ht",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_SvGms", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced",
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if verbose:
        w_cnt = df["winner_id"].notna().sum() if "winner_id" in df.columns else 0
        l_cnt = df["loser_id"].notna().sum() if "loser_id" in df.columns else 0
        print(f"[normalize] non-null IDs (winner, loser): ({w_cnt}, {l_cnt})")
        if "tourney_date" in df.columns and df["tourney_date"].notna().any():
            print(f"[normalize] tourney_date range: {df['tourney_date'].min()} → {df['tourney_date'].max()}")

    return df



def upsert(base: pd.DataFrame, updates: pd.DataFrame, key_cols: List[str]) -> pd.DataFrame:
    """
    Replace rows in base whose keys appear in updates, then append new rows from updates.
    """
    if updates.empty:
        return base
    base = base.copy()
    updates = updates.copy()
    # mark keys existing in updates
    base["_keep"] = ~base.set_index(key_cols).index.isin(updates.set_index(key_cols).index)
    out = pd.concat([base[base["_keep"]].drop(columns="_keep"), updates], ignore_index=True)
    return out

def dedupe(df: pd.DataFrame, key_cols: List[str]) -> pd.DataFrame:
    # Keep the last occurrence (usually the most recent from ongoing → final)
    return df.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
