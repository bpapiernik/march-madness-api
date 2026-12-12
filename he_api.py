# he_api.py
"""
2026-27 matchup simulator for the march-madness-api (fly.dev), using the Hoop-Explorer model.

Reads the team_features_he table the daily pipeline uploads (team stats + play types), rebuilds the
69 model features with features_he.py, and scores the game from both sides with venue:
    home =  1  team1 at home
    home =  0  neutral court
    home = -1  team2 at home

Copy into the API folder: he_api.py, features_he.py, march_madness_xgb_HE.ubj
Needs SUPABASE_URL and SUPABASE_KEY in the API's environment (fly secrets).

FastAPI route (add to your main app file):

    from he_api import simulate_he

    @app.get("/simulate_he")
    def simulate_he_route(team1: str, team2: str, year: int = 2027, home: int = 0, num_simulations: int = 10000):
        return simulate_he(team1, team2, year=year, home=home, num_simulations=num_simulations)

Flask instead:

    @app.route("/simulate_he")
    def simulate_he_route():
        a = request.args
        return jsonify(simulate_he(a["team1"], a["team2"], year=int(a.get("year", 2027)),
                                   home=int(a.get("home", 0)), num_simulations=int(a.get("num_simulations", 10000))))
"""
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from features_he import FeatureBuilder

MODEL_PATH = os.getenv("HE_MODEL_PATH", "march_madness_xgb_HE.ubj")
TABLE = "team_features_he"
REFRESH_SECONDS = 600            # re-read Supabase at most every 10 minutes (the pipeline updates it daily)

_model = None
_cache = {"t": 0.0, "fb": None}
SUPABASE = None                  # main.py sets this to its existing client (he_api.SUPABASE = supabase)


def _get_model():
    global _model
    if _model is None:
        _model = xgb.Booster()
        _model.load_model(MODEL_PATH)
    return _model


def _fetch_features():
    """All rows of team_features_he from Supabase (paged, 1000 at a time)."""
    sb = SUPABASE
    if sb is None:
        from supabase import create_client
        sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    rows, start = [], 0
    while True:
        data = sb.table(TABLE).select("*").range(start, start + 999).execute().data or []
        rows += data
        if len(data) < 1000:
            break
        start += 1000
    return pd.DataFrame(rows)


def builder_from_table(df):
    """team_features_he rows -> FeatureBuilder (the same table holds the team stats and the play types)."""
    df = df.rename(columns={"TEAM": "team_key"}).copy()
    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce").astype("Int64").astype(int)
    df["has_em"] = df["has_em"].astype(str).str.lower().isin(["true", "1"])
    for c in df.columns:
        if c not in ("team_key", "YEAR", "has_em", "run_ts"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return FeatureBuilder(team_tbl=df, pt_wide=df)


def _get_builder():
    if _cache["fb"] is None or time.time() - _cache["t"] > REFRESH_SECONDS:
        _cache["fb"] = builder_from_table(_fetch_features())
        _cache["t"] = time.time()
    return _cache["fb"]


def simulate_he(team1, team2, year=2027, home=0, num_simulations=10000, fb=None, model=None):
    """team1's win probability vs team2 (home: 1 = team1 home, 0 = neutral, -1 = team2 home)."""
    fb = fb or _get_builder()
    model = model or _get_model()
    home = int(np.sign(int(home)))
    if team1 == team2:
        return {"error": "Pick two different teams."}
    known = set(fb.team_tbl.loc[fb.team_tbl["YEAR"] == year, "team_key"])
    for t in (team1, team2):
        if t not in known:
            return {"error": f"No {year} data for {t}."}

    g = pd.DataFrame({"team_key": [team1, team2], "opp_key": [team2, team1], "YEAR": [year, year],
                      "home": [home, -home]})
    X = fb.build_features(g)
    cols = model.feature_names
    if not X["both_em"].all():
        return {"error": "One of these teams has no EvanMiya player ratings yet."}
    missing = [c for c in cols if X[c].isna().any()]
    if missing:
        return {"error": f"Not enough data yet for this matchup (missing {', '.join(missing[:3])})."}

    p = model.predict(xgb.DMatrix(X[cols], feature_names=cols))
    prob = float((p[0] + (1 - p[1])) / 2)                 # scored from both sides, averaged
    n = max(1, int(num_simulations))
    wins = int((np.random.default_rng().random(n) < prob).sum())
    return {"team1": team1, "team2": team2, "year": year, "home": home,
            "team1_win_prob": round(prob, 4), "team2_win_prob": round(1 - prob, 4),
            "team1_wins": wins, "team2_wins": n - wins, "num_simulations": n}
