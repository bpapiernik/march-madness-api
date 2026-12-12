"""
features_he.py - Python port of the feature engineering in March_Madness_model_HR_Playtypes4.Rmd.

Builds the exact 69 model columns used by march_madness_xgb_HE.ubj from:
    Torvik team table            (TEAM, YEAR, G, ADJ_T, ADJOE ... X3P_D)
    EvanMiya player ratings      (name, team, obpr, dbpr, bpr, poss, Year)
    Hoop-Explorer clean tables   team_stats, player_stats, onoff, team_playtypes  (clean_hoop.py format)
    team_crosswalk.csv           (team_key, source, source_name, hoopr_team_id)

Every step mirrors the R code line for line (same filters, tie-breaking, NA handling and
league averages), so features built here match what the model was trained on.

    fb = FeatureBuilder.from_frames(torvik, evanmiya, he_team, he_players, onoff, playtypes, crosswalk)
    p  = fb.predict_game(model, "Duke", "Kansas", year=2027, home=0)      # team1 win prob
"""
import re

import numpy as np
import pandas as pd

TORVIK_FEATS = ["ADJOE", "ADJDE", "EFG_O", "EFG_D", "TOR", "TORD", "ORB", "DRB",
                "FTR", "FTRD", "X2P_O", "X2P_D", "X3P_O", "X3P_D"]
SLOT_STATS = ["obpr", "dbpr", "share", "goodshot"]
SLOT_FEATS = [f"{s}_P{i}" for s in SLOT_STATS for i in range(1, 9)]       # obpr_P1..P8, dbpr_P1..P8, ...
TEAM_DIFF_FEATS = TORVIK_FEATS + SLOT_FEATS + ["w_onoff"]
BIG = {"S-PF", "PF/C", "C", "F/C?"}
K_SHRINK = 50
# play types in the trained model (R: sort(unique(pt$pt)) after dropping High-Low)
PT_TYPES = ["AttackKick", "BigCutRoll", "DribbleJumper", "InsideOut", "MidRange", "PerimeterCut",
            "PickPop", "PostUp", "ReboundScramble", "RimAttack", "Transition"]


# ---------------------------------------------------------------- helpers
def season_to_year(s):
    """Hoop-Explorer '2024/25' -> 2025."""
    return int(str(s)[:4]) + 1


def year_to_season(year):
    """2027 -> '2026/27' (Hoop-Explorer season label)."""
    return f"{year - 1}/{str(year)[-2:]}"


_SUFFIX = re.compile(r"(^|,\s*|\s)(Jr\.?|Sr\.?|II|III|IV)(?=,|\s|$)", re.IGNORECASE)


def clean_name(x):
    """'Knueppel, Kon' / 'McNair Jr., Mike' / 'Mike McNair Jr.' -> 'mikemcnair' (same as R clean_name)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return x
    x = _SUFFIX.sub(" ", str(x))
    x = x.strip(" ,")
    if ", " in x:
        x = re.sub(r"^[^,]+, ", "", x, count=1) + " " + re.sub(r",.*$", "", x)
    return re.sub(r"[^a-z]", "", x.lower())


def r_wmean(x, w, na_rm=False):
    """R weighted.mean(): na.rm only drops NA x; any NA weight -> NA."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if na_rm:
        keep = ~np.isnan(x)
        x, w = x[keep], w[keep]
    if np.isnan(w).any() or np.isnan(x).any():
        return np.nan
    nz = w != 0
    s = w.sum()
    return (x[nz] * w[nz]).sum() / s if s != 0 else np.nan


def r_mean(x):
    """R mean() with na.rm = FALSE."""
    x = np.asarray(x, dtype=float)
    return np.nan if len(x) == 0 or np.isnan(x).any() else x.mean()


def r_sum(x):
    x = np.asarray(x, dtype=float)
    return np.nan if np.isnan(x).any() else x.sum()


def slice_max(df, group_cols, col, n):
    """dplyr slice_max(col, n, with_ties = FALSE) per group: stable, NAs last."""
    s = df.sort_values(col, ascending=False, na_position="last", kind="stable")
    return s.groupby(group_cols, sort=False, group_keys=False).head(n)


def key_map(crosswalk, src):
    return crosswalk.loc[crosswalk["source"] == src, ["source_name", "team_key"]].drop_duplicates()


def attach_key(df, crosswalk, src, by):
    """left_join(key_map(src), by = c(by = 'source_name')) then drop unmatched (R: filter(!is.na(team_key)))."""
    km = key_map(crosswalk, src).rename(columns={"source_name": by})
    out = df.merge(km, on=by, how="left")
    return out[out["team_key"].notna()].copy()


def load_crosswalk(path="team_crosswalk.csv"):
    return pd.read_csv(path)


# ---------------------------------------------------------------- source tables
def prep_torvik(torvik, crosswalk, warn=True):
    t = torvik.copy()
    t.columns = [re.sub(r"\.$", "", c.strip()) for c in t.columns]
    t = t.rename(columns={c: "X" + c for c in t.columns if re.match(r"^\d", c)})     # 2P_O -> X2P_O
    if "G" not in t.columns and "GAMES" in t.columns:
        t = t.rename(columns={"GAMES": "G"})
    if "SEED" not in t.columns:
        t["SEED"] = np.nan
    t = t[["TEAM", "YEAR", "G", "ADJ_T", "SEED"] + TORVIK_FEATS]
    for c in t.columns:
        if c != "TEAM":
            t[c] = pd.to_numeric(t[c], errors="coerce")
    km = key_map(crosswalk, "torvik").rename(columns={"source_name": "TEAM"})
    t = t.merge(km, on="TEAM", how="left")
    if warn:
        miss = sorted(t.loc[t["team_key"].isna(), "TEAM"].unique())
        if miss:
            print("WARNING Torvik names not in crosswalk:", ", ".join(miss))
    t = t[t["team_key"].notna()].drop_duplicates(["team_key", "YEAR"], keep="first")
    return t.reset_index(drop=True)


def prep_evanmiya(em, crosswalk):
    p = attach_key(em, crosswalk, "evanmiya", "team")
    p["nm"] = p["name"].map(clean_name)
    return p.drop_duplicates(["team_key", "Year", "nm"], keep="first").reset_index(drop=True)


def prep_he_players(ps, crosswalk):
    p = attach_key(ps, crosswalk, "hoopexplorer", "Team")
    p["YEAR"] = p["Season"].map(season_to_year)
    p["nm"] = p["Player"].map(clean_name)
    p["fga_mix"] = p["3PR"] + p["2PR mid"] + p["2PR rim"]
    p["goodshot"] = np.where(p["fga_mix"] > 0, 100 * (p["3PR"] + p["2PR rim"]) / p["fga_mix"], np.nan)
    p = p.sort_values("Poss%", ascending=False, na_position="last", kind="stable")
    return p.drop_duplicates(["team_key", "YEAR", "nm"], keep="first").reset_index(drop=True)


def prep_onoff(oo, crosswalk):
    o = attach_key(oo, crosswalk, "hoopexplorer", "Team")
    o["YEAR"] = o["Season"].map(season_to_year)
    return o.drop_duplicates(["team_key", "YEAR", "Player", "On/Off", "Side"], keep="first").reset_index(drop=True)


def prep_he_team(ts, crosswalk):
    t = attach_key(ts, crosswalk, "hoopexplorer", "Team")
    t["YEAR"] = t["Season"].map(season_to_year)
    t = t.drop_duplicates(["team_key", "YEAR"], keep="first")
    return pd.DataFrame({"team_key": t["team_key"], "YEAR": t["YEAR"],
                         "rim_rate": t["Off 2PR rim"], "rim_pct": t["Off 2P% rim"],
                         "rim_pct_allowed": t["Def 2P% rim"],
                         "off_poss": t["Off Poss"], "def_poss": t["Def Poss"]}).reset_index(drop=True)


# ---------------------------------------------------------------- team-level pieces
def build_top8(players, torvik, he_players):
    tp = torvik[["team_key", "YEAR"]].rename(columns={"YEAR": "Year"})
    tp["team_poss"] = torvik["G"] * torvik["ADJ_T"]
    d = players.merge(tp, on=["team_key", "Year"], how="left")
    d["share"] = np.minimum(d["poss"] / d["team_poss"], 1)
    gs = he_players[["team_key", "YEAR", "nm", "goodshot"]].rename(columns={"YEAR": "Year"})
    d = d.merge(gs, on=["team_key", "Year", "nm"], how="left")
    d = d.sort_values("bpr", ascending=False, na_position="last", kind="stable")
    d["rk"] = d.groupby(["team_key", "Year"], sort=False).cumcount() + 1
    d = d[d["rk"] <= 8]
    wide = d.pivot(index=["team_key", "Year"], columns="rk", values=SLOT_STATS)
    wide.columns = [f"{s}_P{int(r)}" for s, r in wide.columns]
    wide = wide.reindex(columns=SLOT_FEATS).reset_index().rename(columns={"Year": "YEAR"})
    wide["has_em"] = True
    return wide


def build_w_onoff(onoff):
    o = onoff[(onoff["On/Off"] == "On") & (onoff["Side"] == "Off") &
              (onoff["Poss% On"] >= 40) & onoff["Adj Net"].notna()]
    rows = [(k, y, r_wmean(g["Adj Net"].clip(-30, 30), g["Poss% On"]))
            for (k, y), g in o.groupby(["team_key", "YEAR"], sort=False)]
    return pd.DataFrame(rows, columns=["team_key", "YEAR", "w_onoff"])


def onoff_delta(onoff, side, stat):
    """(team stat with the player OFF) - (with him ON), one row per team/year/player."""
    o = onoff.loc[onoff["Side"] == side, ["team_key", "YEAR", "Player", "On/Off", stat]]
    w = o.set_index(["team_key", "YEAR", "Player", "On/Off"])[stat].unstack("On/Off")
    for c in ("On", "Off"):
        if c not in w.columns:
            w[c] = np.nan
    return (w["Off"] - w["On"]).rename("delta").reset_index()


def build_created(he_team, he_players, onoff, torvik):
    rot = he_players[he_players["Poss%"] >= 40]
    keys = ["team_key", "YEAR"]

    go = slice_max(rot, keys, "Usg", 1)
    go_to = pd.DataFrame({"team_key": go["team_key"], "YEAR": go["YEAR"],
                          "go_to": go["Usg"] / 100 * go["Adj+ oRtg"]})

    hd = slice_max(rot, keys, "A%", 2)
    handlers = pd.DataFrame([(k, y, r_mean(g["TO%"]), g["Player"].iloc[0])
                             for (k, y), g in hd.groupby(keys, sort=False)],
                            columns=keys + ["handler_to", "handler"])
    dto = onoff_delta(onoff, "Off", "TO%").rename(columns={"Player": "handler", "delta": "handler_onoff_to"})
    handlers = handlers.merge(dto, on=keys + ["handler"], how="left").drop(columns="handler")

    bg = rot[rot["Pos"].isin(BIG)]
    rows = []
    for (k, y), g in bg.groupby(keys, sort=False):
        poss = g["Poss%"].to_numpy(dtype=float)
        big = g["Player"].iloc[int(np.nanargmax(poss))] if not np.isnan(poss).all() else None
        rows.append((k, y, r_wmean(g["OR%"], g["Poss%"]), r_wmean(g["DR%"], g["Poss%"]), big))
    bigs = pd.DataFrame(rows, columns=keys + ["big_or", "big_dr", "big"])
    drim = onoff_delta(onoff, "Def", "2P% rim").rename(columns={"Player": "big", "delta": "rim_protect"})
    bigs = bigs.merge(drim, on=keys + ["big"], how="left").drop(columns="big")

    t5 = slice_max(he_players, keys, "Poss%", 5)
    nonshooters = pd.DataFrame([(k, y, r_sum(np.where(g["3PR"].isna(), np.nan, (g["3PR"] < 10).astype(float))))
                                for (k, y), g in t5.groupby(keys, sort=False)],
                               columns=keys + ["nonshooters"])

    c = he_team.merge(torvik[keys + ["TORD"]].rename(columns={"TORD": "TORD_raw"}), on=keys, how="left")
    for part in (go_to, handlers, bigs, nonshooters):
        c = c.merge(part, on=keys, how="left")
    g = c.groupby("YEAR")
    c["handler_to_c"] = c["handler_to"] - g["handler_to"].transform("mean")
    c["TORD_c"] = c["TORD_raw"] - g["TORD_raw"].transform("mean")
    c["big_or_z"] = (c["big_or"] - g["big_or"].transform("mean")) / g["big_or"].transform("std")
    c["big_dr_z"] = (c["big_dr"] - g["big_dr"].transform("mean")) / g["big_dr"].transform("std")
    c["lg_rim"] = g["rim_pct"].transform("mean")
    for col in ("big_or_z", "big_dr_z", "rim_protect"):
        c[col] = c[col].fillna(0)
    return c


def build_playtypes(playtypes, crosswalk, he_team):
    pt = attach_key(playtypes, crosswalk, "hoopexplorer", "Team")
    pt = pt[pt["Play Type"] != "High-Low"].copy()
    pt["YEAR"] = pt["Season"].map(season_to_year)
    pt = pt.drop_duplicates(["team_key", "YEAR", "Side", "Play Type"], keep="first")
    pt = pt.merge(he_team[["team_key", "YEAR", "off_poss", "def_poss"]], on=["team_key", "YEAR"], how="left")
    pt["pt"] = pt["Play Type"].str.replace(r"[^A-Za-z]+", "", regex=True)
    pt["side"] = pt["Side"].str.lower()
    pt["freq"] = pt["Freq per 100"]
    pt["n"] = pt["freq"] / 100 * np.where(pt["side"] == "off", pt["off_poss"], pt["def_poss"])
    lg = {key: r_wmean(g["PPP"], g["n"], na_rm=True) for key, g in pt.groupby(["YEAR", "side", "pt"])}
    pt["lg_ppp"] = [lg[k] for k in zip(pt["YEAR"], pt["side"], pt["pt"])]
    pt["ppp"] = (pt["n"] * pt["PPP"] + K_SHRINK * pt["lg_ppp"]) / (pt["n"] + K_SHRINK)

    league = (pt[pt["side"] == "off"].drop_duplicates(["YEAR", "pt", "lg_ppp"])
              .pivot(index="YEAR", columns="pt", values="lg_ppp"))
    league.columns = [f"lg_{c}" for c in league.columns]
    wide = pt.pivot(index=["team_key", "YEAR"], columns=["side", "pt"], values=["freq", "ppp"])
    wide.columns = [f"{side}_{val}_{p}" for val, side, p in wide.columns]
    wide = wide.reset_index().merge(league.reset_index(), on="YEAR", how="left")
    return wide


# ---------------------------------------------------------------- feature builder
class FeatureBuilder:
    def __init__(self, team_tbl, pt_wide, crosswalk=None, pt_types=PT_TYPES):
        self.team_tbl = team_tbl
        self.pt_wide = pt_wide
        self.crosswalk = crosswalk
        self.pt_types = list(pt_types)

    @classmethod
    def from_frames(cls, torvik, evanmiya, he_team, he_players, onoff, playtypes, crosswalk,
                    pt_types=PT_TYPES, warn=True):
        """All inputs are raw frames (source team names); crosswalk maps them to team_key."""
        tv = prep_torvik(torvik, crosswalk, warn=warn)
        hp = prep_he_players(he_players, crosswalk)
        oo = prep_onoff(onoff, crosswalk)
        ht = prep_he_team(he_team, crosswalk)
        top8 = build_top8(prep_evanmiya(evanmiya, crosswalk), tv, hp)
        created = build_created(ht, hp, oo, tv)
        pt_wide = build_playtypes(playtypes, crosswalk, ht)

        team_tbl = (tv[["team_key", "YEAR", "SEED"] + TORVIK_FEATS]
                    .merge(top8, on=["team_key", "YEAR"], how="left")
                    .merge(build_w_onoff(oo), on=["team_key", "YEAR"], how="left")
                    .merge(created.drop(columns=["off_poss", "def_poss"]), on=["team_key", "YEAR"], how="left"))
        team_tbl["has_em"] = team_tbl["has_em"].eq(True)
        team_tbl[SLOT_FEATS] = team_tbl[SLOT_FEATS].fillna(0)
        return cls(team_tbl, pt_wide, crosswalk, pt_types)

    # --- names -> team_key (any source's spelling works, like R's to_key)
    def to_key(self, name):
        if self.crosswalk is None:
            return name
        hit = self.crosswalk.loc[self.crosswalk["source_name"] == name, "team_key"]
        if len(hit):
            return hit.iloc[0]
        return name

    def build_features(self, games):
        """games: DataFrame with team_key, opp_key, YEAR, home (1 / -1 / 0). Returns model columns + both_em."""
        g = games.reset_index(drop=True)
        A = g[["team_key", "YEAR"]].merge(self.team_tbl, on=["team_key", "YEAR"], how="left")
        B = (g[["opp_key", "YEAR"]].rename(columns={"opp_key": "team_key"})
             .merge(self.team_tbl, on=["team_key", "YEAR"], how="left"))
        X = pd.DataFrame({"home": g["home"].astype(float)})
        for f in TEAM_DIFF_FEATS:
            X[f"diff_{f}"] = A[f] - B[f]
        X["f_go_to"] = A["go_to"] - B["go_to"]
        X["f_pressure"] = A["handler_to_c"] * B["TORD_c"] - B["handler_to_c"] * A["TORD_c"]
        X["f_handler_onoff"] = A["handler_onoff_to"] - B["handler_onoff_to"]
        X["f_nonshooters"] = A["nonshooters"] - B["nonshooters"]
        X["f_rim_battle"] = (A["rim_rate"] / 100 * (A["rim_pct"] + B["rim_pct_allowed"] - A["lg_rim"]) -
                             B["rim_rate"] / 100 * (B["rim_pct"] + A["rim_pct_allowed"] - A["lg_rim"]))
        X["f_rim_protect"] = A["rim_protect"] - B["rim_protect"]
        X["f_int_reb"] = (A["big_or_z"] - B["big_dr_z"]) - (B["big_or_z"] - A["big_dr_z"])

        Ap = g[["team_key", "YEAR"]].merge(self.pt_wide, on=["team_key", "YEAR"], how="left")
        Bp = (g[["opp_key", "YEAR"]].rename(columns={"opp_key": "team_key"})
              .merge(self.pt_wide, on=["team_key", "YEAR"], how="left"))
        xa = xb = 0.0
        col = lambda df, c: df[c] if c in df.columns else pd.Series(np.nan, index=df.index)
        for p in self.pt_types:
            lg = col(Ap, f"lg_{p}")
            a_ppp = col(Ap, f"off_ppp_{p}") + col(Bp, f"def_ppp_{p}") - lg
            b_ppp = col(Bp, f"off_ppp_{p}") + col(Ap, f"def_ppp_{p}") - lg
            a_vol = (col(Ap, f"off_freq_{p}") + col(Bp, f"def_freq_{p}")) / 2
            b_vol = (col(Bp, f"off_freq_{p}") + col(Ap, f"def_freq_{p}")) / 2
            X[f"pt_net_{p}"] = a_vol * (a_ppp - lg) - b_vol * (b_ppp - lg)
            xa = xa + a_vol * a_ppp
            xb = xb + b_vol * b_ppp
        X["pt_xpts_team"] = xa
        X["pt_xpts_opp"] = xb
        X["diff_pt_xpts"] = xa - xb
        X["both_em"] = A["has_em"].eq(True) & B["has_em"].eq(True)
        return X

    def predict_game(self, model, team1, team2, year, home=0, strict=True):
        """team1's win probability, averaged over both orderings (R predict_game)."""
        import xgboost as xgb
        t1, t2 = self.to_key(team1), self.to_key(team2)
        g = pd.DataFrame({"team_key": [t1, t2], "opp_key": [t2, t1], "YEAR": [year, year],
                          "home": [home, -home]})
        X = self.build_features(g)
        cols = model.feature_names
        if strict and (not X["both_em"].all() or X[cols].isna().any().any()):
            missing = [c for c in cols if X[c].isna().any()]
            raise ValueError(f"Missing data for {t1} or {t2} in {year}: "
                             f"{'no EvanMiya; ' if not X['both_em'].all() else ''}NA in {missing[:6]}")
        p = model.predict(xgb.DMatrix(X[cols], feature_names=cols))
        return float((p[0] + (1 - p[1])) / 2)
