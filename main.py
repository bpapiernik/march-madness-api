# main.py (adds /simulate_live + /preview_live using NEW model + NEW table + NEW features)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client
import pandas as pd
import numpy as np
import xgboost as xgb
import os
from dotenv import load_dotenv

# load_dotenv()


url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_KEY")
supabase = create_client(url, key)

model = None
model_live = None

@app.on_event("startup")
def load_models():
    global model, model_live

    try:
        model = xgb.Booster()
        model.load_model("march_madnessxg_sq.model")
        print("Loaded march_madnessxg_sq.model")
    except Exception as e:
        print("FAILED loading march_madnessxg_sq.model:", repr(e))
        raise

    try:
        model_live = xgb.Booster()
        model_live.load_model("march_madnessxg_sq_players.model")
        print("Loaded march_madnessxg_sq_players.model")
    except Exception as e:
        print("FAILED loading march_madnessxg_sq_players.model:", repr(e))
        raise

app = FastAPI(docs_url="/docs", redoc_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://court-viz.vercel.app"],  # <-- replace with your actual Vercel URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/docs")
def read_root():
    return {"message": "Docs page is reachable!"}

def get_team_data(team, year):
    response = supabase.table('march_madness_sq').select('*').eq('TEAM', team).eq('YEAR', year).range(0,1999).execute()
    return pd.DataFrame(response.data)

# -------------------------
# NEW: Live table helper
# -------------------------
def get_team_data_live(team, year):
    response = supabase.table('march_madness_sq_players').select('*').eq('TEAM', team).eq('YEAR', year).range(0,1999).execute()
    return pd.DataFrame(response.data)


# =========================================================
# EXISTING ENDPOINT (UNCHANGED)
# =========================================================
@app.get("/simulate")
def simulate(team1: str, team2: str, team1_year: int, team2_year: int, num_simulations: int = 10000):

    if model is None:
        return {"error": "Model not loaded"}
    
    df1 = get_team_data(team1, team1_year)
    df2 = get_team_data(team2, team2_year)

    if df1.empty or df2.empty:
        return {"error": "One or both teams not found"}



    row1, row2 = df1.iloc[0], df2.iloc[0]
    row1 = row1.fillna(0)
    row2 = row2.fillna(0)

    # Manually defined features (shortened example for brevity)
    features = pd.DataFrame({
    "diff_EFG_O": [row1["EFG_O"] - row2["EFG_O"]],
    "diff_EFG_D": [row1["EFG_D"] - row2["EFG_D"]],
    "diff_FTR": [row1["FTR"] - row2["FTR"]],
    "diff_FTRD": [row1["FTRD"] - row2["FTRD"]],
    "diff_ORB": [row1["ORB"] - row2["ORB"]],
    "diff_DRB": [row1["DRB"] - row2["DRB"]],
    "diff_TOR": [row1["TOR"] - row2["TOR"]],
    "diff_TORD": [row1["TORD"] - row2["TORD"]],
    "diff_X2P_O": [row1["X2P_O"] - row2["X2P_O"]],
    "diff_X3P_O": [row1["X3P_O"] - row2["X3P_O"]],
    "diff_X2P_D": [row1["X2P_D"] - row2["X2P_D"]],
    "diff_X3P_D": [row1["X3P_D"] - row2["X3P_D"]],
    "diff_dbpr_Player_1": [row1["dbpr_Player 1"] - row2["dbpr_Player 1"]],
    "diff_dbpr_Player_2": [row1["dbpr_Player 2"] - row2["dbpr_Player 2"]],
    "diff_dbpr_Player_3": [row1["dbpr_Player 3"] - row2["dbpr_Player 3"]],
    "diff_dbpr_Player_4": [row1["dbpr_Player 4"] - row2["dbpr_Player 4"]],
    "diff_dbpr_Player_5": [row1["dbpr_Player 5"] - row2["dbpr_Player 5"]],
    "diff_dbpr_Player_6": [row1["dbpr_Player 6"] - row2["dbpr_Player 6"]],
    "diff_dbpr_Player_7": [row1["dbpr_Player 7"] - row2["dbpr_Player 7"]],
    "diff_dbpr_Player_8": [row1["dbpr_Player 8"] - row2["dbpr_Player 8"]],
    "diff_obpr_Player_1": [row1["obpr_Player 1"] - row2["obpr_Player 1"]],
    "diff_obpr_Player_2": [row1["obpr_Player 2"] - row2["obpr_Player 2"]],
    "diff_obpr_Player_3": [row1["obpr_Player 3"] - row2["obpr_Player 3"]],
    "diff_obpr_Player_4": [row1["obpr_Player 4"] - row2["obpr_Player 4"]],
    "diff_obpr_Player_5": [row1["obpr_Player 5"] - row2["obpr_Player 5"]],
    "diff_obpr_Player_6": [row1["obpr_Player 6"] - row2["obpr_Player 6"]],
    "diff_obpr_Player_7": [row1["obpr_Player 7"] - row2["obpr_Player 7"]],
    "diff_obpr_Player_8": [row1["obpr_Player 8"] - row2["obpr_Player 8"]],
   
    "diff_SQ_PPP_Player_1": [row1["SQ.PPP_Player 1"] - row2["SQ.PPP_Player 1"]],
    "diff_SQ_PPP_Player_2": [row1["SQ.PPP_Player 2"] - row2["SQ.PPP_Player 2"]],
    "diff_SQ_PPP_Player_3": [row1["SQ.PPP_Player 3"] - row2["SQ.PPP_Player 3"]],
    "diff_SQ_PPP_Player_4": [row1["SQ.PPP_Player 4"] - row2["SQ.PPP_Player 4"]],
    "diff_SQ_PPP_Player_5": [row1["SQ.PPP_Player 5"] - row2["SQ.PPP_Player 5"]],
    "diff_SQ_PPP_Player_6": [row1["SQ.PPP_Player 6"] - row2["SQ.PPP_Player 6"]],
    "diff_SQ_PPP_Player_7": [row1["SQ.PPP_Player 7"] - row2["SQ.PPP_Player 7"]],
    "diff_SQ_PPP_Player_8": [row1["SQ.PPP_Player 8"] - row2["SQ.PPP_Player 8"]],
    "diff_Good_Possession_Rate_Player_1": [row1["Good_Possession_Rate_Player 1"] - row2["Good_Possession_Rate_Player 1"]],
    "diff_Good_Possession_Rate_Player_2": [row1["Good_Possession_Rate_Player 2"] - row2["Good_Possession_Rate_Player 2"]],
    "diff_Good_Possession_Rate_Player_3": [row1["Good_Possession_Rate_Player 3"] - row2["Good_Possession_Rate_Player 3"]],
    "diff_Good_Possession_Rate_Player_4": [row1["Good_Possession_Rate_Player 4"] - row2["Good_Possession_Rate_Player 4"]],
    "diff_Good_Possession_Rate_Player_5": [row1["Good_Possession_Rate_Player 5"] - row2["Good_Possession_Rate_Player 5"]],
    "diff_Good_Possession_Rate_Player_6": [row1["Good_Possession_Rate_Player 6"] - row2["Good_Possession_Rate_Player 6"]],
    "diff_Good_Possession_Rate_Player_7": [row1["Good_Possession_Rate_Player 7"] - row2["Good_Possession_Rate_Player 7"]],
    "diff_Good_Possession_Rate_Player_8": [row1["Good_Possession_Rate_Player 8"] - row2["Good_Possession_Rate_Player 8"]],
    "diff_Shot_Making_Player_1": [row1["Shot.Making_Player 1"] - row2["Shot.Making_Player 1"]],
    "diff_Shot_Making_Player_2": [row1["Shot.Making_Player 2"] - row2["Shot.Making_Player 2"]],
    "diff_Shot_Making_Player_3": [row1["Shot.Making_Player 3"] - row2["Shot.Making_Player 3"]],
    "diff_Shot_Making_Player_4": [row1["Shot.Making_Player 4"] - row2["Shot.Making_Player 4"]],
    "diff_Shot_Making_Player_5": [row1["Shot.Making_Player 5"] - row2["Shot.Making_Player 5"]],
    "diff_Shot_Making_Player_6": [row1["Shot.Making_Player 6"] - row2["Shot.Making_Player 6"]],
    "diff_Shot_Making_Player_7": [row1["Shot.Making_Player 7"] - row2["Shot.Making_Player 7"]],
    "diff_Shot_Making_Player_8": [row1["Shot.Making_Player 8"] - row2["Shot.Making_Player 8"]],
})
    
    
    
    # Predict win probability using XGBoost model
    dtest = xgb.DMatrix(features.values)
    prob = model.predict(dtest)[0]

    # Run simulations
    sims = np.random.rand(num_simulations)
    team1_wins = np.sum(prob >= sims)

    return {
        "team1": team1,
        "team1_year": team1_year,
        "team2": team2,
        "team2_year": team2_year,
        "team1_win_prob": round(team1_wins / num_simulations, 4),
        "team2_win_prob": round((num_simulations - team1_wins) / num_simulations, 4)
    }


# =========================================================
# LIVE FEATURES (mirrors your /simulate style, but using NEW table column names)
# =========================================================
def build_feature_row_live(row1, row2):
    row1 = row1.fillna(0)
    row2 = row2.fillna(0)

    features_live = pd.DataFrame({
        # TEAM LEVEL
        "diff_EFG_O": [row1["EFG_O"] - row2["EFG_O"]],
        "diff_EFG_D": [row1["EFG_D"] - row2["EFG_D"]],
        "diff_TOR": [row1["TOR"] - row2["TOR"]],
        "diff_TORD": [row1["TORD"] - row2["TORD"]],
        "diff_ORB": [row1["ORB"] - row2["ORB"]],
        "diff_DRB": [row1["DRB"] - row2["DRB"]],
        "diff_FTR": [row1["FTR"] - row2["FTR"]],
        "diff_FTRD": [row1["FTRD"] - row2["FTRD"]],
        "diff_X2P_O": [row1["X2P_O"] - row2["X2P_O"]],
        "diff_X2P_D": [row1["X2P_D"] - row2["X2P_D"]],
        "diff_X3P_O": [row1["X3P_O"] - row2["X3P_O"]],
        "diff_X3P_D": [row1["X3P_D"] - row2["X3P_D"]],

        # DBPR
        "diff_dbpr_Player_1": [row1["DBPR_Player_1"] - row2["DBPR_Player_1"]],
        "diff_dbpr_Player_2": [row1["DBPR_Player_2"] - row2["DBPR_Player_2"]],
        "diff_dbpr_Player_3": [row1["DBPR_Player_3"] - row2["DBPR_Player_3"]],
        "diff_dbpr_Player_4": [row1["DBPR_Player_4"] - row2["DBPR_Player_4"]],
        "diff_dbpr_Player_5": [row1["DBPR_Player_5"] - row2["DBPR_Player_5"]],
        "diff_dbpr_Player_6": [row1["DBPR_Player_6"] - row2["DBPR_Player_6"]],
        "diff_dbpr_Player_7": [row1["DBPR_Player_7"] - row2["DBPR_Player_7"]],
        "diff_dbpr_Player_8": [row1["DBPR_Player_8"] - row2["DBPR_Player_8"]],

        # OBPR
        "diff_obpr_Player_1": [row1["OBPR_Player_1"] - row2["OBPR_Player_1"]],
        "diff_obpr_Player_2": [row1["OBPR_Player_2"] - row2["OBPR_Player_2"]],
        "diff_obpr_Player_3": [row1["OBPR_Player_3"] - row2["OBPR_Player_3"]],
        "diff_obpr_Player_4": [row1["OBPR_Player_4"] - row2["OBPR_Player_4"]],
        "diff_obpr_Player_5": [row1["OBPR_Player_5"] - row2["OBPR_Player_5"]],
        "diff_obpr_Player_6": [row1["OBPR_Player_6"] - row2["OBPR_Player_6"]],
        "diff_obpr_Player_7": [row1["OBPR_Player_7"] - row2["OBPR_Player_7"]],
        "diff_obpr_Player_8": [row1["OBPR_Player_8"] - row2["OBPR_Player_8"]],

        # SQ PPP
        "diff_SQ_PPP_Player_1": [row1["SQ_PPP_Player_1"] - row2["SQ_PPP_Player_1"]],
        "diff_SQ_PPP_Player_2": [row1["SQ_PPP_Player_2"] - row2["SQ_PPP_Player_2"]],
        "diff_SQ_PPP_Player_3": [row1["SQ_PPP_Player_3"] - row2["SQ_PPP_Player_3"]],
        "diff_SQ_PPP_Player_4": [row1["SQ_PPP_Player_4"] - row2["SQ_PPP_Player_4"]],
        "diff_SQ_PPP_Player_5": [row1["SQ_PPP_Player_5"] - row2["SQ_PPP_Player_5"]],
        "diff_SQ_PPP_Player_6": [row1["SQ_PPP_Player_6"] - row2["SQ_PPP_Player_6"]],
        "diff_SQ_PPP_Player_7": [row1["SQ_PPP_Player_7"] - row2["SQ_PPP_Player_7"]],
        "diff_SQ_PPP_Player_8": [row1["SQ_PPP_Player_8"] - row2["SQ_PPP_Player_8"]],

        # Good Possession Rate
        "diff_Good_Possession_Rate_Player_1": [row1["Good_Possession_Rate_Player_1"] - row2["Good_Possession_Rate_Player_1"]],
        "diff_Good_Possession_Rate_Player_2": [row1["Good_Possession_Rate_Player_2"] - row2["Good_Possession_Rate_Player_2"]],
        "diff_Good_Possession_Rate_Player_3": [row1["Good_Possession_Rate_Player_3"] - row2["Good_Possession_Rate_Player_3"]],
        "diff_Good_Possession_Rate_Player_4": [row1["Good_Possession_Rate_Player_4"] - row2["Good_Possession_Rate_Player_4"]],
        "diff_Good_Possession_Rate_Player_5": [row1["Good_Possession_Rate_Player_5"] - row2["Good_Possession_Rate_Player_5"]],
        "diff_Good_Possession_Rate_Player_6": [row1["Good_Possession_Rate_Player_6"] - row2["Good_Possession_Rate_Player_6"]],
        "diff_Good_Possession_Rate_Player_7": [row1["Good_Possession_Rate_Player_7"] - row2["Good_Possession_Rate_Player_7"]],
        "diff_Good_Possession_Rate_Player_8": [row1["Good_Possession_Rate_Player_8"] - row2["Good_Possession_Rate_Player_8"]],

        # Shot Making
        "diff_Shot_Making_Player_1": [row1["Shot_Making_Player_1"] - row2["Shot_Making_Player_1"]],
        "diff_Shot_Making_Player_2": [row1["Shot_Making_Player_2"] - row2["Shot_Making_Player_2"]],
        "diff_Shot_Making_Player_3": [row1["Shot_Making_Player_3"] - row2["Shot_Making_Player_3"]],
        "diff_Shot_Making_Player_4": [row1["Shot_Making_Player_4"] - row2["Shot_Making_Player_4"]],
        "diff_Shot_Making_Player_5": [row1["Shot_Making_Player_5"] - row2["Shot_Making_Player_5"]],
        "diff_Shot_Making_Player_6": [row1["Shot_Making_Player_6"] - row2["Shot_Making_Player_6"]],
        "diff_Shot_Making_Player_7": [row1["Shot_Making_Player_7"] - row2["Shot_Making_Player_7"]],
        "diff_Shot_Making_Player_8": [row1["Shot_Making_Player_8"] - row2["Shot_Making_Player_8"]],
    })

    return features_live


# =========================================================
# NEW ENDPOINT: /simulate_live (mirrors /simulate pattern)
# =========================================================
@app.get("/simulate_live")
def simulate_live(team1: str, team2: str, year: int = 2026, num_simulations: int = 10000):

    if model_live is None:
        return {"error": "Live model not loaded"}
    
    df1 = get_team_data_live(team1, year)
    df2 = get_team_data_live(team2, year)

    if df1.empty or df2.empty:
        return {"error": "One or both teams not found"}



    row1, row2 = df1.iloc[0], df2.iloc[0]
    row1 = row1.fillna(0)
    row2 = row2.fillna(0)

    features_live = build_feature_row_live(row1, row2)

    dtest = xgb.DMatrix(features_live.values)
    prob = model_live.predict(dtest)[0]

    sims = np.random.rand(num_simulations)
    team1_wins = np.sum(prob >= sims)

    return {
        "team1": team1,
        "year": year,
        "team2": team2,
        "team1_win_prob": round(team1_wins / num_simulations, 4),
        "team2_win_prob": round((num_simulations - team1_wins) / num_simulations, 4)
    }


@app.get("/preview")
def preview_data():
    try:
        response = supabase.table('march_madness_sq').select("*").limit(5).execute()
        print("Sample data:", response.data)  # View in terminal
        return response.data  # Will display in browser too
    except Exception as e:
        print("Error previewing data:", e)
        raise HTTPException(status_code=500, detail="Failed to preview data.")


# =========================================================
# NEW: /preview_live (march_madness_sq_players)
# =========================================================
@app.get("/preview_live")
def preview_live_data():
    try:
        response = supabase.table('march_madness_sq_players').select("*").limit(5).execute()
        print("Live sample data:", response.data)
        return response.data
    except Exception as e:
        print("Error previewing live data:", e)
        raise HTTPException(status_code=500, detail="Failed to preview live data.")
