import os
import json
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay


DATA_FOLDER = "data/t20_json"


############################
# STEP 1 : LOAD DATA
############################

rows = []

for file in os.listdir(DATA_FOLDER):

    if not file.endswith(".json"):
        continue

    with open(os.path.join(DATA_FOLDER, file)) as f:
        data = json.load(f)

    info = data["info"]

    teams = info["teams"]

    if "outcome" not in info:
        continue

    outcome = info["outcome"]

    if "winner" not in outcome:
        continue

    team1 = teams[0]
    team2 = teams[1]
    winner = outcome["winner"]

    toss = info.get("toss", {})
    toss_winner = toss.get("winner", None)

    venue = info.get("venue", "Unknown")

    rows.append({
        "team1": team1,
        "team2": team2,
        "toss_winner": toss_winner,
        "venue": venue,
        "winner": winner
    })


print("Matches processed:", len(rows))


df = pd.DataFrame(rows)


############################
# STEP 2 : TEAM WIN RATE
############################

team_stats = {}

for team in pd.concat([df["team1"], df["team2"]]).unique():

    played = len(df[(df.team1 == team) | (df.team2 == team)])

    wins = len(df[df.winner == team])

    team_stats[team] = wins / played


df["team1_strength"] = df["team1"].map(team_stats)
df["team2_strength"] = df["team2"].map(team_stats)


############################
# STEP 3 : ENCODE FEATURES
############################

team_encoder = LabelEncoder()
venue_encoder = LabelEncoder()

all_teams = pd.concat([df["team1"], df["team2"]])
team_encoder.fit(all_teams)

df["team1_enc"] = team_encoder.transform(df["team1"])
df["team2_enc"] = team_encoder.transform(df["team2"])

df["toss_winner_enc"] = team_encoder.transform(df["toss_winner"])

df["venue_enc"] = venue_encoder.fit_transform(df["venue"])

df["winner_enc"] = team_encoder.transform(df["winner"])

df["target"] = (df["winner_enc"] == df["team1_enc"]).astype(int)


############################
# STEP 4 : FEATURES
############################

features = df[[
    "team1_enc",
    "team2_enc",
    "toss_winner_enc",
    "venue_enc",
    "team1_strength",
    "team2_strength"
]]

target = df["target"]


############################
# STEP 5 : TRAIN MODEL
############################

X_train, X_test, y_train, y_test = train_test_split(
    features,
    target,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)


############################
# STEP 6 : ACCURACY
############################

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print("Model Accuracy:", round(accuracy,3))


############################
# STEP 7 : CONFUSION MATRIX
############################

cm = confusion_matrix(y_test, pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()

plt.title("Model Confusion Matrix")

plt.show()


############################
# STEP 8 : FEATURE IMPORTANCE
############################

feature_names = [
    "Team1",
    "Team2",
    "Toss Winner",
    "Venue",
    "Team1 Strength",
    "Team2 Strength"
]

importances = model.feature_importances_

plt.barh(feature_names, importances)

plt.xlabel("Importance")

plt.title("Feature Importance")

plt.show()


############################
# STEP 9 : SAVE MODEL
############################

pickle.dump(model, open("cricket_model.pkl", "wb"))

print("Model saved")


############################
# STEP 10 : MATCH PREDICTION
############################

def predict_match(team1, team2, toss_winner, venue):

    t1 = team_encoder.transform([team1])[0]
    t2 = team_encoder.transform([team2])[0]
    toss = team_encoder.transform([toss_winner])[0]

    v = venue_encoder.transform([venue])[0]

    s1 = team_stats.get(team1, 0.5)
    s2 = team_stats.get(team2, 0.5)

    X = pd.DataFrame([{
        "team1_enc": t1,
        "team2_enc": t2,
        "toss_winner_enc": toss,
        "venue_enc": v,
        "team1_strength": s1,
        "team2_strength": s2
    }])

    prob = model.predict_proba(X)[0]

    team1_prob = prob[1]
    team2_prob = prob[0]

    if team1_prob > team2_prob:
        winner = team1
        confidence = team1_prob
    else:
        winner = team2
        confidence = team2_prob

    print("\n==============================")
    print(" MATCH PREDICTION SYSTEM ")
    print("==============================")

    print(f"MATCH : {team1} VS {team2}")

    print(f"PREDICTED WINNER : {winner}")

    print(f"WIN PROBABILITY : {round(confidence*100,2)} %")

    if confidence > 0.65:
        level = "HIGH"
    elif confidence > 0.55:
        level = "MEDIUM"
    else:
        level = "LOW"

    print(f"CONFIDENCE LEVEL : {level}")

    print(f"MODEL ACCURACY : {round(accuracy*100,2)} %")

    print("==============================\n")


############################
# STEP 11 : FINAL PREDICTION
############################

predict_match(
    "India",
    "New Zealand",
    "India",
    "Dubai International Cricket Stadium"
)
