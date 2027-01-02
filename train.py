"""Run once on your PC with Flight_Fare.xlsx in this folder."""
import re
from importlib.metadata import version

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


def minutes(text):
    h, m = re.search(r"(\d+)h", text), re.search(r"(\d+)m", text)
    return (int(h.group(1)) if h else 0) * 60 + (int(m.group(1)) if m else 0)


# Same cleaning and features as the notebook
df = pd.read_excel("Flight_Fare.xlsx").dropna()
df["Source"] = df["Source"].replace({"Banglore": "Bangalore"})
df["Destination"] = df["Destination"].replace({"Banglore": "Bangalore", "New Delhi": "Delhi"})
df["Additional_Info"] = df["Additional_Info"].replace({"No Info": "No info"})
df = df.drop_duplicates().reset_index(drop=True)

date = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y")
dep = pd.to_datetime(df["Dep_Time"], format="%H:%M")
arr = pd.to_datetime(df["Arrival_Time"].str[:5], format="%H:%M")
df["Journey_Day"], df["Journey_Month"], df["Journey_Weekday"] = date.dt.day, date.dt.month, date.dt.dayofweek
df["Dep_Hour"], df["Dep_Min"] = dep.dt.hour, dep.dt.minute
df["Arr_Hour"], df["Arr_Min"] = arr.dt.hour, arr.dt.minute
df["Duration_Mins"] = df["Duration"].apply(minutes)
df["Total_Stops"] = df["Total_Stops"].map(
    {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4})
counts = df["Additional_Info"].value_counts()
df["Additional_Info"] = df["Additional_Info"].replace(counts[counts < 50].index, "Other")
df = df.drop(columns=["Date_of_Journey", "Dep_Time", "Arrival_Time", "Duration", "Route"])

X, y = df.drop(columns="Price"), df["Price"]
cats = ["Airline", "Source", "Destination", "Additional_Info"]
nums = [c for c in X.columns if c not in cats]
model = Pipeline([
    ("prep", ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ("num", "passthrough", nums)])),
    ("model", XGBRegressor(n_estimators=600, learning_rate=0.1, max_depth=8, subsample=1.0,
                           colsample_bytree=0.6, min_child_weight=3, reg_lambda=5,
                           random_state=42)),
]).fit(X, y)

trips = X[["Source", "Destination", "Airline", "Total_Stops"]].drop_duplicates()
joblib.dump({"model": model, "columns": list(X.columns), "trips": trips,
             "info": sorted(X["Additional_Info"].unique())}, "model.pkl", compress=3)

# Pin the versions that created model.pkl so the server can load it
with open("requirements.txt", "w") as f:
    for name in ["streamlit", "pandas", "numpy", "scikit-learn", "joblib"]:
        f.write(f"{name}=={version(name)}\n")
    f.write(f"xgboost-cpu=={version('xgboost')}\n")
print("Created model.pkl and requirements.txt")
