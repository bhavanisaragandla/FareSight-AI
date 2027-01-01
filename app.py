import datetime as dt
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Flight Fare Predictor", page_icon="✈️")


@st.cache_resource
def load():
    return joblib.load(Path(__file__).parent / "model.pkl")


bundle = load()
trips = bundle["trips"]

st.title("✈️ Flight Fare Predictor")
st.caption("Estimates based on March to June 2019 fares, not live prices.")

# Only offer combinations that exist in the training data
left, right = st.columns(2)
source = left.selectbox("From", sorted(trips["Source"].unique()))
trips = trips[trips["Source"] == source]
destination = right.selectbox("To", sorted(trips["Destination"].unique()))
trips = trips[trips["Destination"] == destination]
airline = left.selectbox("Airline", sorted(trips["Airline"].unique()))
trips = trips[trips["Airline"] == airline]
stops = right.selectbox("Stops", sorted(trips["Total_Stops"].astype(int).unique()))

date = left.date_input("Journey date", dt.date(2019, 5, 12))
departure = right.time_input("Departure time", dt.time(9, 0))
hours = left.number_input("Duration: hours", 0, 48, 3)
mins = right.number_input("Duration: minutes", 0, 59, 0)
info = st.selectbox("Additional info", bundle["info"],
                    index=bundle["info"].index("No info") if "No info" in bundle["info"] else 0)

if st.button("Predict fare", type="primary"):
    duration = int(hours) * 60 + int(mins)
    if duration == 0:
        st.error("Enter the flight duration.")
        st.stop()
    arrival = dt.datetime.combine(date, departure) + dt.timedelta(minutes=duration)
    row = pd.DataFrame([{
        "Airline": airline, "Source": source, "Destination": destination,
        "Total_Stops": int(stops), "Additional_Info": info,
        "Journey_Day": date.day, "Journey_Month": date.month,
        "Journey_Weekday": date.weekday(),
        "Dep_Hour": departure.hour, "Dep_Min": departure.minute,
        "Arr_Hour": arrival.hour, "Arr_Min": arrival.minute,
        "Duration_Mins": duration,
    }])[bundle["columns"]]
    price = max(float(bundle["model"].predict(row)[0]), 0)
    st.success(f"Estimated fare: ₹{price:,.0f}")
    st.write(f"Arrival: {arrival:%d %b, %H:%M}")
    if date.year != 2019 or not 3 <= date.month <= 6:
        st.warning("This date is outside the training period, so the estimate is less reliable.")
