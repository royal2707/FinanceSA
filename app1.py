# file: app.py
import streamlit as st
import joblib
import pandas as pd
model = joblib.load('model.pkl')
cols = json.load(open('columns.json'))

st.title("Stock Sentiment -> Price Impact Demo")
ticker = st.text_input("Ticker (e.g. RELIANCE.NS)", "RELIANCE.NS")
if st.button("Predict (use latest data)"):
    # You should implement fetch_latest_features(ticker) to return a dict of FEATURES
    feat = fetch_latest_features(ticker)  # implement in notebook
    X = pd.DataFrame([feat])[cols]
    prob = model.predict_proba(X)[0,1]
    st.metric("Probability Up (next day)", f"{prob:.2f}")

