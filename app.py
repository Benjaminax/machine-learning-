import joblib, pandas as pd, streamlit as st
import ml_utils  # noqa: F401  (needed to unpickle the pipeline)

st.set_page_config(page_title="Maternal Health Risk Predictor", page_icon="🤰", layout="centered")

@st.cache_resource
def load():
    return joblib.load("model.joblib")

bundle = load()
model, FEATURES, CLASSES = bundle["model"], bundle["features"], bundle["classes"]

st.title("Maternal Health Risk Predictor")
st.caption("DataHarbor Analytics · screening aid for antenatal visits. It supports, and never replaces, clinical judgement.")

with st.form("patient"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", 10, 70, 25)
    sbp = c2.number_input("Systolic BP (mmHg)", 70, 200, 120)
    dbp = c1.number_input("Diastolic BP (mmHg)", 40, 130, 80)
    bs = c2.number_input("Blood sugar BS (mmol/L)", 3.0, 25.0, 7.5, step=0.1)
    temp = c1.number_input("Body temperature (°F)", 95.0, 106.0, 98.0, step=0.1)
    hr = c2.number_input("Heart rate (bpm)", 40, 140, 76)
    go = st.form_submit_button("Predict risk", type="primary")

if go:
    x = pd.DataFrame([[age, sbp, dbp, bs, temp, hr]], columns=FEATURES)
    proba = model.predict_proba(x)[0]
    pred = CLASSES[int(proba.argmax())]
    p_high = float(proba[CLASSES.index("high risk")])
    colour = {"low risk": "green", "mid risk": "orange", "high risk": "red"}[pred]
    st.markdown(f"### Predicted class: :{colour}[{pred.upper()}]")
    st.metric("Probability of the predicted class", f"{proba.max():.1%}")
    st.progress(p_high, text=f"P(high risk) = {p_high:.1%}")
    st.dataframe(pd.DataFrame({"class": CLASSES, "probability": [f"{p:.1%}" for p in proba]}), hide_index=True)
    if p_high > 0.5:
        st.error("More than a 50% chance of high risk: prioritise for specialist review.")
    elif pred == "high risk":
        st.warning("High risk is the most likely class: consider specialist review.")
    if hr < 30:
        st.info("Heart rate below 30 bpm is treated as a data-entry error and replaced with a typical value.")

with st.expander("About the model"):
    st.write(f"Model: **{bundle['name']}**, trained on 452 de-duplicated UCI Maternal Health Risk records. "
             "Optimised for recall on the high-risk class. Weakest on the mid-risk class, and less reliable for patients under 20. "
             "Small training set: treat output as a screening signal only.")
