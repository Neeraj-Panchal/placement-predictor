import pickle
import numpy as np
import streamlit as st

st.set_page_config(page_title="Placement Predictor", page_icon="🎓")
st.title("Placement Predictor")

iq = st.number_input("Enter IQ of the student", min_value=50.0, max_value=200.0, value=110.0, step=1.0)
cgpa = st.number_input("Enter CGPA of the student", min_value=0.0, max_value=10.0, value=7.0, step=0.1)


@st.cache_resource
def load_bundle():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


bundle = load_bundle()

if st.button("Predict"):
    # Notebook mein x ka order [cgpa, iq] tha, isliye wahi order rakha hai[cite: 12, 13]
    features = np.array([[cgpa, iq]], dtype=float)

    if isinstance(bundle, dict) and "scaler" in bundle and "model" in bundle:
        features = bundle["scaler"].transform(features)
        model = bundle["model"]
    else:
        model = bundle

    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1] if hasattr(model, "predict_proba") else None

    if pred == 1:
        st.success(f"Placement Hoga{f' ({prob:.1%})' if prob is not None else ''}")
    else:
        st.warning(f"Placement Nahi Hoga{f' ({prob:.1%})' if prob is not None else ''}")

st.caption("Built by Neeraj Panchal • Logistic Regression + StandardScaler")

with st.sidebar:
    st.markdown("### About")
    st.write("Placement prediction app trained on IQ and CGPA.")
    st.markdown("[GitHub Repository](https://github.com/Neeraj-Panchal/placement-predictor)")

st.markdown("---")
st.markdown(
    "Made by **Neeraj Panchal** · "
    "[GitHub](https://github.com/Neeraj-Panchal/placement-predictor)"
)