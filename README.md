# Placement Predictor

A Streamlit web application that predicts whether a student is likely to be placed based on **IQ** and **CGPA**, using a trained **Logistic Regression** model paired with **StandardScaler**.

- **Live Demo:** https://placement-predictor-rwqydkzhp8qfzunmebn8mr.streamlit.app/
- **Repository:** https://github.com/Neeraj-Panchal/placement-predictor

## Features

- Interactive numeric inputs for **IQ** (`50.0–200.0`) and **CGPA** (`0.0–10.0`).
- Cached model/scaler bundle loading via `@st.cache_resource`.
- Placement prediction with probability percentage display (`Placement Hoga` / `Placement Nahi Hoga`).
- Sidebar project info and direct link to the GitHub repository.

## Project Structure

    placement-predictor/
    ├── .gitignore
    ├── app.py
    ├── model.pkl
    └── requirements.txt

## Tech Stack

- **Python**
- **Streamlit**
- **NumPy**
- **scikit-learn** (`LogisticRegression`, `StandardScaler`)

## Local Setup & Run

1. Clone the repository:

       git clone git@github.com:Neeraj-Panchal/placement-predictor.git
       cd placement-predictor

2. Create and activate a virtual environment:

       python -m venv .venv
       .\.venv\Scripts\Activate.ps1

3. Install dependencies:

       pip install -r requirements.txt

4. Start the Streamlit app:

       streamlit run app.py

## Model Notes

- Trained on 1,000 student records (`cgpa`, `iq`, `placement`), achieving around `0.85` accuracy on the held-out test split.
- Feature order during inference matches training (`[cgpa, iq]`), and `model.pkl` stores the scaler and classifier together so raw inputs are scaled consistently.

## Author

**Neeraj Panchal**  
GitHub: [Neeraj-Panchal](https://github.com/Neeraj-Panchal)
