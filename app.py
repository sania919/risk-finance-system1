from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# Load trained model (path correct)
model = joblib.load(r"C:\Users\Sania\Downloads\loan_model.pkl")

# Input schema (match dataset columns)
class LoanInput(BaseModel):
    Gender: int
    Married: int
    Dependents: int
    Education: int
    Self_Employed: int
    ApplicantIncome: int
    CoapplicantIncome: int
    LoanAmount: int
    Loan_Amount_Term: int
    Credit_History: int
    Property_Area: int

# Root route (to avoid 404)
@app.get("/")
def home():
    return {"message": "Loan Prediction API is running"}

# Prediction route
@app.post("/predict")
def predict(data: LoanInput):
    df = pd.DataFrame([data.dict()])
    prediction = model.predict(df)[0]
    return {"loan_status": prediction}