from fastapi import FastAPI
import joblib
app = FastAPI()
model = joblib.load("student_model.pkl")
@app.get("/")
def home():
    return{"message":"Student Prediction API"}
@app.get("/predict/{hours}")
def predict(hours:float):
    prediction = model.predict([[hours]])
    if prediction[0] == 1:
        result = "Pass"
    else:
        result = "Fail"
    return {"Prediction": result}