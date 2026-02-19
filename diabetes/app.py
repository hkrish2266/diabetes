from fastapi import FastAPI
import pickle
import numpy as np
from pydantic import BaseModel

# ----- Load Model and Scaler -----
model = pickle.load(open(r"C:\Users\madak\Desktop\python_libraries\scikitlearn\model_selection___\diabetes\best_model.pkl", "rb"))
scaler = pickle.load(open(r"C:\Users\madak\Desktop\python_libraries\scikitlearn\model_selection___\diabetes\scaler.pkl", "rb"))
print(type(model))
data=np.array([[6,148,72,35,0,33.6,0.627,50]])
data_scal=scaler.transform(data)
print(model.predict(data_scal)[0])

# ----- Define Request Body Schema -----
class InputData(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float


app = FastAPI()


@app.get("/")
def home():
    return {"message": "Diabetes prediction API is running!"}


@app.post("/predict")
def predict(data: InputData):
    # Convert JSON to numpy array
    arr = np.array([[data.Pregnancies,
                     data.Glucose,
                     data.BloodPressure,
                     data.SkinThickness,
                     data.Insulin,
                     data.BMI,
                     data.DiabetesPedigreeFunction,
                     data.Age]])

    # Scale input
    arr_scaled = scaler.transform(arr)

    # Predict
    pred = model.predict(arr_scaled)[0]

    return {"prediction": int(pred)}


# uvicorn learning_with_datasets.classification_based.basic.diabetes.app:app --reload --port 9000
