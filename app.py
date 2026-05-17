from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.linear_model import LinearRegression
import numpy as np
import os
import pandas as pd
from sklearn.datasets import make_classification

app = FastAPI()

######## LAB 07 ###########

# Generowanie zbioru historycznego
X_train, y_train = make_classification(
    n_samples=1000,
    n_features=5,
    random_state=42
)

df_train = pd.DataFrame(
    X_train,
    columns=[f"feature_{i}" for i in range(5)]
)

df_train["target"] = y_train


# Generowanie zbióru produkcyjnego
X_prod, y_prod = make_classification(
    n_samples=300,
    n_features=5,
    random_state=999
)

df_prod = pd.DataFrame(
    X_prod,
    columns=[f"feature_{i}" for i in range(5)]
)

df_prod["target"] = y_prod

# Wyświetlenie wygenerowanych zbioróws
print("Dane historyczne:")
print(df_train.head())

print("\nDane produkcyjne:")
print(df_prod.head())





@app.get("/")
def read_root():
    return {"message": "Hello"}



# DODANIE MODELU

# dane treningowe
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])

# trenowanie modelu
model = LinearRegression()
model.fit(X, y)

# model danych wejściowych do endpointu
class InputData(BaseModel):
    x: float

@app.post("/predict")
def predict(data: InputData):
    prediction = model.predict([[data.x]])
    return {
        "x": data.x,
        "prediction": float(prediction[0])
    }


@app.get("/info")
def info():
    return {
        "model_type": "LinearRegression",
        "number_of_features": 1,
        "training_samples": len(X),
        "model_version": os.getenv("MODEL_VERSION", "brak")
    }

@app.get("/health")
def health():
    return {"status": "ok"}
