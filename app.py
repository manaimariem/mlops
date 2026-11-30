
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException

from model_pipeline import (
    load_model,
    predict_model,
    num_features,
    bin_features,
    cat_features,
)

# Création de l'application FastAPI
app = FastAPI(title="ML Prediction API")

# Chargement du modèle entraîné
model = load_model()

# Liste des caractéristiques attendues
expected_features = num_features + bin_features + cat_features


@app.get("/")
def home():
    return {"message": "Bienvenue dans l'API de prédiction !"}


@app.post("/predict")
def predict(data: dict[str, Any]):
    # Vérification des caractéristiques obligatoires
    missing_features = [
        feature for feature in expected_features if feature not in data
    ]

    if missing_features:
        raise HTTPException(
            status_code=422,
            detail=f"Caractéristiques manquantes : {missing_features}",
        )

    try:
        # Conversion des données JSON en DataFrame
        X = pd.DataFrame(
            [{feature: data[feature] for feature in expected_features}]
        )

        # Prédiction avec la fonction existante
        predictions, probabilities = predict_model(model, X)

        return {
            "prediction": int(predictions[0]),
            "probability": float(probabilities[0]),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
