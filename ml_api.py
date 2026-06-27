from __future__ import annotations

from threading import Thread
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from raw_muse_preprocessing import load_model_resources, predict_stress


class PredictionRequest(BaseModel):
    samples: List[float] = Field(..., min_length=32)


app = FastAPI(title="MediHub EEG Stress ML API")
MODEL_STATE = {"status": "loading", "message": "Model is loading."}


def warm_model() -> None:
    try:
        load_model_resources()
        MODEL_STATE["status"] = "ready"
        MODEL_STATE["message"] = "Model is ready to predict."
    except Exception as exc:
        MODEL_STATE["status"] = "error"
        MODEL_STATE["message"] = str(exc)


@app.on_event("startup")
def startup() -> None:
    Thread(target=warm_model, daemon=True).start()


@app.get("/health")
def health() -> dict[str, str]:
    return {"service": "medihub-eeg-ml", **MODEL_STATE}


@app.post("/predict")
def predict(payload: PredictionRequest) -> dict:
    if MODEL_STATE["status"] != "ready":
        raise HTTPException(status_code=503, detail=MODEL_STATE["message"])
    try:
        return predict_stress(payload.samples)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
