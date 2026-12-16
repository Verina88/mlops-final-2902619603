
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel


MODEL_PATH = Path(__file__).parent / "model.joblib"

FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min"
]
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(lifespan=lifespan)

class MachineData(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: MachineData, request: Request):
    model = request.app.state.model

    input_data = pd.DataFrame(
        [data.model_dump()],
        columns=FEATURES
    )

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]
    failure_index = list(model.classes_).index(1)

    failure_probability = float(
        probabilities[failure_index]
    )

    return {
        "prediction": prediction,
        "failure_probability": round(failure_probability, 6)
    }
