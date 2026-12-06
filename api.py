import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, NonNegativeFloat


class Abalone(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    sex: Literal["M", "F", "I"]
    length: NonNegativeFloat
    diameter: NonNegativeFloat
    height: NonNegativeFloat
    whole_weight: NonNegativeFloat
    shucked_weight: NonNegativeFloat
    viscera_weight: NonNegativeFloat
    shell_weight: NonNegativeFloat


@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    with path.open("rb") as f:
        app.state.model = pickle.load(f)
    yield


app = FastAPI(title="Abalone: число колец", lifespan=lifespan)


@app.post("/predict")
def predict(row: Abalone, request: Request):
    df = pd.DataFrame([row.model_dump()])
    pred = request.app.state.model.predict(df)
    return {"prediction": float(pred[0])}
