from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


MODEL_VERSION = "0.1.0"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="PayGuard Fraud Risk API",
    version=MODEL_VERSION,
)


class TransactionRequest(BaseModel):
    transaction_type: Literal[
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER",
    ]
    amount: float = Field(ge=0, allow_inf_nan=False)


class ScoreResponse(BaseModel):
    risk_score: float
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/score", response_model=ScoreResponse)
def score_transaction(transaction: TransactionRequest):
    model_input = pd.DataFrame(
        [
            {
                "type": transaction.transaction_type,
                "amount": transaction.amount,
            }
        ]
    )

    risk_score = float(model.predict_proba(model_input)[0, 1])

    return ScoreResponse(
        risk_score=risk_score,
        model_version=MODEL_VERSION,
    )