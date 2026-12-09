import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

model = joblib.load(MODEL_PATH)
metadata = json.loads(METADATA_PATH.read_text())

MODEL_VERSION = metadata["model_version"]
REVIEW_THRESHOLD = float(metadata["review_threshold"])

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("payguard.api")

app = FastAPI(
    title="PayGuard Fraud Risk API",
    version=MODEL_VERSION,
)


@app.middleware("http")
async def log_request(request: Request, call_next):
    request_id = uuid4().hex
    started = perf_counter()

    try:
        response = await call_next(request)
    except Exception as error:
        logger.error(
            json.dumps(
                {
                    "event": "request_failed",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": 500,
                    "latency_ms": round((perf_counter() - started) * 1000, 2),
                    "model_version": MODEL_VERSION,
                    "exception_type": type(error).__name__,
                }
            )
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal Server Error"},
            headers={"X-Request-ID": request_id},
        )

    response.headers["X-Request-ID"] = request_id
    logger.info(
        json.dumps(
            {
                "event": "request_completed",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": round((perf_counter() - started) * 1000, 2),
                "model_version": MODEL_VERSION,
            }
        )
    )
    return response


class TransactionRequest(BaseModel):
    transaction_type: Literal[
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER",
    ]
    amount: float = Field(ge=0, allow_inf_nan=False)
    model_config = ConfigDict(extra="forbid")


class ScoreResponse(BaseModel):
    risk_score: float
    review_recommended: bool
    review_threshold: float
    model_version: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
    }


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
        review_recommended=risk_score >= REVIEW_THRESHOLD,
        review_threshold=REVIEW_THRESHOLD,
        model_version=MODEL_VERSION,
    )
