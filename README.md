# PayGuard: Transaction Fraud Risk API

## Overview

PayGuard is a fraud-risk scoring API built with Python and scikit-learn using the PaySim synthetic mobile-money transaction dataset. It scores transactions and recommends which ones to send to a human review queue. The review threshold is selected to match a target review capacity.

The project demonstrates an end-to-end machine learning workflow: chronological data preparation, imbalanced classification, model evaluation, API serving, request validation, structured logging, Docker packaging, and automated tests.

## Evaluation results

The model was trained on 6,082,007 transactions and evaluated on a later, out-of-time holdout of 89,466 transactions. On the full holdout, average precision was **0.1821**. Using the review threshold selected on validation data, the API would flag **935 transactions (1.05%)**, including **270 of 1,252 fraud cases** (**28.88% precision; 21.57% recall**).

Results depend on the evaluation window. Excluding the final unusual steps (719–743), the same threshold flagged **876 transactions (0.98%)** and found **211 of 956 fraud cases** (**24.09% precision; 22.07% recall**). This shows how alert volume and precision can change when the data distribution shifts.

The threshold was selected to target a 1% review capacity on validation data. The holdout was not used to choose the threshold. However, fraud counts in the holdout were inspected during exploratory analysis, so this is an out-of-time evaluation with exploratory label inspection, not a completely untouched test set.

## Tech stack

- **Python 3.12** — data preparation, model training, and API
- **pandas** — loading and preparing transaction data
- **scikit-learn** — preprocessing, logistic regression, and evaluation
- **FastAPI and Uvicorn** — serving risk scores over HTTP
- **Pydantic** — request and response validation
- **pytest and Starlette TestClient** — API regression tests
- **uv** — Python environment and dependency management
- **Docker** — container packaging
- **GitHub Actions** — continuous integration
- **joblib** — loading the trained model artifact

## Run locally

Prerequisites: Python 3.12 and [uv](https://docs.astral.sh/uv/).

Install the locked dependencies:

```bash
uv sync --locked
```

The repository includes a small demo model and its metadata, so you can start the API without downloading the dataset:

```bash
uv run uvicorn src.api:app --reload
```

Leave that terminal open while using the API. Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), expand **POST `/score`**, click **Try it out**, and submit:

```json
{
  "transaction_type": "TRANSFER",
  "amount": 181.0
}
```

The response includes a risk score, a review recommendation, the threshold, and the model version. Stop the server by pressing **Ctrl+C** in the terminal where it is running.

## Run tests

The API tests use a small tracked model artifact and do not require downloading the PaySim dataset.

```bash
uv sync --locked --all-groups
uv run --locked python -m pytest -q
```

GitHub Actions runs the tests on pushes and pull requests. The workflow is defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Run with Docker

Build the image from the project folder:

```bash
docker build -t payguard-api:0.2 .
```

Start the API container:

```bash
docker run --rm -p 8001:8000 payguard-api:0.2
```

Open [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs) to try the API. Press **Ctrl+C** in that Terminal window to stop the container.

The image includes the API and model files. The dataset and local Python environment are excluded from the Docker build context.

## Retrain and evaluate

To prepare new data and retrain the model, download the [PaySim dataset from Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) and place its CSV here:

```text
data/raw/PS_20174392719_1491204439457_log.csv
```

Prepare the data and train the model:

```bash
uv run python src/prepare_data.py
uv run python src/train_model.py
```

Evaluate the trained model on the out-of-time holdout:

```bash
uv run python src/evaluate_holdout.py
```

## Data, model, and limitations

PayGuard uses the synthetic PaySim mobile-money dataset. The raw and processed datasets are excluded from Git. The small demo model and its metadata are tracked so the API can run and the tests can pass from a fresh clone.

This is a learning project using synthetic data. Its results should not be treated as evidence of real-world fraud-detection performance. Fraud counts in the holdout were inspected during exploratory analysis, so it is not a completely untouched test set.

The scoring API accepts transaction types `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, and `TRANSFER`. The amount must be a finite number greater than or equal to zero. Extra fields are rejected. Invalid requests return HTTP 422 with details about the validation error.

Unexpected server-side errors return a generic HTTP 500 response with an `X-Request-ID` header. The structured failure log records the same request ID and the exception type for troubleshooting; internal exception details are not returned to the caller.
