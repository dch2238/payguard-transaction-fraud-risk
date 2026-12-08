# PayGuard: Transaction Fraud Risk API

## Overview

PayGuard is a fraud-risk scoring API built with Python and scikit-learn using the PaySim synthetic mobile-money transaction dataset. It scores transactions and recommends which ones to send to a human review queue, using a threshold selected to match a target review capacity. The project demonstrates an end-to-end machine learning workflow, from chronological data preparation and imbalanced classification to model evaluation, API serving, and structured request logging.

## Evaluation results

The model was trained on 6,082,007 transactions and evaluated on a later, out-of-time holdout of 89,466 transactions. On the full holdout, average precision was **0.1821**. Using the review threshold selected on validation data, the API would flag **935 transactions (1.05%)**, including **270 of 1,252 fraud cases** (**28.88% precision; 21.57% recall**).

Results depend on the evaluation window. Excluding the final unusual steps (719–743), the same threshold flagged **876 transactions (0.98%)** and found **211 of 956 fraud cases** (**24.09% precision; 22.07% recall**). This shows how a fixed threshold’s alert volume and precision can change when the data distribution shifts.

The threshold was selected to target a 1% review capacity on validation data. The holdout was not used to choose the threshold. However, fraud counts in the holdout were inspected during exploratory analysis, so this is an out-of-time evaluation with exploratory label inspection, not a completely untouched test set.

## Tech stack

- **Python 3.12** — data preparation, model training, and API
- **pandas** — loading and preparing transaction data
- **scikit-learn** — preprocessing, logistic regression, and evaluation
- **FastAPI and Uvicorn** — serving risk scores over HTTP
- **joblib** — saving and loading the trained model
- **uv** — Python environment and dependency management

## Run locally

Prerequisites: Python 3.12 and [uv](https://docs.astral.sh/uv/).

Install dependencies:

```bash
uv sync
```

Download the [PaySim dataset from Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) and put its CSV here:

```text
data/raw/PS_20174392719_1491204439457_log.csv
```

Prepare the data and train the model:

```bash
uv run python src/prepare_data.py
uv run python src/train_model.py
```

Start the API:

```bash
uv run uvicorn src.api:app --reload
```

Leave that terminal window open while using the API. Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), expand **POST `/score`**, click **Try it out**, and submit:

```json
{
  "transaction_type": "TRANSFER",
  "amount": 181.0
}
```

The response includes a risk score, a review recommendation, the threshold, and the model version. Stop the server by pressing **Ctrl+C** in the terminal where it is running.

## Run with Docker

Build the image from the project folder:

```bash
docker build -t payguard-api:0.1 .
```

Start the API container:

```bash
docker run --rm -p 8001:8000 payguard-api:0.1
```

Open [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs) to try the API. Press **Ctrl+C** in that Terminal window to stop the container.

The image includes the trained model files. The dataset and local Python environment are excluded from the Docker build context.

## Evaluate

Run the holdout evaluation:

```bash
uv run python src/evaluate_holdout.py
```

## Data and limitations

PayGuard uses the synthetic PaySim mobile-money dataset. The dataset is not included in this repository; download it from Kaggle and place the CSV at the path shown above. Generated data and model artifacts are excluded from Git.

This is a learning project using synthetic data. Its results should not be treated as evidence of real-world fraud detection performance. Fraud counts in the holdout were inspected during exploratory analysis, so it is not a completely untouched test set.

Request validation: transaction_type must be CASH_IN, CASH_OUT, DEBIT, PAYMENT, or TRANSFER. amount must be a finite number greater than or equal to zero. Extra fields are rejected. Invalid requests return HTTP 422 with details about the field that failed validation.