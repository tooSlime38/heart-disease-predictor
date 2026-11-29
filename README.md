# Heart Disease Prediction Model

This project trains and evaluates models that estimate the probability of heart disease from the supplied synthetic hospital dataset.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Train

Run the following from this folder:

```powershell
python train_heart_disease_model.py
```

The script:

- removes the identifier column when present;
- performs a 80/20 stratified train/test split;
- compares logistic regression and random forest using 5-fold cross-validation;
- selects the model with the highest cross-validation ROC-AUC;
- saves `heart_disease_model.joblib`;
- saves test metrics and the selected model in `model_metrics.json`.

## Predict

Use Python after training:

```python
from pathlib import Path
from train_heart_disease_model import predict

result = predict(
    Path("heart_disease_model.joblib"),
    {
        "age": 55,
        "sex": "Male",
        "blood_pressure": 140,
        "cholesterol": 220,
        "bmi": 28.5,
        "smoker": "Yes",
        "diabetes": "No",
        "physical_activity": 2,
        "family_history": "Yes",
        "stress_level": 6,
    },
)
print(result)
```

The result is a screening estimate from a synthetic dataset, not a medical diagnosis.

## Web Interface

Start the local interface:

```powershell
python app.py
```

Then open `http://127.0.0.1:5000`.

## Deploy to Render

1. Push this project to GitHub.
2. Open the [Render New Web Service](https://dashboard.render.com/select-repo) page.
3. Connect the GitHub repository.
4. Render can read `render.yaml` and use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app`
