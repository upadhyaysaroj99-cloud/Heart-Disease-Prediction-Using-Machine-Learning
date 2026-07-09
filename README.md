# Heart Disease Prediction Model

This project trains a machine learning model to predict heart disease risk from a CSV dataset.

## Expected CSV format

Your dataset should contain patient feature columns and a diagnosis column.

This project supports `target`, `AHD`, or `HeartDisease` as the diagnosis column.
Your current `heart.csv` file uses:

```text
Age, Sex, ChestPain, RestBP, Chol, Fbs, RestECG, MaxHR, ExAng, Oldpeak, Slope, Ca, Thal, AHD
```

The script automatically converts `AHD = Yes` to `1` and `AHD = No` to `0`.

## Install dependencies

```powershell
pip install -r requirements.txt
```

## Train the model

```powershell
python heart_disease_prediction.py train --csv heart.csv
```

This prints accuracy, confusion matrix, and classification report, then saves:

```text
heart_disease_model.joblib
```

## Predict one patient

Use the same feature names that appear in your CSV:

```powershell
python heart_disease_prediction.py predict Age=63 Sex=1 ChestPain=typical RestBP=145 Chol=233 Fbs=1 RestECG=2 MaxHR=150 ExAng=0 Oldpeak=2.3 Slope=3 Ca=0 Thal=fixed
```

The script returns a low-risk or high-risk prediction and the estimated probability.

## Run the web interface

Train the model first if `heart_disease_model.joblib` is not already present:

```powershell
python heart_disease_prediction.py train --csv heart.csv
```

Then start the web app:

```powershell
python app.py
```

Or double-click:

```text
run_web_app.bat
```

Open this address in your browser:

```text
http://127.0.0.1:5000
```

The web page includes both a direct prediction form and an AI-style chatbot that asks for patient details step by step.

## Make the project public on the internet

This project is ready to deploy as a Python web service.

### Option 1: Render

1. Create a GitHub repository and upload this project.
2. Go to Render and create a new Web Service.
3. Connect your GitHub repository.
4. Use these settings:

```text
Build Command: pip install -r requirements.txt && python heart_disease_prediction.py train --csv heart.csv
Start Command: gunicorn app:app
```

The included `render.yaml`, `Procfile`, and `runtime.txt` files are already prepared for this.

### Option 2: Any Python hosting service

Use this as the production start command:

```text
gunicorn app:app
```

Make sure these files are uploaded with the project:

```text
heart.csv
heart_disease_prediction.py
app.py
templates/
static/
requirements.txt
```

## Important note

This is an educational machine learning example. It should not be used as medical advice or as a substitute for professional diagnosis.
