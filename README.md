# Lending Club Loan Default Prediction (ML + Deep Learning)

This project predicts loan default risk using Lending Club-style loan data. It includes exploratory data analysis, feature preprocessing, baseline modeling, and a simple neural network classifier.

## Project structure
- `notebooks/` — Jupyter notebook with the full workflow
- `data/` — place the dataset here (not committed by default)
- `requirements.txt` — Python dependencies

## Dataset
The notebook expects a CSV named **`loan_data.csv`**.

Place your dataset at:
- `data/loan_data.csv`

Then, in the notebook, update the load line to:
```python
df = pd.read_csv("data/loan_data.csv")
```

> If your dataset is small and you *want* it in GitHub, remove the `data/*.csv` rule from `.gitignore`.

## How to run
1. Create/activate a virtual environment (recommended)
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Open the notebook in Jupyter or VS Code and run cells top-to-bottom.

## Skills demonstrated
- Data cleaning & EDA (Pandas, NumPy, Seaborn/Matplotlib)
- Train/test split, scaling, evaluation (Scikit-learn)
- Neural network classifier with early stopping (TensorFlow/Keras)
- Metrics: confusion matrix, classification report, ROC-AUC
