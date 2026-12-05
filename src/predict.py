import pandas as pd

def predict_churn(
        model,
        customers : list[dict],
        threshold : float
    ) -> list[dict]:
    df = pd.DataFrame(customers)
    probas = model.predict_proba(df)[:, 1]

    return [
        {'ChurnProbability':float(p), 'ChurnPrediction': bool(p>threshold)}
        for p in probas
    ]