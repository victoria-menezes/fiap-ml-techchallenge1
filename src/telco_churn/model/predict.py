import pandas as pd
from sklearn.pipeline import Pipeline

def predict_churn(
        model: Pipeline,
        customers: list[dict[str, str | int | float]],
        threshold: float
    ) -> list[dict[str, float | bool]]:
    """
    Estimates how likely each customer is to cancel.

    Parameters
    ---
    model : Pipeline
        The trained model, including pre-processing
    customers : list[dict[str, str | int | float]]
        One dictionary per customer, with column names as keys
    threshold : float
        Probabilities at or above this count as churn

    Returns
    ---
    list[dict[str, float | bool]]
    """
    df = pd.DataFrame(customers)
    probas = model.predict_proba(df)[:, 1]

    return [
        {'ChurnProbability':float(p), 'ChurnPrediction': bool(p>=threshold)}
        for p in probas
    ]