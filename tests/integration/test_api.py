import pytest

from fastapi.testclient import TestClient
from httpx import Response

from telco_churn.api.main import app

client: TestClient = TestClient(app)

@pytest.mark.integration
def test_predict() -> None:
    """
    Checks that a valid customer gets a prediction back.

    Returns
    ---
    None
    """
    customer: dict[str, str | int | float] = {
        'TenureMonths': 5,
        'MonthlyCharges': 70.5,
        'InternetService': 'Fiber optic',
        'Contract': 'Month-to-month',
        'PaymentMethod': 'Electronic check',
        'Partner': 'No',
        'Dependents': 'No',
        'PaperlessBilling': 'Yes',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No'
    }

    # json= turns the dictionary into JSON and sends it as the request body
    response: Response = client.post('/predict', json=customer)

    assert response.status_code == 200
    assert 0 <= response.json()['ChurnProbability'] <= 1
    assert isinstance(response.json()['ChurnPrediction'], bool)