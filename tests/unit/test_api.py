from fastapi.testclient import TestClient
from httpx import Response

from telco_churn.api.main import app

client: TestClient = TestClient(app)

def test_health() -> None:
    """
    Checks that the health endpoint answers successfully.

    Returns
    ---
    None
    """
    response: Response = client.get('/health')
    assert response.status_code == 200