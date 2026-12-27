from fastapi import FastAPI
from telco_churn.api.schemas import CustomerData, PredictionResponse
from telco_churn.model.registry import load_champion
from telco_churn.model.predict import predict_churn

champion = load_champion()
app = FastAPI()

@app.get('/')
def read_root():
    return {'message': 'Hello, world!'}

@app.post('/predict', response_model = PredictionResponse)
def post_predict(customer : CustomerData):
    model = champion['model']
    threshold = champion['metadata']['threshold']

    prediction = predict_churn(
        model=model,
        customers=[customer.model_dump(by_alias=True)],
        threshold=threshold
    )
    return prediction[0]

@app.get('/health')
def read_health() -> dict[str, str]:
    """
    Tells whether the API is running.

    Returns
    ---
    dict[str, str]
    """
    return {'status': 'ok'}
