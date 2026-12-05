from pydantic import BaseModel, Field

class CustomerData(BaseModel):
    TenureMonths : int = Field(serialization_alias='Tenure Months')
    MonthlyCharges : float = Field(serialization_alias='Monthly Charges')
    InternetService : str = Field(serialization_alias='Internet Service')
    Contract : str
    PaymentMethod : str = Field(serialization_alias='Payment Method')
    Partner : str
    Dependents : str
    PaperlessBilling : str = Field(serialization_alias='Paperless Billing')
    OnlineSecurity : str = Field(serialization_alias='Online Security')
    OnlineBackup : str = Field(serialization_alias='Online Backup')
    DeviceProtection : str = Field(serialization_alias='Device Protection')
    TechSupport : str = Field(serialization_alias='Tech Support')

class PredictionResponse(BaseModel):
    ChurnProbability : float
    ChurnPrediction : bool