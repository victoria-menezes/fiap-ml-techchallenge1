from pydantic import BaseModel, Field
from typing import Literal

class CustomerData(BaseModel):
    TenureMonths : int = Field(ge=0, serialization_alias='Tenure Months')
    MonthlyCharges : float = Field(ge=0, serialization_alias='Monthly Charges')
    InternetService : Literal['DSL', 'Fiber optic', 'No', 'no'] = Field(serialization_alias='Internet Service')
    Contract : str
    PaymentMethod : Literal['Bank transfer (automatic)',
                            'Eletronic check',
                            'Mailed check',
                            'Credit card (automatic)'] = Field(serialization_alias='Payment Method')
    Partner : Literal['Yes', 'No', 'yes', 'no']
    Dependents : Literal['Yes', 'No', 'yes', 'no']
    PaperlessBilling : Literal['Yes', 'No', 'yes', 'no'] = Field(serialization_alias='Paperless Billing')
    OnlineSecurity : Literal['Yes', 'No', 'yes', 'no', 'No internet service'] = Field(serialization_alias='Online Security')
    OnlineBackup : Literal['Yes', 'No', 'yes', 'no', 'No internet service'] = Field(serialization_alias='Online Backup')
    DeviceProtection : Literal['Yes', 'No', 'yes', 'no', 'No internet service'] = Field(serialization_alias='Device Protection')
    TechSupport : Literal['Yes', 'No', 'yes', 'no', 'No internet service'] = Field(serialization_alias='Tech Support')

class PredictionResponse(BaseModel):
    ChurnProbability : float
    ChurnPrediction : bool