from pydantic import BaseModel, Field
from typing import Literal

YesNo = Literal['Yes', 'No']
ServiceOption = Literal['Yes', 'No', 'No internet service']

class CustomerData(BaseModel):
    """
    The customer information the API needs to make a prediction.
 
    Parameters
    ---
    TenureMonths : int
        How many months the person has been a customer, 0 or more
    MonthlyCharges : float
        Amount billed per month, 0 or more
    InternetService : Literal['DSL', 'Fiber optic', 'No']
        Type of internet service
    Contract : Literal['Month-to-month', 'One year', 'Two year']
        Length of the contract
    PaymentMethod : Literal
        One of the four payment methods in the dataset
    Partner : YesNo
        Whether the customer has a partner
    Dependents : YesNo
        Whether the customer has dependents
    PaperlessBilling : YesNo
        Whether the bill is digital only
    OnlineSecurity : ServiceOption
        Whether the customer has online security
    OnlineBackup : ServiceOption
        Whether the customer has online backup
    DeviceProtection : ServiceOption
        Whether the customer has device protection
    TechSupport : ServiceOption
        Whether the customer has tech support
 
    Returns
    ---
    CustomerData
    """
    TenureMonths : int = Field(ge=0, serialization_alias='Tenure Months')
    MonthlyCharges : float = Field(ge=0, serialization_alias='Monthly Charges')
    InternetService : Literal['DSL', 'Fiber optic', 'No'] = Field(serialization_alias='Internet Service')
    Contract: Literal['Month-to-month', 'One year', 'Two year']
    PaymentMethod : Literal['Bank transfer (automatic)',
                            'Electronic check',
                            'Mailed check',
                            'Credit card (automatic)'] = Field(serialization_alias='Payment Method')
    Partner : YesNo
    Dependents : YesNo
    PaperlessBilling : YesNo = Field(serialization_alias='Paperless Billing')
    OnlineSecurity : ServiceOption = Field(serialization_alias='Online Security')
    OnlineBackup : ServiceOption = Field(serialization_alias='Online Backup')
    DeviceProtection : ServiceOption = Field(serialization_alias='Device Protection')
    TechSupport : ServiceOption = Field(serialization_alias='Tech Support')

class PredictionResponse(BaseModel):
    """
    The answer the API sends back for one customer.
 
    Parameters
    ---
    ChurnProbability : float
        Model score for cancelling, from 0 to 1
    ChurnPrediction : bool
        True if the customer is flagged as likely to cancel
 
    Returns
    ---
    PredictionResponse
    """
    ChurnProbability : float
    ChurnPrediction : bool