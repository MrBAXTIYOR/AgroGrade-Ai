from pydantic import BaseModel


class ClassPrediction(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class Prediction(BaseModel):
    fruit: ClassPrediction
    quality: ClassPrediction


class Review(BaseModel):
    required: bool
    fruit_review_required: bool
    quality_review_required: bool
    reasons: list[str]


class PredictionResponse(BaseModel):
    success: bool = True
    filename: str
    prediction: Prediction
    device: str
    review: Review
