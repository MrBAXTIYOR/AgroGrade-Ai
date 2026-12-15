export interface ClassPrediction {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface PredictionResponse {
  success: boolean;
  filename: string;
  prediction: {
    fruit: ClassPrediction;
    quality: ClassPrediction;
  };
  device: string;
  review: {
    required: boolean;
    fruit_review_required: boolean;
    quality_review_required: boolean;
    reasons: string[];
  };
}
