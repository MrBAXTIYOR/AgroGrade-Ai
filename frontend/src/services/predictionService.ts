
import { Client, handle_file } from "@gradio/client";

import type {
  ClassPrediction,
  PredictionResponse,
} from "../types/prediction";

// ============================================================
// 1. HUGGING FACE CONFIGURATION
// ============================================================

const SPACE_ID = "baxtiyorjan3/AgrogradeAi";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

const ALLOWED_IMAGE_TYPES = [
  "image/jpeg",
  "image/png",
  "image/webp",
];

// ============================================================
// 2. GRADIO CLIENT CONNECTION
// ============================================================

type GradioClient = Awaited<
  ReturnType<typeof Client.connect>
>;

let clientPromise: Promise<GradioClient> | null = null;

function getClient(): Promise<GradioClient> {
  if (!clientPromise) {
    clientPromise = Client.connect(SPACE_ID).catch(
      (error: unknown) => {
        clientPromise = null;
        throw error;
      },
    );
  }

  return clientPromise;
}

// ============================================================
// 3. RESPONSE VALIDATION HELPERS
// ============================================================

function isRecord(
  value: unknown,
): value is Record<string, unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value)
  );
}

function isClassPrediction(
  value: unknown,
): value is ClassPrediction {
  if (!isRecord(value)) {
    return false;
  }

  if (
    typeof value.label !== "string" ||
    typeof value.confidence !== "number" ||
    !isRecord(value.probabilities)
  ) {
    return false;
  }

  return Object.values(value.probabilities).every(
    (probability) =>
      typeof probability === "number" &&
      Number.isFinite(probability),
  );
}

function isPredictionResponse(
  value: unknown,
): value is PredictionResponse {
  if (!isRecord(value)) {
    return false;
  }

  if (
    value.success !== true ||
    typeof value.filename !== "string" ||
    typeof value.device !== "string" ||
    !isRecord(value.prediction) ||
    !isRecord(value.review)
  ) {
    return false;
  }

  const prediction = value.prediction;
  const review = value.review;

  return (
    isClassPrediction(prediction.fruit) &&
    isClassPrediction(prediction.quality) &&
    typeof review.required === "boolean" &&
    typeof review.fruit_review_required === "boolean" &&
    typeof review.quality_review_required === "boolean" &&
    Array.isArray(review.reasons) &&
    review.reasons.every(
      (reason) => typeof reason === "string",
    )
  );
}

// ============================================================
// 4. IMAGE VALIDATION
// ============================================================

function validateImage(file: File): void {
  if (!file) {
    throw new Error("Please select an image.");
  }

  if (!ALLOWED_IMAGE_TYPES.includes(file.type)) {
    throw new Error(
      "Please upload a JPG, PNG, or WebP image.",
    );
  }

  if (file.size === 0) {
    throw new Error("The uploaded image is empty.");
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(
      "Image must not exceed 10 MB.",
    );
  }
}

// ============================================================
// 5. MAIN PREDICTION FUNCTION
// ============================================================

export async function predictImage(
  file: File,
): Promise<PredictionResponse> {

  // Validate uploaded image.
  validateImage(file);

  try {
    // Connect to Hugging Face Space.
    const client = await getClient();

    // Convert browser File to Gradio-compatible file.
    const image = handle_file(file);

    // Call Gradio /predict endpoint.
    const response = await client.predict("/predict", [
      image,
    ]);

    // Safely read API response.
    const data: unknown = response.data;

    if (!Array.isArray(data) || data.length === 0) {
      throw new Error(
        "AgroGrade AI returned an empty or invalid response.",
      );
    }

    // Get first prediction result.
    const output: unknown = data[0];

    // Validate response structure.
    if (!isPredictionResponse(output)) {
      throw new Error(
        "AgroGrade AI returned an unexpected response.",
      );
    }

    return output;

  } catch (error: unknown) {
    console.error("AgroGrade AI prediction error:", error);

    if (error instanceof Error) {
      throw error;
    }

    throw new Error(
      "Unable to connect to the AgroGrade AI server.",
    );
  }
}
