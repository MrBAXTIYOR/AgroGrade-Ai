import type { PredictionResponse } from "../types/prediction";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8010"
).replace(/\/$/, "");

export async function predictImage(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/api/v1/predict`, {
    method: "POST",
    body: formData,
  });

  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail =
      body?.detail ||
      (typeof body?.message === "string" ? body.message : null);
    throw new Error(detail || "Unable to analyze the image.");
  }
  return body as PredictionResponse;
}
