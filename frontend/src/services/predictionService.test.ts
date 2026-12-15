import { afterEach, describe, expect, it, vi } from "vitest";
import { predictImage } from "./predictionService";
import { makePrediction } from "../test/fixtures";

describe("predictImage", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("posts the file as multipart FormData and parses the API response", async () => {
    const responseBody = makePrediction();
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => responseBody,
    });
    vi.stubGlobal("fetch", fetchMock);
    const file = new File(["image"], "fruit.jpg", { type: "image/jpeg" });

    await expect(predictImage(file)).resolves.toEqual(responseBody);
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8010/api/v1/predict",
      expect.objectContaining({ method: "POST" }),
    );
    const request = fetchMock.mock.calls[0][1] as RequestInit;
    expect(request.body).toBeInstanceOf(FormData);
    expect((request.body as FormData).get("file")).toEqual(file);
  });

  it("surfaces API errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: false,
      json: async () => ({ detail: "Invalid or corrupted image" }),
    }));
    await expect(
      predictImage(new File(["x"], "bad.jpg", { type: "image/jpeg" })),
    ).rejects.toThrow("Invalid or corrupted image");
  });

  it("preserves network errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("Network unavailable")));
    await expect(
      predictImage(new File(["x"], "fruit.jpg", { type: "image/jpeg" })),
    ).rejects.toThrow("Network unavailable");
  });
});
