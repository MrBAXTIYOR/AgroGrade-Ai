
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Client, handle_file } from "@gradio/client";
import { predictImage } from "./predictionService";
import { makePrediction } from "../test/fixtures";

vi.mock("@gradio/client", () => ({
  Client: {
    connect: vi.fn(),
  },
  handle_file: vi.fn((file: File) => ({
    testFileName: file.name,
  })),
}));

const mockClient = {
  predict: vi.fn(),
};

beforeEach(() => {
  vi.clearAllMocks();

  vi.mocked(Client.connect).mockResolvedValue(
    mockClient as never,
  );

  mockClient.predict.mockResolvedValue({
    data: [makePrediction()],
  });
});

describe("predictImage", () => {
  it("sends an image to the Hugging Face Space", async () => {
    const file = new File(
      ["image"],
      "fruit.jpg",
      { type: "image/jpeg" },
    );

    const expected = makePrediction();

    mockClient.predict.mockResolvedValueOnce({
      data: [expected],
    });

    await expect(predictImage(file)).resolves.toEqual(expected);

    expect(Client.connect).toHaveBeenCalledWith(
      "baxtiyorjan3/AgrogradeAi",
    );

    expect(handle_file).toHaveBeenCalledWith(file);

    expect(mockClient.predict).toHaveBeenCalledWith(
      "/predict",
      [{ testFileName: "fruit.jpg" }],
    );
  });

  it("rejects unsupported image formats", async () => {
    const file = new File(
      ["text"],
      "image.gif",
      { type: "image/gif" },
    );

    await expect(predictImage(file)).rejects.toThrow(
      "Please upload a JPG, PNG, or WebP image.",
    );
  });

  it("rejects images larger than 10 MB", async () => {
    const file = new File(
      [new Uint8Array(10 * 1024 * 1024 + 1)],
      "large.jpg",
      { type: "image/jpeg" },
    );

    await expect(predictImage(file)).rejects.toThrow(
      "Image must not exceed 10 MB.",
    );
  });

  it("surfaces prediction errors", async () => {
    mockClient.predict.mockRejectedValueOnce(
      new Error("Prediction failed"),
    );

    const file = new File(
      ["image"],
      "fruit.jpg",
      { type: "image/jpeg" },
    );

    await expect(predictImage(file)).rejects.toThrow(
      "Prediction failed",
    );
  });
});
