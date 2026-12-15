
import streamlit as st
from PIL import Image
from io import BytesIO

from backend.app.services.model_service import ModelService
from backend.app.services.preprocessing import preprocess_image


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AgroGrade AI",
    page_icon="🍎",
    layout="wide",
)

st.title("🍎 AgroGrade AI")
st.write(
    "AI-powered fruit classification and quality assessment."
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():
    service = ModelService()
    service.load()
    return service


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a fruit image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    if len(image_bytes) > 10 * 1024 * 1024:
        st.error("Image size must not exceed 10 MB.")

    else:
        try:
            image = Image.open(BytesIO(image_bytes))
            image_format = image.format

            if image_format not in ["JPEG", "PNG", "WEBP"]:
                st.error("Unsupported image format.")

            elif image.width * image.height > 40_000_000:
                st.error("Image dimensions are too large.")

            elif max(image.size) > 10_000:
                st.error("Maximum image dimension is 10,000 pixels.")

            else:
                st.image(
                    image,
                    caption="Uploaded fruit image",
                    use_container_width=True,
                )

                if st.button("Analyze image", type="primary"):

                    with st.spinner("Analyzing image..."):

                        tensor = preprocess_image(image_bytes)

                        model = load_model()

                        result = model.predict(tensor)

                    st.success("Analysis completed!")

                    # --------------------------------
                    # PREDICTION RESULTS
                    # --------------------------------

                    fruit = result["fruit"]
                    quality = result["quality"]

                    col1, col2 = st.columns(2)

                    with col1:
                        st.subheader("🍎 Fruit Classification")
                        st.metric(
                            "Predicted fruit",
                            fruit["label"].capitalize(),
                            f"{fruit['confidence']:.1%} confidence",
                        )

                    with col2:
                        st.subheader("⭐ Quality Assessment")
                        st.metric(
                            "Predicted quality",
                            quality["label"].capitalize(),
                            f"{quality['confidence']:.1%} confidence",
                        )

                    # --------------------------------
                    # CONFIDENCE REVIEW
                    # --------------------------------

                    if (
                        fruit["confidence"] < 0.60
                        or quality["confidence"] < 0.60
                    ):
                        st.warning(
                            "Low confidence detected. "
                            "Manual review is recommended."
                        )

                    st.caption(
                        "Model confidence scores are estimates, "
                        "not certified quality grades."
                    )

                    # --------------------------------
                    # PROBABILITY BREAKDOWN
                    # --------------------------------

                    st.divider()
                    st.subheader("Fruit probabilities")

                    for label, probability in fruit["probabilities"].items():
                        st.write(
                            f"**{label.capitalize()}** — {probability:.1%}")
                        st.progress(probability)

                    st.divider()
                    st.subheader("Quality probabilities")

                    for label, probability in quality["probabilities"].items():
                        st.write(
                            f"**{label.capitalize()}** — {probability:.1%}")
                        st.progress(probability)

        except Exception:
            st.error(
                "Unable to process this image. "
                "Please upload a valid fruit image."
            )
