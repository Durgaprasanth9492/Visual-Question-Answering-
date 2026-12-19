
import streamlit as st
import torch
import time
import hashlib
from PIL import Image, ImageOps
from transformers import (
    VisionEncoderDecoderModel,
    ViTImageProcessor,
    AutoTokenizer,
    pipeline
)

st.set_page_config(
    page_title="VisionAssist AI",
    page_icon="👁️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #f1f5f9;
}
.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    width: 100%;
    font-weight: 600;
    padding: 10px;
}
[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_caption_model():
    name = "nlpconnect/vit-gpt2-image-captioning"

    model = VisionEncoderDecoderModel.from_pretrained(name)
    processor = ViTImageProcessor.from_pretrained(name)
    tokenizer = AutoTokenizer.from_pretrained(name)

    model.eval()
    return model, processor, tokenizer


@st.cache_resource
def load_qa_model():
    return pipeline(
        "question-answering",
        model="deepset/roberta-base-squad2",
        device=-1
    )


def generate_caption(image):
    model, processor, tokenizer = load_caption_model()

    pixels = processor(
        images=image,
        return_tensors="pt"
    ).pixel_values

    with torch.inference_mode():
        output = model.generate(
            pixels,
            max_new_tokens=32,
            num_beams=2
        )

    return tokenizer.decode(
        output[0],
        skip_special_tokens=True
    ).strip()


st.title("👁️ VisionAssist AI")
st.subheader("Intelligent Visual Question Answering")

st.write(
    "Upload an image, generate a description, "
    "and ask questions using natural language."
)

st.divider()

with st.sidebar:
    st.header("About the Project")

    st.write(
        "VisionAssist AI combines computer vision "
        "and natural language processing."
    )

    st.markdown("""
    **Technology Stack**
    - Vision Transformer (ViT)
    - GPT-2
    - RoBERTa
    - PyTorch
    - Hugging Face Transformers
    - Streamlit
    """)

    st.markdown(
        "[View GitHub Repository]"
        "(https://github.com/Durgaprasanth9492/"
        "Visual-Question-Answering-)"
    )

    st.info(
        "Answers are derived from the generated "
        "image caption. Details missing from the "
        "caption may not be answerable."
    )

    st.caption("Developed by Durga Prasanth Kampana")


left, right = st.columns(2)

with left:
    st.header("1. Upload Image")

    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded is not None:
        image_id = hashlib.sha256(
            uploaded.getvalue()
        ).hexdigest()

        if st.session_state.get("image_id") != image_id:
            st.session_state["image_id"] = image_id
            st.session_state.pop("caption", None)
            st.session_state.pop("result", None)

        image = ImageOps.exif_transpose(
            Image.open(uploaded)
        ).convert("RGB")

        image.thumbnail((1024, 1024))

        st.image(image, use_container_width=True)

        if st.button("Analyze Image"):
            try:
                with st.spinner("Analyzing image..."):
                    start = time.perf_counter()

                    st.session_state["caption"] = (
                        generate_caption(image)
                    )

                    st.session_state["caption_time"] = (
                        time.perf_counter() - start
                    )

                    st.session_state.pop("result", None)

            except Exception as error:
                st.error(f"Image analysis failed: {error}")

    else:
        st.session_state.pop("caption", None)
        st.session_state.pop("result", None)
        st.session_state.pop("image_id", None)
        st.info("Upload an image to get started.")


with right:
    st.header("2. Image Understanding")

    if "caption" in st.session_state:
        caption = st.session_state["caption"]

        st.success(caption)

        st.metric(
            "Image analysis time",
            f"{st.session_state['caption_time']:.2f} sec"
        )

        st.header("3. Ask a Question")

        st.caption(
            "Examples: What is in the image? "
            "What is the person doing?"
        )

        question = st.text_input(
            "Enter your question",
            placeholder="What objects are visible?"
        )

        if st.button("Get Answer"):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                try:
                    with st.spinner("Generating answer..."):
                        start = time.perf_counter()

                        qa = load_qa_model()

                        result = qa(
                            question=question,
                            context=caption,
                            handle_impossible_answer=True
                        )

                        st.session_state["result"] = {
                            "question": question,
                            "answer": result["answer"],
                            "score": result["score"],
                            "time": time.perf_counter() - start
                        }

                except Exception as error:
                    st.error(f"Question answering failed: {error}")

        if "result" in st.session_state:
            result = st.session_state["result"]

            st.subheader("AI Answer")
            st.caption(result["question"])

            if not result["answer"].strip():
                st.warning(
                    "The answer could not be found "
                    "in the generated image description."
                )
            else:
                st.success(result["answer"])

            c1, c2 = st.columns(2)

            c1.metric(
                "Model score",
                f"{result['score'] * 100:.1f}%"
            )

            c2.metric(
                "Response time",
                f"{result['time']:.2f} sec"
            )

            st.caption(
                "The model score is not a guarantee "
                "that the answer is correct."
            )

    else:
        st.info("Analyze an uploaded image first.")


st.divider()

st.markdown(
    "### How it works\n"
    "Image → ViT + GPT-2 → Image Caption "
    "→ RoBERTa → Answer"
)

st.caption(
    "VisionAssist AI | Computer Vision & NLP | "
    "Educational AI Project"
)

