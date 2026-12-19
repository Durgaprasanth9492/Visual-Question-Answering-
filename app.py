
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

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="VisionAssist AI",
    page_icon="👁️",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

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

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD IMAGE CAPTIONING MODEL
# --------------------------------------------------

@st.cache_resource
def load_caption_model():

    name = "nlpconnect/vit-gpt2-image-captioning"

    model = VisionEncoderDecoderModel.from_pretrained(name)
    processor = ViTImageProcessor.from_pretrained(name)
    tokenizer = AutoTokenizer.from_pretrained(name)

    model.eval()

    return model, processor, tokenizer


# --------------------------------------------------
# LOAD QUESTION ANSWERING MODEL
# --------------------------------------------------

@st.cache_resource
def load_qa_model():

    return pipeline(
        "question-answering",
        model="deepset/roberta-base-squad2",
        device=-1
    )


# --------------------------------------------------
# IMPROVED IMAGE CAPTION GENERATION
# --------------------------------------------------

def generate_caption(image):

    model, processor, tokenizer = load_caption_model()

    pixels = processor(
        images=image,
        return_tensors="pt"
    ).pixel_values

    with torch.inference_mode():

        output = model.generate(
            pixels,
            max_new_tokens=48,
            num_beams=5,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
            early_stopping=True,
            do_sample=False
        )

    caption = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    ).strip()

    if not caption:
        raise ValueError("The model generated an empty caption.")

    caption = caption[0].upper() + caption[1:]

    if caption[-1] not in ".!?":
        caption += "."

    return caption


# --------------------------------------------------
# IMPROVED QUESTION ANSWERING
# --------------------------------------------------

def generate_answer(question, caption):

    qa = load_qa_model()

    question = " ".join(question.split())

    if not question.endswith("?"):
        question += "?"

    with torch.inference_mode():

        result = qa(
            question=question,
            context=caption,
            handle_impossible_answer=True,
            max_answer_len=20,
            top_k=1
        )

    return {
        "answer": result["answer"].strip(),
        "score": float(result["score"])
    }


# --------------------------------------------------
# MODEL SCORE INTERPRETATION
# --------------------------------------------------

def score_message(score):

    if score >= 0.75:
        return "High model score"

    elif score >= 0.50:
        return "Moderate model score"

    else:
        return "Low model score — verify the answer"


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("👁️ VisionAssist AI")

st.subheader("Intelligent Visual Question Answering")

st.write(
    "Upload an image, generate an intelligent description, "
    "and ask questions using natural language."
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("About the Project")

    st.write(
        "VisionAssist AI combines computer vision "
        "and natural language processing to understand "
        "images and answer questions."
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

    st.divider()

    st.markdown("""
    **Application Features**

    - Automatic image captioning
    - Natural language question answering
    - Model score visualization
    - Response time measurement
    - Uncertainty detection
    """)

    st.divider()

    st.markdown(
        "[View GitHub Repository]"
        "(https://github.com/Durgaprasanth9492/"
        "Visual-Question-Answering-)"
    )

    st.info(
        "Answers are derived from the generated image "
        "caption. Details missing from the caption "
        "may not be answerable."
    )

    st.caption("Developed by Durga Prasanth Kampana")


# --------------------------------------------------
# MAIN APPLICATION LAYOUT
# --------------------------------------------------

left, right = st.columns(2)


# --------------------------------------------------
# IMAGE UPLOAD AND ANALYSIS
# --------------------------------------------------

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
            st.session_state.pop("caption_time", None)
            st.session_state.pop("result", None)

        try:

            image = ImageOps.exif_transpose(
                Image.open(uploaded)
            ).convert("RGB")

            image.thumbnail((1024, 1024))

            st.image(
                image,
                use_container_width=True
            )

            if st.button("Analyze Image"):

                st.session_state.pop("caption", None)
                st.session_state.pop("caption_time", None)
                st.session_state.pop("result", None)

                try:

                    with st.spinner(
                        "Analyzing image using Vision Transformer..."
                    ):

                        start = time.perf_counter()

                        caption = generate_caption(image)

                        st.session_state["caption"] = caption

                        st.session_state["caption_time"] = (
                            time.perf_counter() - start
                        )

                except Exception as error:

                    st.error(
                        f"Image analysis failed: {error}"
                    )

        except Exception:

            st.session_state.pop("caption", None)
            st.session_state.pop("caption_time", None)
            st.session_state.pop("result", None)

            st.error(
                "Unable to open this image. "
                "Please upload a valid JPG or PNG file."
            )

    else:

        st.session_state.pop("caption", None)
        st.session_state.pop("caption_time", None)
        st.session_state.pop("result", None)
        st.session_state.pop("image_id", None)

        st.info("Upload an image to get started.")


# --------------------------------------------------
# IMAGE UNDERSTANDING AND QUESTION ANSWERING
# --------------------------------------------------

with right:

    st.header("2. Image Understanding")

    if "caption" in st.session_state:

        caption = st.session_state["caption"]

        st.success(caption)

        st.metric(
            "Image analysis time",
            f"{st.session_state['caption_time']:.2f} sec"
        )

        st.divider()

        st.header("3. Ask a Question")

        st.caption(
            "Ask questions about objects, colors, "
            "people, animals, locations or activities."
        )

        with st.expander("Example Questions"):

            st.markdown("""
            - What is in the image?
            - What animal is shown?
            - What color is the object?
            - Where is the object located?
            - What is the person doing?
            """)

        question = st.text_input(
            "Enter your question",
            placeholder="What objects are visible?",
            max_chars=250
        )

        normalized_question = " ".join(question.split())

        previous_result = st.session_state.get("result")

        if previous_result is not None:

            if previous_result["question"] != normalized_question:

                st.session_state.pop("result", None)

        if st.button("Get Answer"):

            st.session_state.pop("result", None)

            if not normalized_question:

                st.warning("Please enter a question.")

            else:

                try:

                    with st.spinner(
                        "Generating answer using RoBERTa..."
                    ):

                        start = time.perf_counter()

                        result = generate_answer(
                            normalized_question,
                            caption
                        )

                        st.session_state["result"] = {
                            "question": normalized_question,
                            "answer": result["answer"],
                            "score": result["score"],
                            "time": time.perf_counter() - start
                        }

                except Exception as error:

                    st.error(
                        f"Question answering failed: {error}"
                    )

        # ------------------------------------------
        # DISPLAY RESULTS
        # ------------------------------------------

        if "result" in st.session_state:

            result = st.session_state["result"]

            answer = result["answer"]

            score = result["score"]

            st.divider()

            st.subheader("AI Answer")

            st.caption(
                f"Question: {result['question']}"
            )

            if not answer:

                st.warning(
                    "The answer could not be found "
                    "in the generated image description."
                )

            elif score < 0.50:

                st.warning(answer)

                st.caption(
                    "The model is uncertain about this answer."
                )

            else:

                st.success(answer)

            # --------------------------------------
            # PERFORMANCE METRICS
            # --------------------------------------

            c1, c2 = st.columns(2)

            c1.metric(
                "Model score",
                f"{score * 100:.1f}%"
            )

            c2.metric(
                "Response time",
                f"{result['time']:.2f} sec"
            )

            # --------------------------------------
            # MODEL SCORE VISUALIZATION
            # --------------------------------------

            st.progress(
                min(max(score, 0.0), 1.0)
            )

            if not answer:

                st.info(
                    "The score refers to the model's "
                    "no-answer prediction."
                )

            elif score >= 0.75:

                st.success(score_message(score))

            elif score >= 0.50:

                st.info(score_message(score))

            else:

                st.warning(score_message(score))

            st.caption(
                "The displayed score is the RoBERTa model's "
                "prediction score, not verified answer accuracy. "
                "Even high-scoring answers can be incorrect."
            )

    else:

        st.info(
            "Analyze an uploaded image first."
        )


# --------------------------------------------------
# ARCHITECTURE EXPLANATION
# --------------------------------------------------

st.divider()

st.markdown("### How It Works")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.markdown("**1. Image Input**")

    st.caption(
        "Upload an image for visual analysis."
    )

with col2:

    st.markdown("**2. ViT + GPT-2**")

    st.caption(
        "Extract visual features and generate a caption."
    )

with col3:

    st.markdown("**3. RoBERTa**")

    st.caption(
        "Understand the question and extract an answer."
    )

with col4:

    st.markdown("**4. AI Answer**")

    st.caption(
        "Display the answer, model score and response time."
    )

st.divider()

st.caption(
    "VisionAssist AI | Computer Vision & NLP | "
    "Educational AI Project"
)
