
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from tensorflow import keras
from pathlib import Path


st.set_page_config(
    page_title="Digit Recognizer | Erum",
    page_icon="🧠",
    layout="centered"
)

# -------------------- DESIGN --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

.stApp {
    background: linear-gradient(145deg, #0b1020, #111a30, #17152e);
    color: #f1f5f9;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 900px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
}

header {
    background: transparent !important;
}

#MainMenu, footer {
    visibility: hidden;
}

.hero {
    text-align: center;
    padding: 25px 10px 30px;
}

.eyebrow {
    display: inline-block;
    color: #c4b5fd;
    background: rgba(139, 92, 246, 0.13);
    border: 1px solid rgba(167, 139, 250, 0.25);
    padding: 7px 16px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 700;
    margin: 18px 0 8px;
    background: linear-gradient(90deg, #ffffff, #c4b5fd, #93c5fd);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #aab6ce;
    font-size: 15px;
}

.author {
    color: #a78bfa;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
    margin-top: 18px;
}

.section-title {
    color: #e2e8f0;
    font-size: 19px;
    font-weight: 600;
    margin: 15px 0;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: #18223a;
    border: 1px solid #293651;
    border-radius: 14px;
    padding: 7px;
}

.stTabs [data-baseweb="tab"] {
    height: 45px;
    border-radius: 10px;
    color: #aab6ce;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: #7657d5 !important;
    color: white !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background: transparent;
}

div[data-testid="stFileUploader"] {
    background: #18223a;
    border: 1px dashed #59678a;
    border-radius: 15px;
    padding: 18px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #25244a, #29234f);
    border: 1px solid #51448c;
    border-radius: 18px;
    padding: 24px;
    text-align: center;
}

div[data-testid="stMetricLabel"] {
    color: #c4b5fd !important;
    font-size: 15px;
}

div[data-testid="stMetricValue"] {
    color: white !important;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 55px !important;
}

div[data-testid="stMetricDelta"] {
    justify-content: center;
}

div[data-testid="stAlert"] {
    border-radius: 13px;
}

div[data-testid="stImage"] img {
    border-radius: 12px;
}

.stCaption {
    color: #94a3b8;
}

hr {
    border-color: #293651;
}

div[data-testid="stHorizontalBlock"] {
    gap: 20px;
}

div[data-testid="stToolbar"] {
    visibility: hidden;
}
</style>

<div class="hero">
    <div class="eyebrow">MNIST · DEEP LEARNING</div>
    <h1>🧠 Digit Recognizer</h1>
    <p>Turn your handwritten digits into AI predictions.</p>
    <div class="author">DESIGNED & DEVELOPED BY ERUM</div>
</div>
""", unsafe_allow_html=True)

# -------------------- LOAD MODEL --------------------

@st.cache_resource
def load_model():

    # Rebuild the same CNN architecture
    model = keras.Sequential([
        keras.layers.Input(shape=(28, 28, 1)),

        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),

        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),

        keras.layers.Flatten(),
        keras.layers.Dropout(0.3),

        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(10, activation="softmax")
    ])

    # Load the trained weights
   # Find the weights file in the same folder as app.py
    model_path = Path(__file__).parent / "mnist_cnn.weights.h5"
    model.load_weights(str(model_path))

    return model


model = load_model()


# -------------------- PREPROCESSING --------------------

def prepare_digit(gray):
    gray = np.asarray(gray, dtype=np.float32)

    if gray.max() < 30:
        return None

    rows = np.where(gray.max(axis=1) > 30)[0]
    cols = np.where(gray.max(axis=0) > 30)[0]

    digit = gray[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    h, w = digit.shape
    scale = 20.0 / max(h, w)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    digit = np.array(
        Image.fromarray(digit.astype(np.uint8)).resize(
            (new_w, new_h), Image.LANCZOS
        ),
        dtype=np.float32
    )

    box = np.zeros((28, 28), dtype=np.float32)

    top = (28 - new_h) // 2
    left = (28 - new_w) // 2

    box[top:top + new_h, left:left + new_w] = digit

    total = box.sum()

    if total > 0:
        r, c = np.indices(box.shape)

        dy = int(round(14 - (r * box).sum() / total))
        dx = int(round(14 - (c * box).sum() / total))

        box = np.roll(np.roll(box, dy, axis=0), dx, axis=1)

    return (box / 255.0).reshape(1, 28, 28, 1)


# -------------------- INPUT --------------------

st.markdown('<div class="section-title">✍️ Try it yourself</div>',
            unsafe_allow_html=True)

tab_draw, tab_upload = st.tabs(["✏️ Draw a digit", "📤 Upload an image"])

gray = None

with tab_draw:
    st.write("Draw a digit from 0 to 9 in the box below.")

    canvas = st_canvas(
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key="canvas",
    )

    st.caption("Draw clearly in the centre. Use the trash icon to clear.")

    if canvas.image_data is not None:
        gray = np.array(canvas.image_data)[:, :, 0]

with tab_upload:
    st.write("Upload an image containing one handwritten digit.")

    file = st.file_uploader(
        "Choose a PNG or JPG image",
        type=["png", "jpg", "jpeg"]
    )

    if file is not None:
        img = np.array(
            Image.open(file).convert("L"),
            dtype=np.float32
        )

        if img.mean() > 127:
            img = 255 - img

        gray = img
        st.image(file, caption="Uploaded image", width=200)


# -------------------- PREDICTION --------------------

x = prepare_digit(gray) if gray is not None else None

if x is None:
    st.info("✍️ Your prediction will appear here once you draw or upload a digit.")

else:
    probs = model.predict(x, verbose=0)[0]
    digit = int(probs.argmax())

    st.markdown("---")
    st.markdown('<div class="section-title">✨ Prediction Result</div>',
                unsafe_allow_html=True)

    left, right = st.columns([1, 2], vertical_alignment="center")

    with left:
        st.image(
            x.reshape(28, 28),
            caption="CNN input · 28 × 28",
            width=150,
            clamp=True
        )

    with right:
        st.metric(
            "PREDICTED DIGIT",
            digit,
            f"{probs.max():.1%} confidence"
        )

    st.markdown('<div class="section-title">📊 Prediction Probabilities</div>',
                unsafe_allow_html=True)

    st.bar_chart({
        "Probability": {
            str(i): float(p)
            for i, p in enumerate(probs)
        }
    })

# -------------------- FOOTER --------------------

st.markdown("""
<hr>
<div style="text-align:center; padding:15px 0 0;">
    <p style="color:#94a3b8; font-size:12px;">
        Built with Python · TensorFlow · Streamlit
    </p>
    <p style="color:#a78bfa; font-size:13px; font-weight:600;">
        © 2026 Erum
    </p>
</div>
""", unsafe_allow_html=True)
