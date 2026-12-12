
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

MODEL_PATH = "/content/drive/MyDrive/PepperGuard_AI/best_model.keras"

CLASS_NAMES = [
    "PepperBell_Bacterial Spot",
    "PepperBell_Cercospora Leaf Spot",
    "PepperBell_Healthy",
    "PepperBell_Leaf Curl",
    "PepperBell_Nutrition Deficiency",
    "PepperBell_Powdery Mildew"
]

st.set_page_config(
    page_title="PepperGuard AI",
    page_icon="🌶️",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

st.title("🌶️ PepperGuard AI")
st.subheader("Yapay Zeka Destekli Biber Yaprağı Hastalık Tespiti")

st.write(
    "Biber yaprağınızın fotoğrafını yükleyin. "
    "Yapay zekamız hastalık analizi gerçekleştirsin."
)

uploaded_file = st.file_uploader(
    "Biber yaprağı fotoğrafı seçin",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Yüklenen Biber Yaprağı",
        use_container_width=True
    )

    if st.button("🔍 Hastalık Analizi Yap"):

        with st.spinner("Yapay zeka fotoğrafı analiz ediyor..."):

            resized = image.resize((224, 224))

            img_array = np.array(resized).astype("float32")

            img_array = (img_array / 127.5) - 1.0

            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(
                img_array,
                verbose=0
            )[0]

            predicted_index = np.argmax(predictions)

            predicted_class = CLASS_NAMES[predicted_index]

            confidence = float(predictions[predicted_index]) * 100

        st.divider()

        st.subheader("📊 Analiz Sonucu")

        st.success(f"Tahmin: {predicted_class}")

        st.metric(
            "Model Güveni",
            f"%{confidence:.2f}"
        )

        st.subheader("Tüm Sınıfların Tahmin Oranları")

        for name, score in zip(CLASS_NAMES, predictions):

            st.write(f"{name}: %{score * 100:.2f}")

            st.progress(float(score))

        if confidence < 60:
            st.warning(
                "Model yeterince emin değil. "
                "Daha net bir fotoğraf yüklemeyi deneyin."
            )

        st.caption(
            "PepperGuard AI - Yapay Zeka Destekli Tarımsal Analiz"
        )

st.divider()

st.caption("PepperGuard AI © 2026")
