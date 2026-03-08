import streamlit as st
import pickle
import nltk
from nltk import RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

nltk.download('stopwords', quiet=True)

def text_preprocess(text):
    tokenizer = RegexpTokenizer(r'\w+')
    stemmer = SnowballStemmer("spanish")
    tokens = tokenizer.tokenize(text)
    tokens = [word for word in tokens if word not in stopwords.words('spanish')]
    tokens = [stemmer.stem(word) for word in tokens]
    return ' '.join(tokens)

@st.cache_resource
def load_model():
    with open('modelo_ods.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()

st.set_page_config(page_title="Clasificador ODS", layout="centered")

st.markdown("<h2 style='text-align: center;'>Clasificador de Objetivos de Desarrollo Sostenible (ODS)</h2>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Ingrese un texto y el modelo predecira a cual ODS esta relacionado.</p>", unsafe_allow_html=True)
st.markdown("")

col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    texto = st.text_area("Texto a clasificar:", height=150, placeholder="Escriba o pegue un texto aqui...")
    clasificar = st.button("Clasificar")

with col_right:
    if clasificar and texto.strip():
        prediccion = model.predict([texto])[0]
        icon_path = f"S SDG Icons 2019 WEB/S-WEB-Goal-{prediccion:02d}.png"
        try:
            st.image(icon_path, width=200)
        except Exception:
            pass
    elif clasificar:
        st.warning("Por favor ingrese un texto.")
    else:
        st.markdown("<div style='height:150px; display:flex; align-items:center; justify-content:center; color:gray;'>El resultado aparecera aqui</div>", unsafe_allow_html=True)
