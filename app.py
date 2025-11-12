import streamlit as st
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample
from sklearn.metrics.pairwise import cosine_similarity
import tempfile
import os

st.set_page_config(page_title="Сравнение голосов", layout="wide")
st.title("🎙️ Анализ сходства голосов")

# --- Функции ---
def load_audio(file, sr=16000):
    orig_sr, y = wavfile.read(file)
    y = y.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y / np.max(np.abs(y))
    if orig_sr != sr:
        num_samples = int(len(y) * sr / orig_sr)
        y = resample(y, num_samples)
    return y, sr

def extract_embedding(y):
    fft = np.fft.rfft(y)
    magnitude = np.abs(fft)
    return np.array([np.mean(magnitude), np.std(magnitude)])

def segment_audio(y, sr, seg_len=2.5):
    step = int(seg_len * sr)
    segments = []
    for start in range(0, len(y), step):
        end = min(len(y), start + step)
        seg = y[start:end]
        if len(seg) > 0.5 * sr:
            segments.append(seg)
    return segments

def analyze_audio_files(file1, file2):
    y1, sr1 = load_audio(file1)
    y2, sr2 = load_audio(file2)
    sr = min(sr1, sr2)

    segs1 = segment_audio(y1, sr)
    segs2 = segment_audio(y2, sr)

    emb1 = [extract_embedding(s) for s in segs1]
    emb2 = [extract_embedding(s) for s in segs2]

    sims = np.clip(cosine_similarity(emb1, emb2), -1, 1)
    perc = (sims + 1) / 2 * 100
    avg_similarity = float(np.mean(perc))

    return avg_similarity, perc, segs1, segs2, sr

# --- UI ---
col1, col2 = st.columns(2)
with col1:
    file1 = st.file_uploader("🎵 Загрузите первый аудиофайл (.wav)", type=["wav"])
with col2:
    file2 = st.file_uploader("🎶 Загрузите второй аудиофайл (.wav)", type=["wav"])

if file1 and file2:
    with st.spinner("⏳ Анализ аудиофайлов..."):
        avg_sim, matrix, segs1, segs2, sr = analyze_audio_files(file1, file2)

    st.markdown(f"### 🎯 Среднее сходство голосов: **{avg_sim:.2f}%**")

    # Показать таблицу сходства
    st.subheader("📊 Сходство сегмент-к-сегменту")
    seg_matrix = np.round(matrix, 1)
    st.dataframe(seg_matrix, use_container_width=True)

    # Временные WAV для прослушивания
    st.subheader("🔊 Прослушать сегменты")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Файл 1:**")
        for i, s in enumerate(segs1):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            wavfile.write(tmp.name, sr, np.int16(s / np.max(np.abs(s)) * 32767))
            st.audio(tmp.name, format="audio/wav")

    with c2:
        st.markdown("**Файл 2:**")
        for i, s in enumerate(segs2):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            wavfile.write(tmp.name, sr, np.int16(s / np.max(np.abs(s)) * 32767))
            st.audio(tmp.name, format="audio/wav")
else:
    st.info("👆 Пожалуйста, загрузите два WAV-файла для анализа.")

