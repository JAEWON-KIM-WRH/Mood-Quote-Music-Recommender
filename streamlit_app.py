"""Streamlit Web Demo - 명언 & 음악 큐레이션 AI"""
import streamlit as st
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ml_pipeline import MLPipeline
from dl_pipeline import DLPipeline
from ensemble import Ensemble

st.set_page_config(page_title="명언&음악 큐레이션", page_icon="💬", layout="wide")


@st.cache_resource
def load_models():
    ml = MLPipeline(".")
    ml.load_data()
    ml.train()
    dl = DLPipeline(".")
    t, l = dl.load_data()
    dl.create_model()
    dl.train(t, l, 300)
    return Ensemble(ml, dl)


ens = load_models()

st.title("💬 너에게 해주고 싶은 말이 있어")
st.caption("AI 기반 맞춤형 명언 & 음악 큐레이션 서비스")

text = st.text_area(
    "지금 기분이나 상황을 자유롭게 적어주세요:",
    placeholder="예: 취업이 안 돼서 너무 불안해...",
    height=100,
)

if st.button("🔍 분석하기", type="primary") and text.strip():
    with st.spinner("AI가 당신의 마음을 읽고 있어요..."):
        r = ens.recommend(text)

    st.divider()

    # 분석 결과 요약
    c1, c2, c3 = st.columns(3)
    c1.metric("대주제", r["topic"])
    c2.metric("지배 감정", r["dominant_emotion"])
    c3.metric("추천 톤", r["tone"])

    # 감정 분석
    st.subheader("📊 7가지 감정 분석")
    cols = st.columns(7)
    for i, (e, v) in enumerate(r["emotion_scores"].items()):
        cols[i].metric(e, f"{v:.0%}")

    # 추천 명언
    st.subheader("💬 너에게 해주고 싶은 말")
    for q in r["quotes"]:
        st.info(f'"{q["text"]}" — {q["author"]}')
        if "similarity" in q:
            st.caption(
                f"유사도: {q['similarity']:.3f} | 감정태그: {q.get('emotion_tag','')} | 톤: {q.get('tone','')}"
            )

    # 추천 음악
    st.subheader("🎵 이 노래 한 번 들어봐")
    for m in r["music"]:
        st.success(
            f"🎵 {m['title']} - {m['artist']} ({m['genre']}) | "
            f"Valence: {m['valence']:.0%} Energy: {m['energy']:.0%}"
        )

    # AI 분석 근거
    st.subheader("🔍 AI 분석 근거")
    st.write(r["ml_explanation"])
    st.write(r["dl_explanation"])
    st.write(r["emotion_explanation"])

    if r.get("dl_attention"):
        st.caption("**Attention Map (DL 주목 키워드)**")
        for word, score in r["dl_attention"][:5]:
            st.progress(min(float(score), 1.0), text=f"{word}: {score:.0%}")
