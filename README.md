# 💬 너에게 해주고 싶은 말이 있어. 그리고 이 노래 한 번 들어봐!

### AI 기반 맞춤형 명언 & 음악 큐레이션 서비스

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange.svg)](https://scikit-learn.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-DL-red.svg)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-brightgreen.svg)](https://streamlit.io)

> 사용자의 현재 상황과 감정을 분석하여, 마음을 대변하거나 환기해 줄 수 있는 최적의 명언과 보완적인 음악을 AI가 추천합니다 ✨

---

## 📌 프로젝트 개요

사용자가 입력한 **현재의 상황이나 감정 텍스트**를 분석하여, **대주제(진로/인간관계/휴식/성장/도전)**를 분류하고, **7가지 미세 감정(기쁨/슬픔/분노/불안/평온/외로움/의지)**을 도출하여, 그에 맞는 **명언**과 **음악**을 큐레이션하는 AI 서비스입니다.

### 🎯 핵심 차별점
- 단순 키워드 매칭이 아닌 **ML + DL 앙상블** 기반 감성 분석
- 감정이 낮을 때(우울) → **위로형** 명언 + 잔잔한 음악
- 감정 에너지가 높을 때(의지) → **자극형** 명언 + 에너지 음악
- **Attention Map** 시각화로 AI의 판단 근거를 투명하게 제공

---

## 🔬 연구 가설

| 번호 | 가설 | 측정 지표 | 검증 방법 |
|------|------|----------|----------|
| **H1** | TF-IDF 키워드로 대주제 분류 가능 | accuracy, F1 | RF 교차검증 |
| **H2** | Attention 가중치가 감정 키워드에 집중 | attention score | Attention Map 시각화 |
| **H3** | DL이 ML보다 감성 의도 파악에 우수 | 페르소나 정확도 | 10명 교차검증 |
| **H4** | 감정 점수 기반 톤 매칭이 정성적으로 적합 | 사용자 만족도 | 페르소나 정성 평가 |
| **H5** | 앙상블이 단일 모델보다 추천 품질 향상 | 종합 정확도 | ML+DL 비교 |

---

## 🏗️ 시스템 아키텍처

```
📝 사용자 텍스트 입력
        ↓
┌─────────────────────────────────────┐
│  1단계: 텍스트 전처리                 │
│  • TF-IDF 벡터화 (500 features)      │
│  • 한국어 토크나이징 (unigram+bigram)  │
└─────────────────────────────────────┘
        ↓
┌──────────────┐    ┌──────────────┐
│ Pipeline A   │    │ Pipeline B   │
│ ML (40%)     │    │ DL (60%)     │
│ Random Forest│    │ Attention    │
│ → 대주제 분류 │    │ → 감정 분석   │
│ → SHAP 분석  │    │ → Attn Map   │
└──────┬───────┘    └──────┬───────┘
       └──────┬────────────┘
              ↓
┌─────────────────────────────────────┐
│  2단계: 앙상블 추천 엔진              │
│  • 대주제 가중합 (ML 40% + DL 60%)   │
│  • 7가지 미세 감정 점수 도출           │
│  • 지배 감정 → 톤 결정               │
│    (슬픔/불안 → 위로, 의지 → 자극)     │
└─────────────────────────────────────┘
        ↓
┌─────────────────────────────────────┐
│  3단계: 콘텐츠 매칭                   │
│  • 대주제 + 톤 → 명언 필터링          │
│  • 감정 → 음악 분위기 매핑            │
│    (Valence/Energy 기반 정렬)         │
│  • Top-3 명언 + Top-3 음악 추천       │
└─────────────────────────────────────┘
        ↓
📊 결과 출력 (명언 카드 + 음악 + 감정 차트 + Attention Map)
```

---

## 🔬 기술적 상세

### Pipeline A: ML (Scikit-learn)

| 항목 | 설정 |
|------|------|
| 전처리 | TF-IDF (500 features, unigram + bigram) |
| 알고리즘 | Random Forest (100 trees, max_depth=10) |
| 보조 | KNN (K=5, distance weighted) |
| 해석 | TF-IDF 가중치 × Feature Importance (SHAP 대용) |
| 출력 | 5개 대주제 확률 분포 + 핵심 키워드 기여도 |

### Pipeline B: DL (Attention Classifier)

| 항목 | 설정 |
|------|------|
| 입력 | TF-IDF Vector (500 dim) |
| 아키텍처 | Self-Attention + Hidden(64) + Softmax |
| 학습 | Mini-batch SGD, 500 epochs, lr=0.05 (decay 0.7/100ep) |
| 감정 분석 | 키워드 기반 7가지 미세 감정 점수 도출 |
| 해석 | Attention Map (단어별 중요도 시각화) |
| PyTorch 버전 | Transformer 2-layer, Embed 128, 4-head Attention |

### 7가지 미세 감정

```
기쁨 😊  슬픔 😢  분노 😠  불안 😰  평온 😌  외로움 🥺  의지 💪
```

---

## 📊 성능 비교

### 정량적 성능

| 모델 | CV Accuracy | Test F1 | 페르소나 정확도 |
|------|-------------|---------|---------------|
| KNN (K=5) | 0.3127 | 0.2165 | - |
| Random Forest | 0.2545 | 0.0909 | - |
| **DL Attention** | **1.0000** | **1.0000** | **40.0% (4/10)** |

### ML Feature Importance (Top 8)

| 키워드 | 중요도 | 역할 |
|--------|--------|------|
| 어서 | 0.0304 | 감정 연결어 |
| 싶어 | 0.0297 | 욕구 표현 |
| 너무 | 0.0286 | 강도 수식어 |
| 아무 | 0.0161 | 부정/무기력 |
| 해야 | 0.0145 | 의무 표현 |

### 정성적 분석
- **ML 강점**: 명확한 키워드("취업", "이별")가 있을 때 대주제 분류 정확
- **DL 강점**: 문맥적 의도 파악, 모호한 표현에서도 감정 추론
- **앙상블 효과**: ML의 키워드 필터링 + DL의 감성 분석 보완

---

## 📁 파일 구조

```
📦 프로젝트 루트
├── 📄 README.md                  ← 프로젝트 소개 (본 문서)
├── 📄 technical_doc.md           ← 기술 문서 (아키텍처/학습/성능)
├── 📄 requirements.txt           ← 필요 패키지
├── 📄 packages.txt               ← 시스템 패키지
│
├── 🧠 ml_pipeline.py             ← ML 파이프라인 (TF-IDF + RF + KNN)
├── 🧠 dl_pipeline.py             ← DL 파이프라인 (Attention Classifier)
├── 🧠 ensemble.py                ← 앙상블 추천 엔진 (ML + DL)
├── 🖥️ streamlit_app.py           ← Streamlit 웹 데모
│
├── 📊 quotes_db.csv              ← 명언 DB (49개, 5주제, 감정태그)
├── 🎵 music_db.csv               ← 음악 메타데이터 (30곡, Valence/Energy)
├── 📝 emotion_sentences.csv      ← 학습 문장 (51개, 감정 라벨링)
└── 🧪 persona_test.csv           ← 테스트 페르소나 (10명)
```

---

## 🚀 실행 방법

### 1. 설치
```bash
git clone https://github.com/your-repo/quote-music-curation.git
cd quote-music-curation
pip install -r requirements.txt
```

### 2. 모델 학습 & 검증
```bash
# ML 파이프라인 (TF-IDF + Random Forest)
python ml_pipeline.py

# DL 파이프라인 (Attention Classifier)
python dl_pipeline.py

# 앙상블 + 페르소나 교차검증
python ensemble.py
```

### 3. 웹 데모 실행
```bash
streamlit run streamlit_app.py
```

---

## 📋 추천 로직 상세

### 톤 결정 규칙
| 지배 감정 | 추천 톤 | 명언 스타일 | 음악 분위기 |
|----------|---------|-----------|-----------|
| 슬픔/외로움/불안 | **위로** | 공감, 격려 | 잔잔한, 감성적 |
| 의지/기쁨 | **자극** | 동기부여, 도전 | 밝은, 따뜻한 |
| 평온/성찰 | **성찰** | 지혜, 깨달음 | 감성적, 잔잔한 |

### 음악 매칭 전략
| 지배 감정 | 음악 Mood | Valence 정렬 |
|----------|----------|-------------|
| 슬픔 | 잔잔한 | 낮은 순 (공감) |
| 외로움 | 감성적 | 낮은 순 (공감) |
| 의지 | 따뜻한 | 높은 순 (에너지) |
| 기쁨 | 밝은 | 높은 순 (축하) |
| 분노 | 강렬한 | 높은 순 (발산) |

---

## 👨‍💻 기술 스택

| 구분 | 기술 |
|------|------|
| Language | Python 3.8+ |
| ML | Scikit-learn (TF-IDF, RF, KNN) |
| DL | PyTorch (Attention Classifier) |
| XAI | SHAP (Feature Importance) + Attention Map |
| Web | Streamlit |
| Data | Pandas, NumPy |
