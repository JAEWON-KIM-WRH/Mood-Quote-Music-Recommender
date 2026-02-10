"""Ensemble: ML(Rule+RF) + DL(Attention) Combined Recommendation Engine"""
import json, os, sys, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ml_pipeline import MLPipeline
from dl_pipeline import DLPipeline

class Ensemble:
    def __init__(self, ml, dl, ml_w=0.4, dl_w=0.6):
        self.ml = ml; self.dl = dl; self.ml_w = ml_w; self.dl_w = dl_w

    def recommend(self, text):
        ml_r = self.ml.classify_topic(text)
        dl_r = self.dl.predict(text)
        emo_r = self.ml.analyze_emotion(text)

        # 앙상블 주제 결합
        ml_dict = dict(ml_r['topic_ranking'])
        dl_dict = dict(dl_r['topic_ranking'])
        topics = set(list(ml_dict.keys()) + list(dl_dict.keys()))
        combined = sorted(
            [(t, self.ml_w * ml_dict.get(t, 0) + self.dl_w * dl_dict.get(t, 0)) for t in topics],
            key=lambda x: x[1], reverse=True
        )
        topic = combined[0][0]

        # 명언 + 음악 추천 (ML의 개선된 코사인 유사도 로직 사용)
        quotes, tone = self.ml.recommend_quotes(text, topic, emo_r)
        music = self.ml.recommend_music(emo_r)

        return {
            "topic": topic,
            "topic_ranking": combined[:3],
            "ml_topic": ml_r['topic'],
            "dl_topic": dl_r['topic'],
            "emotion_scores": emo_r['scores'],
            "dominant_emotion": emo_r['dominant'],
            "emotion_matched": emo_r.get('matched', {}),
            "tone": tone,
            "quotes": quotes,
            "music": music,
            "ml_keywords": ml_r['matched_keywords'],
            "dl_attention": dl_r['highlighted'][:5],
            "ml_word_importance": ml_r['word_importance'],
            "ml_explanation": f"ML이 [{', '.join(ml_r['matched_keywords'][:3])}]에 주목 → '{ml_r['topic']}' ({ml_r['method']})",
            "dl_explanation": f"DL Attention이 [{dl_r['highlighted'][0][0] if dl_r['highlighted'] else ''}]에 집중 → '{dl_r['topic']}'",
            "emotion_explanation": f"감정: {emo_r['dominant']}({emo_r['scores'][emo_r['dominant']]:.0%}) → {tone}형 콘텐츠 매칭"
        }


if __name__ == "__main__":
    ml = MLPipeline("."); ml.load_data(); ml.train()
    dl = DLPipeline("."); t, l = dl.load_data(); dl.create_model(); dl.train(t, l, 300)
    ens = Ensemble(ml, dl)

    personas = pd.read_csv("persona_test.csv").to_dict("records")
    print("=" * 60)
    print("  Persona Cross-Validation")
    print("=" * 60)

    ml_ok = dl_ok = 0
    for p in personas:
        r = ens.recommend(p['text'])
        mc = r['ml_topic'] == p['expected_topic']
        dc = r['dl_topic'] == p['expected_topic']
        if mc: ml_ok += 1
        if dc: dl_ok += 1
        print(f"\n  {p['name']}: expect={p['expected_topic']}")
        print(f"    ML={r['ml_topic']}{'✅' if mc else '❌'} DL={r['dl_topic']}{'✅' if dc else '❌'} Ens={r['topic']}")
        print(f"    감정: {r['dominant_emotion']}({r['emotion_scores'][r['dominant_emotion']]:.0%}) 톤: {r['tone']}")
        print(f"    명언: \"{r['quotes'][0]['text'][:45]}...\" ({r['quotes'][0]['author']})")
        print(f"    음악: {r['music'][0]['title']} - {r['music'][0]['artist']}")

    n = len(personas)
    print(f"\n  ML: {ml_ok}/{n} ({ml_ok/n:.1%}) | DL: {dl_ok}/{n} ({dl_ok/n:.1%})")
    json.dump({"ml_persona_acc": round(ml_ok/n, 4), "dl_persona_acc": round(dl_ok/n, 4)},
              open("models/comparison.json", "w"), ensure_ascii=False, indent=2)
