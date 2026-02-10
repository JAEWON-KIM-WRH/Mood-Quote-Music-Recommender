"""ML Pipeline: Rule+RF Hybrid Topic/Emotion Classification + Cosine Quote Matching"""
import pandas as pd, numpy as np, json, os, re, joblib, warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
warnings.filterwarnings('ignore')

TOPIC_RULES = {
    "진로":["취업","면접","직장","이직","시험","꿈","미래","합격","불합격","백수","스펙","자소서","승진","사업","회사","업무","출근","퇴사","월급","커리어","진로","전공","대학","공부","자격증","인턴","경력","채용"],
    "인간관계":["친구","가족","연인","이별","사랑","외롭","배신","상처","서운","소통","헤어","고백","결혼","부모","엄마","아빠","남편","아내","애인","짝사랑","우정","관계","사람","갈등","싸우","화해","용서","혼자","아무도","고독","쓸쓸","그리움","보고싶","외로"],
    "휴식":["지쳐","번아웃","쉬고","피곤","떠나","힐링","여행","스트레스","편안","무기력","폭발","도망","충전","지겹","벗어나","일상","카페","산책","자연","바다","허무","의미없","피로","녹초","아무것도","누워","지친","수고"],
    "성장":["성장","발전","배움","목표","노력","자신감","취미","운동","독서","뿌듯","변화","배우","경험","습관","꾸준","향상","성취"],
    "도전":["도전","용기","극복","포기","두려움","한계","이겨","일어서","해내","끝까지","무서워도","버티","맞서","넘어","돌파","반드시","해낼","달려","열심히"]
}
EMOTION_RULES = {
    "기쁨":["기뻐","행복","좋은","뿌듯","즐거","재밌","아름다","감사","고마","최고","합격","승진","성공","웃","설레","신나","좋아","멋져","대박"],
    "슬픔":["슬퍼","아파","우울","힘들","지쳐","서운","상처","눈물","울","이별","헤어","떠나","허무","허탈","쓸쓸","그립","초라","비참"],
    "분노":["화나","짜증","싸워","배신","폭발","억울","열받","미워","증오","때려치","빡치","분노","한심","어이없"],
    "불안":["불안","걱정","떨려","무서","두려","초조","고민","긴장","겁나","염려","모르겠","어쩌지"],
    "평온":["편안","평화","힐링","쉬고","자연","조용","고요","잔잔","여유","평온","느긋","차분","편해","안정","포근"],
    "외로움":["외롭","혼자","아무도","고독","쓸쓸","외로","홀로","텅빈","공허","허전","빈자리"],
    "의지":["해볼","이루","도전","극복","해내","일어","버텨","포기하지","열심히","반드시","꼭","결심","다짐","의지","노력","힘내","화이팅","달려","이겨","끝까지"]
}
EMOTIONS_7 = ["기쁨","슬픔","분노","불안","평온","외로움","의지"]
CONTEXT_BOOSTS = [
    (["떨어","불합격","탈락"],"슬픔",0.8),(["허무","허탈","의미없"],"슬픔",0.7),
    (["떠나고","벗어나고","도망"],"슬픔",0.3),(["지쳐","피곤","번아웃","녹초"],"슬픔",0.5),
    (["힘들","괴로","고통"],"슬픔",0.6),(["화가","화나"],"분노",0.5),
]

class MLPipeline:
    def __init__(self, data_dir="."):
        self.data_dir=data_dir; self.tfidf=TfidfVectorizer(analyzer=self._analyze,max_features=500)
        self.le_topic=LabelEncoder(); self.rf=None; self.knn=None
        self.quotes_df=None; self.music_df=None; self.quote_vectors=None

    def _analyze(self, text):
        text=re.sub(r'[^\w\s가-힣]',' ',text)
        tokens=[t for t in text.strip().split() if len(t)>=2]
        res=list(tokens)
        for t in tokens:
            if len(t)>=4:
                for i in range(len(t)-1): res.append(t[i:i+2])
        return res

    def load_data(self):
        self.sdf=pd.read_csv(os.path.join(self.data_dir,"emotion_sentences.csv"))
        self.quotes_df=pd.read_csv(os.path.join(self.data_dir,"quotes_db.csv"))
        self.music_df=pd.read_csv(os.path.join(self.data_dir,"music_db.csv"))
        self.texts=self.sdf['text'].tolist(); self.topics=self.sdf['topic'].tolist()
        self.labels=self.le_topic.fit_transform(self.topics)
        all_texts=self.texts+self.quotes_df['text'].tolist()
        if 'keywords' in self.quotes_df.columns: all_texts+=self.quotes_df['keywords'].fillna('').tolist()
        self.tfidf.fit(all_texts)
        self.X=self.tfidf.transform(self.texts).toarray().astype(np.float32)
        qt=(self.quotes_df['text']+' '+self.quotes_df.get('keywords',pd.Series(['']*len(self.quotes_df))).fillna('')).tolist()
        self.quote_vectors=self.tfidf.transform(qt).toarray().astype(np.float32)
        print(f"  📊 ML data: {len(self.texts)} sentences, {len(self.le_topic.classes_)} topics | Quotes: {len(self.quotes_df)} | Music: {len(self.music_df)}")

    def train(self):
        self.rf=RandomForestClassifier(100,max_depth=10,class_weight='balanced',random_state=42)
        self.knn=KNeighborsClassifier(5,weights='distance')
        rf_cv=cross_val_score(self.rf,self.X,self.labels,cv=min(5,len(self.X)//2),scoring='accuracy')
        knn_cv=cross_val_score(self.knn,self.X,self.labels,cv=min(5,len(self.X)//2),scoring='accuracy')
        self.rf.fit(self.X,self.labels); self.knn.fit(self.X,self.labels)
        print(f"  🔵 RF CV: {rf_cv.mean():.4f} | KNN CV: {knn_cv.mean():.4f}")
        return {"rf_cv":round(float(rf_cv.mean()),4),"knn_cv":round(float(knn_cv.mean()),4)}

    def evaluate(self):
        Xtr,Xte,ytr,yte=train_test_split(self.X,self.labels,test_size=0.2,random_state=42,stratify=self.labels)
        res={}
        for name,model in [("RF",RandomForestClassifier(100,max_depth=10,class_weight='balanced',random_state=42)),("KNN",KNeighborsClassifier(5,weights='distance'))]:
            model.fit(Xtr,ytr); pred=model.predict(Xte)
            res[name]={"accuracy":round(accuracy_score(yte,pred),4),"f1":round(f1_score(yte,pred,average='weighted'),4)}
            print(f"  {name}: Acc={res[name]['accuracy']}, F1={res[name]['f1']}")
        return res

    def classify_topic(self, text):
        rule_scores={}; matched_kw={}
        for topic,kws in TOPIC_RULES.items():
            score=0; matched=[]
            for kw in kws:
                if kw in text: score+=1; matched.append(kw)
            rule_scores[topic]=score; matched_kw[topic]=matched
        total_rule=sum(rule_scores.values())
        vec=self.tfidf.transform([text]).toarray().astype(np.float32)
        rf_probs=dict(zip(self.le_topic.classes_,self.rf.predict_proba(vec)[0]))
        if total_rule>0:
            rn={k:v/total_rule for k,v in rule_scores.items()}
            combined={t:rn.get(t,0)*0.7+rf_probs.get(t,0)*0.3 for t in rule_scores}
        else:
            combined=rf_probs
        ranking=sorted(combined.items(),key=lambda x:x[1],reverse=True)
        topic=ranking[0][0]
        names=self.tfidf.get_feature_names_out(); nz=np.where(vec[0]>0)[0]
        wimp={names[i]:round(float(vec[0][i]*self.rf.feature_importances_[i]),4) for i in nz}
        wimp=dict(sorted(wimp.items(),key=lambda x:x[1],reverse=True)[:8])
        return {"topic":topic,"topic_ranking":[(t,round(s,4)) for t,s in ranking[:3]],"matched_keywords":matched_kw.get(topic,[]),"word_importance":wimp,"method":"rule+RF" if total_rule>0 else "RF_only"}

    def analyze_emotion(self, text):
        scores={e:0.0 for e in EMOTIONS_7}; matched={e:[] for e in EMOTIONS_7}
        for emo,kws in EMOTION_RULES.items():
            for kw in kws:
                if kw in text: scores[emo]+=1.0; matched[emo].append(kw)
        for kws,emo,w in CONTEXT_BOOSTS:
            for kw in kws:
                if kw in text: scores[emo]+=w
        if sum(scores.values())==0:
            neg=["힘","어렵","안","못","없","싫","나쁜"]
            nc=sum(1 for w in neg if w in text)
            if nc>0: scores["슬픔"]=0.3+nc*0.1; scores["불안"]=0.2
            else: scores["평온"]=0.3; scores["기쁨"]=0.2
        total=sum(scores.values())
        scores={k:round(v/total,4) if total>0 else round(1/7,4) for k,v in scores.items()}
        dominant=max(scores,key=scores.get)
        return {"scores":scores,"dominant":dominant,"matched":{k:v for k,v in matched.items() if v}}

    def recommend_quotes(self, text, topic, emotion_result, top_k=3):
        dominant=emotion_result["dominant"]
        tone="위로" if dominant in ["슬픔","외로움","불안"] else ("자극" if dominant in ["의지","기쁨"] else "성찰")
        tm=self.quotes_df['topic']==topic; tn=self.quotes_df['tone']==tone
        if (tm&tn).sum()>=top_k: mask=tm&tn
        elif tm.sum()>=top_k: mask=tm
        elif tn.sum()>=top_k: mask=tn
        else: mask=pd.Series([True]*len(self.quotes_df))
        cands=self.quotes_df[mask]; cvecs=self.quote_vectors[mask.values]
        uv=self.tfidf.transform([text]).toarray().astype(np.float32)
        sims=cosine_similarity(uv,cvecs)[0]
        emo_map={"슬픔":["위로","이별","외로움"],"외로움":["외로움","위로","우정"],"분노":["용서","분노","극복"],"불안":["위로","희망","용기"],"기쁨":["사랑","즐거움","감사","희망"],"의지":["용기","극복","성장","희망"],"평온":["평온","자기돌봄","성찰"]}
        bonus=np.zeros(len(cands))
        for i,(_,r) in enumerate(cands.iterrows()):
            if r.get('emotion_tag','') in emo_map.get(dominant,[]): bonus[i]=0.3
        final=sims*0.6+bonus*0.4
        top_idx=final.argsort()[::-1][:top_k]
        results=[{**cands.iloc[i].to_dict(),"similarity":round(float(final[i]),4),"cosine_sim":round(float(sims[i]),4)} for i in top_idx]
        return results, tone

    def recommend_music(self, emotion_result, top_k=3):
        dominant=emotion_result["dominant"]
        tv,te={"기쁨":(0.8,0.7),"슬픔":(0.25,0.2),"분노":(0.5,0.8),"불안":(0.3,0.25),"평온":(0.4,0.25),"외로움":(0.3,0.3),"의지":(0.6,0.65)}.get(dominant,(0.4,0.4))
        mdf=self.music_df.copy()
        mdf['match_score']=1.0-(abs(mdf['valence']-tv)*0.5+abs(mdf['energy']-te)*0.5)
        mood_map={"기쁨":"밝은","슬픔":"잔잔한","분노":"강렬한","불안":"잔잔한","평온":"잔잔한","외로움":"감성적","의지":"따뜻한"}
        mdf['mood_bonus']=(mdf['mood']==mood_map.get(dominant,"감성적")).astype(float)*0.3
        mdf['final_score']=mdf['match_score']+mdf['mood_bonus']
        sdf=mdf.sort_values('final_score',ascending=False)
        results=[]; seen=set()
        for _,r in sdf.iterrows():
            if r['artist'] not in seen: results.append(r.to_dict()); seen.add(r['artist'])
            if len(results)>=top_k: break
        return results

    def get_feature_importance(self):
        names=self.tfidf.get_feature_names_out(); imp=self.rf.feature_importances_
        return dict(sorted(zip(names,imp),key=lambda x:x[1],reverse=True)[:15])

    def save(self, out="models"):
        os.makedirs(out,exist_ok=True)
        joblib.dump(self.rf,f"{out}/rf_model.pkl"); joblib.dump(self.knn,f"{out}/knn_model.pkl")
        joblib.dump(self.tfidf,f"{out}/tfidf.pkl"); joblib.dump(self.le_topic,f"{out}/le_topic.pkl")

if __name__=="__main__":
    print("="*60); print("  ML Pipeline (Rule+RF Hybrid)"); print("="*60)
    ml=MLPipeline("."); ml.load_data(); ml.train(); ml.evaluate(); ml.save()
    tests=["취업이 안 돼서 불안해","사랑하는 사람과 헤어졌어 마음이 아파","너무 지쳐서 쉬고 싶어",
           "더 나은 사람이 되고 싶어","무서워도 도전할 거야","외롭다 아무도 없는 것 같아",
           "시험에 떨어졌어 모든 게 허무해","승진했어 너무 행복해","회사 상사 때문에 화가 나",
           "여행 가고 싶다 현실에서 벗어나고 싶어"]
    print("\n--- 통합 테스트 ---")
    for t in tests:
        tr=ml.classify_topic(t); er=ml.analyze_emotion(t); qs,tone=ml.recommend_quotes(t,tr['topic'],er); ms=ml.recommend_music(er)
        print(f"\n📝 \"{t}\"")
        print(f"   주제:{tr['topic']}({tr['method']}) 감정:{er['dominant']}({er['scores'][er['dominant']]:.0%}) 톤:{tone}")
        print(f"   명언:\"{qs[0]['text'][:45]}...\" ({qs[0]['author']}) [sim={qs[0]['similarity']:.3f}]")
        print(f"   음악:{ms[0]['title']}-{ms[0]['artist']} (score={ms[0]['final_score']:.3f})")
