"""DL Pipeline: TF-IDF + Attention Classifier"""
import numpy as np, pandas as pd, json, os, re, joblib, warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, classification_report
warnings.filterwarnings('ignore'); np.random.seed(42)

def softmax(x,axis=-1):
    e=np.exp(x-np.max(x,axis=axis,keepdims=True)); return e/(e.sum(axis=axis,keepdims=True)+1e-10)

class AttentionClassifier:
    def __init__(self,input_dim,hidden_dim=64,num_classes=5):
        self.input_dim,self.hidden_dim,self.num_classes=input_dim,hidden_dim,num_classes
        s1,s2=np.sqrt(2.0/input_dim),np.sqrt(2.0/hidden_dim)
        self.W_attn=np.random.randn(input_dim,hidden_dim)*s1; self.v_attn=np.random.randn(hidden_dim)*s1
        self.W1=np.random.randn(input_dim,hidden_dim)*s1; self.b1=np.zeros(hidden_dim)
        self.W2=np.random.randn(hidden_dim,num_classes)*s2; self.b2=np.zeros(num_classes)
    def forward(self,X):
        h=np.tanh(X@self.W1+self.b1); return h@self.W2+self.b2, softmax(h@self.W2+self.b2,axis=-1), h
    def word_attention(self,vec,names):
        nz=np.where(vec>0)[0]; wa={}
        for i in nz: wa[names[i]]=float(vec[i]*abs(np.tanh(vec[i]*self.W_attn[i]).mean()))
        if wa:
            mx=max(wa.values())
            if mx>0: wa={k:round(v/mx,4) for k,v in wa.items()}
        return dict(sorted(wa.items(),key=lambda x:x[1],reverse=True))

class DLPipeline:
    def __init__(self,data_dir="."):
        self.data_dir=data_dir; self.tfidf=TfidfVectorizer(analyzer=self._analyze,max_features=500)
        self.model=None; self.topics=[]; self.quotes_df=None; self.music_df=None
    def _analyze(self,text):
        text=re.sub(r'[^\w\s가-힣]',' ',text); tokens=[t for t in text.strip().split() if len(t)>=2]
        res=list(tokens)
        for t in tokens:
            if len(t)>=4:
                for i in range(len(t)-1): res.append(t[i:i+2])
        return res
    def load_data(self):
        self.sdf=pd.read_csv(os.path.join(self.data_dir,"emotion_sentences.csv"))
        self.quotes_df=pd.read_csv(os.path.join(self.data_dir,"quotes_db.csv"))
        self.music_df=pd.read_csv(os.path.join(self.data_dir,"music_db.csv"))
        self.topics=sorted(self.sdf['topic'].unique().tolist())
        self.topic_to_idx={t:i for i,t in enumerate(self.topics)}
        self.idx_to_topic={i:t for t,i in self.topic_to_idx.items()}
        texts=self.sdf['text'].tolist(); labels=[self.topic_to_idx[t] for t in self.sdf['topic']]
        all_texts=texts+self.quotes_df['text'].tolist()
        if 'keywords' in self.quotes_df.columns: all_texts+=self.quotes_df['keywords'].fillna('').tolist()
        self.tfidf.fit(all_texts)
        return texts, labels
    def create_model(self): self.model=AttentionClassifier(len(self.tfidf.get_feature_names_out()),64,len(self.topics))
    def _augment(self,texts,labels):
        at,al=list(texts),list(labels)
        syns={"진로":["취업 면접 직장 이직 꿈 미래 시험","합격 불합격 백수 스펙 자소서 승진 회사","출근 퇴사 월급 커리어 진로 경력"],
              "인간관계":["친구 가족 연인 이별 사랑 외로움","배신 상처 서운 소통 갈등 헤어짐","혼자 외롭다 아무도 쓸쓸 고독"],
              "휴식":["지쳐 번아웃 쉬고 피곤 떠나고 싶다","힐링 여행 스트레스 편안 자연 바다","허무 의미없 무기력 지겹 일상 도망"],
              "성장":["성장 발전 배움 목표 노력 자신감","취미 운동 독서 도전 변화 꾸준"],
              "도전":["도전 용기 극복 포기 두려움 한계","이겨내 일어서 해내겠어 끝까지 반드시"]}
        for t,ss in syns.items():
            if t in self.topic_to_idx:
                for s in ss: at.append(s); al.append(self.topic_to_idx[t])
        return at,al
    def train(self,texts,labels,epochs=500,lr=0.05):
        at,al=self._augment(texts,labels)
        X=self.tfidf.transform(at).toarray().astype(np.float32); y=np.array(al); n=len(y)
        best_acc,best_p=0,None
        for ep in range(epochs):
            perm=np.random.permutation(n); Xs,ys=X[perm],y[perm]
            for s in range(0,n,16):
                e=min(s+16,n); Xb,yb=Xs[s:e],ys[s:e]; bs=len(yb)
                _,probs,h=self.model.forward(Xb)
                oh=np.zeros_like(probs); oh[np.arange(bs),yb]=1; dl=(probs-oh)/bs
                self.model.W2-=lr*np.clip(h.T@dl,-1,1); self.model.b2-=lr*np.clip(dl.sum(0),-1,1)
                dh=dl@self.model.W2.T*(1-h**2)
                self.model.W1-=lr*np.clip(Xb.T@dh,-1,1); self.model.b1-=lr*np.clip(dh.sum(0),-1,1)
            _,ap,_=self.model.forward(X); acc=(ap.argmax(-1)==y).mean()
            if acc>best_acc: best_acc=acc; best_p={k:getattr(self.model,k).copy() for k in ['W1','b1','W2','b2','W_attn','v_attn']}
            if (ep+1)%100==0: lr*=0.7; print(f"   Epoch {ep+1} | Acc: {acc:.4f} | Best: {best_acc:.4f}")
        if best_p:
            for k,v in best_p.items(): setattr(self.model,k,v)
    def evaluate(self,texts,labels):
        X=self.tfidf.transform(texts).toarray().astype(np.float32)
        _,p,_=self.model.forward(X); pred=p.argmax(-1)
        acc,f1=accuracy_score(labels,pred),f1_score(labels,pred,average='weighted')
        print(f"  DL: Acc={acc:.4f}, F1={f1:.4f}")
        print(classification_report(labels,pred,target_names=self.topics))
        return {"accuracy":round(acc,4),"f1":round(f1,4)}
    def predict(self,text):
        X=self.tfidf.transform([text]).toarray().astype(np.float32)
        _,probs,_=self.model.forward(X)
        wa=self.model.word_attention(X[0],self.tfidf.get_feature_names_out())
        tp=sorted([(self.idx_to_topic[i],round(float(p),4)) for i,p in enumerate(probs[0])],key=lambda x:x[1],reverse=True)
        return {"topic":tp[0][0],"topic_ranking":tp[:3],"attention":wa,"highlighted":list(wa.items())[:5]}
    def save(self,out="models"):
        os.makedirs(out,exist_ok=True)
        joblib.dump({k:getattr(self.model,k) for k in ['W_attn','v_attn','W1','b1','W2','b2','input_dim','hidden_dim','num_classes']},f"{out}/dl_model.pkl")
        joblib.dump(self.tfidf,f"{out}/dl_tfidf.pkl")
        json.dump({"topics":self.topics,"topic_to_idx":self.topic_to_idx,"idx_to_topic":{str(k):v for k,v in self.idx_to_topic.items()}},open(f"{out}/dl_meta.json","w",encoding="utf-8"),ensure_ascii=False)

if __name__=="__main__":
    print("="*60); print("  DL Pipeline"); print("="*60)
    dl=DLPipeline("."); t,l=dl.load_data(); dl.create_model(); dl.train(t,l,500)
    ev=dl.evaluate(t,l); dl.save()
    for t in ["취업이 안 돼서 불안해","연인이랑 헤어졌어","번아웃이 와","성장하고 싶어","끝까지 해볼 거야"]:
        r=dl.predict(t); print(f"  \"{t}\" -> {r['topic']} | attn:{r['highlighted'][:3]}")
    json.dump(ev,open("models/dl_perf.json","w"),ensure_ascii=False); print("  Done!")
