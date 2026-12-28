"""Inference for the two original fitted logistic rankers, safe numeric JSON, no pickle."""
import json
import math
import re
from collections import Counter

WORD_RE=re.compile(r'(?u)\b\w\w+\b')
FEATURE_RE=re.compile(r'\w+',re.UNICODE)
def word_ngrams(text):
    words=WORD_RE.findall(text.lower())
    return words+[' '.join(x) for x in zip(words,words[1:])]
def char_ngrams(text):
    text=re.sub(r'\s\s+',' ',text.lower())
    out=[]
    for word in text.split():
        w=' '+word+' '
        for n in range(3,6):
            out.extend(w[i:i+n] for i in range(max(1,len(w)-n+1)))
            if len(w)<=n:break
    return out

def vector(text,weights,char=False):
    terms=char_ngrams(text) if char else word_ngrams(text)
    counts=Counter(t for t in terms if t in weights)
    v={term:(1+math.log(count))*weights[term] for term,count in counts.items()}
    norm=math.sqrt(sum(x*x for x in v.values()))
    return {k:x/norm for k,x in v.items()} if norm else {}

def cosine(a,b):
    return sum(a[k]*b[k] for k in a.keys()&b.keys())

class FrozenReranker:
    def __init__(self,cfg):
        self.word=cfg['word'];self.char=cfg['char'];self.coef=cfg['coef'];self.intercept=cfg['intercept']
        if len(self.coef)!=(7 if self.char else 6):raise ValueError('Ranker coefficients mismatch')
    def score(self,query,passages):
        qw=vector(query,self.word)
        qc=vector(query,self.char,True) if self.char else None
        qt=FEATURE_RE.findall(query.lower());qs=set(qt);bigq=set(zip(qt,qt[1:]))
        result=[]
        for passage in passages:
            pt=FEATURE_RE.findall(passage.lower());ps=set(pt);bigp=set(zip(pt,pt[1:]));ov=len(qs&ps)
            f=[cosine(qw,vector(passage,self.word)),ov/max(1,len(qs)),ov/max(1,len(qs|ps)),
               len(bigq&bigp)/max(1,len(bigq)),math.log1p(len(pt))/10,ov/max(1,math.sqrt(len(qs)*len(ps)))]
            if self.char:f.append(cosine(qc,vector(passage,self.char,True)))
            z=self.intercept+sum(a*b for a,b in zip(self.coef,f))
            result.append(1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z)))
        return result
    def rank(self,query,candidates):
        return sorted([{**x,'hybrid_score':x.get('score'),'reranker_score':s,'score':s}
                for x,s in zip(candidates,self.score(query,[x['text'] for x in candidates]))],key=lambda r:-r['reranker_score'])
