import json
import math
import re
from pathlib import Path

MODEL_PATH=Path(__file__).resolve().parents[1]/"public"/"model.json"
def load_model():
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))

def classify(text,model):
    if not isinstance(text,str) or not text.strip() or len(text)>2000:
        raise ValueError("Enter 1–2,000 characters.")
    stops=set(model["stopwords"])
    tokens=[w for w in re.sub(r"[^a-zA-Z\s]","",text).lower().split() if len(w)>=2 and w not in stops]
    scores=list(model["class_log_prior"])
    matched=0
    for word in tokens:
        if word in model["weights"]:
            matched+=1
            for i in (0,1):
                scores[i]+=model["weights"][word][i]
    if not matched:
        return {"label":None,"probabilities":None,"matched":matched,"total":len(tokens),"decision":"insufficient vocabulary"}
    a,b=[math.exp(s-max(scores)) for s in scores]
    p=[a/(a+b),b/(a+b)]
    return {"label":int(p[1]>p[0]),"probabilities":p,"matched":matched,"total":len(tokens),"decision":"uncertain" if matched<2 or max(p)<0.65 else "review suggested"}
