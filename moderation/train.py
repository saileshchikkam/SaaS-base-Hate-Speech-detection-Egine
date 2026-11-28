"""Train a reproducible, leakage-aware CountVectorizer + MultinomialNB pipeline."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from nltk.corpus import stopwords
import nltk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "model.json"

def normalize(text):
    # Same ASCII-letter removal and lowercasing as the original, without downloading a tokenizer.
    return re.sub(r"[^a-zA-Z\s]", "", text).lower()

def preprocess(text, stops):
    return " ".join(w for w in normalize(text).split() if w not in stops)

def load_data(path, stops):
    # Collapse normalized duplicate texts before splitting, drop conflicting labels.
    groups = {}
    dropped = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"tweet", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("train.csv must contain tweet and label columns")
        for row in reader:
            if row.get("label") not in ("0", "1") or not row.get("tweet"):
                dropped["missing_or_invalid"] += 1
                continue
            text = preprocess(row["tweet"], stops)
            if not text:
                dropped["empty"] += 1
                continue
            label = int(row["label"])
            if text in groups:
                dropped["duplicates"] += 1
                groups[text].add(label)
            else:
                groups[text] = {label}
    rows = [(x, next(iter(y))) for x, y in groups.items() if len(y) == 1]
    dropped["conflicting_groups"] = sum(len(y) > 1 for y in groups.values())
    return rows, dict(dropped)

def main():
    nltk.download("stopwords", quiet=True, raise_on_error=True)
    # Preserve negation as a small, explicit preprocessing correction.
    stops = set(stopwords.words("english")) - {"no", "not", "nor", "never"}
    rows, dropped = load_data(ROOT / "train.csv", stops)
    texts, labels = map(list, zip(*rows))
    x_train, x_test, y_train, y_test = train_test_split(texts, labels, stratify=labels, random_state=123, test_size=0.2)
    assert not set(x_train).intersection(x_test)
    pipe = Pipeline([("vectorizer", CountVectorizer()), ("balance", RandomOverSampler(random_state=123)), ("nb", MultinomialNB())])
    search = GridSearchCV(pipe, {"nb__alpha":[0.1,0.3,0.5,0.7,1.0]}, scoring="f1_macro", cv=StratifiedKFold(5,shuffle=True,random_state=123), n_jobs=2)
    search.fit(x_train,y_train)
    pred = search.predict(x_test)
    report = classification_report(y_test,pred,labels=[0,1],output_dict=True,zero_division=0)
    metrics = {"rows":len(rows),"training":len(x_train),"holdout":len(x_test),"class_counts":dict(Counter(labels)),"holdout_counts":dict(Counter(y_test)),"dropped":dropped,"alpha":search.best_params_["nb__alpha"],"cv_macro_f1":float(search.best_score_),"holdout_balanced_accuracy":float(balanced_accuracy_score(y_test,pred)),"report":report,"confusion_matrix":confusion_matrix(y_test,pred,labels=[0,1]).tolist(),"dataset_sha256":hashlib.sha256((ROOT/"train.csv").read_bytes()).hexdigest(),"split_seed":123}
    model=search.best_estimator_
    vectorizer=model.named_steps["vectorizer"]
    nb=model.named_steps["nb"]
    assert list(nb.classes_) == [0,1]
    # Export the exact sklearn log joint likelihood as intercepts and per-token coefficients.
    features = sorted(vectorizer.vocabulary_.items(),key=lambda kv:kv[1])
    weights = {word:[float(nb.feature_log_prob_[0,i]),float(nb.feature_log_prob_[1,i])] for word,i in features}
    bundle={"schema":1,"model":"CountVectorizer + MultinomialNB","stopwords":sorted(stops),"class_log_prior":nb.class_log_prior_.tolist(),"weights":weights,"metrics":metrics}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(bundle,separators=(",",":"),allow_nan=False),encoding="utf-8")
    fixtures=[]
    for i in range(min(100,len(x_test))):
        # Synthetic inputs from feature names only, no verbatim held-out text.
        terms=sorted(set(x_test[i].split()))[:4]
        # Never persist training-derived content in fixture files. Use scores only for full parity in-process.
        vector=vectorizer.transform([x_test[i]])
        scores=nb.class_log_prior_.copy()
        for idx,count in zip(vector.indices,vector.data):
            scores+=nb.feature_log_prob_[:,idx]*count
        assert np.argmax(scores)==pred[i]
        assert np.allclose(np.exp(scores-np.logaddexp.reduce(scores)),model.predict_proba([x_test[i]])[0])
    safe_samples=["thank you for helping everyone","people deserve respect","weather forecast today","you are very kind","unrecognizedwordxyz"]
    for sample,probs in zip(safe_samples,model.predict_proba([preprocess(s,stops) for s in safe_samples])):
        fixtures.append({"text":sample,"probabilities":probs.tolist()})
    (ROOT/"tests"/"parity.json").write_text(json.dumps(fixtures),encoding="utf-8")
    print("METRICS:",json.dumps(metrics,sort_keys=True))
    print("EXPORTED:",len(weights),"features;",OUT.stat().st_size,"bytes; sklearn parity verified on 100 held-out examples")
if __name__=="__main__":
    main()
