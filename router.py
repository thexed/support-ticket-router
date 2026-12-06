"""Sparse TF-IDF and a multiclass softmax classifier."""
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
LABELS = ("card_arrival", "card_linking", "exchange_rate", "extra_charge_on_statement")
NAMES = {
    "card_arrival": "Card delivery",
    "card_linking": "Link a card",
    "exchange_rate": "Exchange rates",
    "extra_charge_on_statement": "Unexpected statement charge",
}


def terms(text):
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return words + [" ".join(pair) for pair in zip(words, words[1:])]


def fit_vocabulary(texts):
    counts = Counter(term for text in texts for term in set(terms(text)))
    return {term: math.log((1+len(texts))/(1+counts[term]))+1
            for term in sorted(counts) if counts[term] >= 2}


def vector(text, vocabulary):
    counts = Counter(t for t in terms(text) if t in vocabulary)
    values = {t: (1+math.log(n))*vocabulary[t] for t,n in counts.items()}
    norm = math.sqrt(sum(v*v for v in values.values()))
    return {t:v/norm for t,v in values.items()} if norm else {}


def probabilities(features, weights, bias):
    logits = [offset+sum(row.get(k,0)*v for k,v in features.items()) for row,offset in zip(weights,bias)]
    peak = max(logits)
    values = [math.exp(x-peak) for x in logits]
    total = sum(values)
    return [x/total for x in values]


def fit_softmax(features, targets, epochs=175):
    weights = [dict() for _ in LABELS]
    bias = [0.0]*len(LABELS)
    size = len(features)
    for step in range(epochs):
        gradients = [Counter() for _ in LABELS]
        intercept = [0.0]*len(LABELS)
        for row,target in zip(features,targets):
            for j, probability in enumerate(probabilities(row,weights,bias)):
                error = probability - (j == target)
                intercept[j] += error
                for term,value in row.items():
                    gradients[j][term] += error*value
        rate = 2.0 / (1+step/100)
        for j in range(len(LABELS)):
            bias[j] -= rate*intercept[j]/size
            for term, gradient in gradients[j].items():
                old=weights[j].get(term,0.0)
                weights[j][term]=old-rate*(gradient/size+.003*old)
    return weights,bias


@lru_cache(maxsize=1)
def load_model():
    return json.loads((ROOT/"output/model.json").read_text(encoding="utf-8"))


def score(text, model):
    features = vector(text,model["vocabulary"])
    if not features:
        return [1/len(LABELS)]*len(LABELS), False
    return probabilities(features,model["weights"],model["bias"]), True


def classify(text, threshold=None, model=None):
    if not isinstance(text,str) or not 1 <= len(text.strip()) <= 2000:
        raise ValueError("Enter a message of up to 2,000 characters.")
    if model is None:
        model = load_model()
    if threshold is None:
        threshold = model["threshold"]
    if isinstance(threshold,bool) or not isinstance(threshold,(int,float)) or not .25 <= threshold <= 1:
        raise ValueError("Threshold must be between 0.25 and 1.00.")
    scores, evidence = score(text,model)
    best = max(range(len(scores)),key=scores.__getitem__)
    accepted = evidence and scores[best] >= threshold
    return {
        "category": LABELS[best] if accepted or evidence else None,
        "label": NAMES[LABELS[best]] if evidence else None,
        "confidence": round(scores[best],5),
        "threshold": threshold,
        "decision": "auto_route" if accepted else "review",
        "reason": "Score meets threshold" if accepted else
                  ("Score below threshold" if evidence else "No recognized vocabulary"),
        "probabilities": [{"category":label,"label":NAMES[label],"score":round(p,5)}
                          for label,p in zip(LABELS,scores)],
    }
