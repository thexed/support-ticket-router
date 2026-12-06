"""Train the router and evaluate the threshold policy and optional model comparison."""
import argparse
from collections import Counter
import csv
import json
import random
from router import LABELS, ROOT, fit_softmax, fit_vocabulary, probabilities, score, terms, vector


def load(split):
    with (ROOT/"data"/f"{split}.csv").open(encoding="utf-8",newline="") as file:
        return [(row["text"],row["category"]) for row in csv.DictReader(file)]


def deduplicate(rows, seen):
    result=[]
    for text,label in rows:
        key=tuple(terms(text))
        if key not in seen:
            result.append((text,label))
            seen.add(key)
    return result


def partitions():
    # Remove normalized duplicates without letting holdout examples enter development.
    held=deduplicate(load("test"),set())
    used={tuple(terms(text)) for text,_ in held}
    development=deduplicate(load("train"),used)
    randomizer=random.Random(23)
    training,validation=[],[]
    for label in LABELS:
        group=[row for row in development if row[1]==label]
        randomizer.shuffle(group)
        count=max(1,round(len(group)*.20))
        validation.extend(group[:count])
        training.extend(group[count:])
    if any({label for _,label in split}!=set(LABELS) for split in (training,validation,held)):
        raise ValueError("Every split must contain the four modeled categories.")
    return training,validation,held


def predictions(rows, scoring):
    result=[]
    for text,label in rows:
        scores,evidence=scoring(text)
        best=max(range(len(scores)),key=scores.__getitem__)
        result.append({"text":text,"actual":label,"predicted":LABELS[best],
                       "confidence":scores[best],"evidence":evidence})
    return result


def policy(rows, threshold):
    accepted=[r for r in rows if r["evidence"] and r["confidence"]>=threshold]
    correct=sum(r["actual"]==r["predicted"] for r in accepted)
    return {
        "threshold":threshold,"auto_routed":len(accepted),"reviewed":len(rows)-len(accepted),
        "coverage":len(accepted)/len(rows),
        "routed_accuracy":correct/len(accepted) if accepted else None,
    }


def choose(validation):
    candidates=[policy(validation,i/100) for i in range(25,101)]
    eligible=[r for r in candidates if r["routed_accuracy"] is not None and r["routed_accuracy"]>=.99]
    return max(eligible,key=lambda r:(r["coverage"],r["routed_accuracy"],-r["threshold"]))["threshold"] if eligible else 1.0


def full_metrics(rows):
    confusion={a:{b:0 for b in LABELS} for a in LABELS}
    for row in rows:
        confusion[row["actual"]][row["predicted"]]+=1
    classes={}
    for label in LABELS:
        tp=confusion[label][label]
        actual=sum(confusion[label].values())
        predicted=sum(c[label] for c in confusion.values())
        classes[label]=2*tp/(actual+predicted) if actual+predicted else 0
    return {"accuracy":sum(confusion[c][c] for c in LABELS)/len(rows),
            "macro_f1":sum(classes.values())/len(LABELS),"per_class_f1":classes,
            "confusion_matrix":confusion}


def run(include_minilm=False):
    training,validation,held=partitions()
    vocabulary=fit_vocabulary([text for text,_ in training])
    y=[LABELS.index(label) for _,label in training]
    weights,bias=fit_softmax([vector(text,vocabulary) for text,_ in training],y)
    model={"vocabulary":{term:round(idf,8) for term,idf in vocabulary.items()},
           "weights":[{term:round(weight,8) for term,weight in row.items()} for row in weights],
           "bias":[round(value,8) for value in bias]}
    score_text=lambda text:score(text,model)
    dev=predictions(validation,score_text)
    held_predictions=predictions(held,score_text)
    model["threshold"]=choose(dev)
    threshold=model["threshold"]
    counts={name:dict(Counter(label for _,label in rows))
            for name,rows in (("train",training),("validation",validation),("test",held))}
    report={"class_counts":counts,"baseline":full_metrics(held_predictions),
            "validation_policy":policy(dev,threshold),
            "test_policy":policy(held_predictions,threshold),
            "test_threshold_sweep":[policy(held_predictions,t) for t in (.35,.45,.55,.65,.75,.85,.95)]}
    if include_minilm:
        from sentence_transformers import SentenceTransformer
        encoder=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        def transform(texts):
            return [dict(enumerate(map(float,row))) for row in encoder.encode(texts,normalize_embeddings=True)]
        embedded_train=transform([text for text,_ in training])
        embedded_weights,embedded_bias=fit_softmax(embedded_train,y,epochs=100)
        def predict_batch(rows):
            features=iter(transform([text for text,_ in rows]))
            return predictions(rows,lambda text:(probabilities(next(features),embedded_weights,embedded_bias),True))
        alt_val,alt_test=predict_batch(validation),predict_batch(held)
        alt_threshold=choose(alt_val)
        report["minilm"]={"test":full_metrics(alt_test),
                          "validation_policy":policy(alt_val,alt_threshold),
                          "test_policy":policy(alt_test,alt_threshold)}
    target=ROOT/"output"
    target.mkdir(exist_ok=True)
    for name,value in (("model",model),("metrics",report)):
        (target/f"{name}.json").write_text(json.dumps(value,separators=(",",":") if name=="model" else None,
                                                       indent=None if name=="model" else 2)+"\n",encoding="utf-8")
    with (target/"predictions.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=[*held_predictions[0],"decision"])
        writer.writeheader()
        for r in held_predictions:
            writer.writerow(dict(r,decision="auto_route" if r["evidence"] and r["confidence"]>=threshold else "review"))
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minilm",action="store_true")
    args=parser.parse_args()
    print(json.dumps(run(args.minilm),indent=2))
