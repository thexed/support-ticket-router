# Support Ticket Router

Classify an English banking support ticket, inspect model scores, and change the confidence threshold to decide whether it should be routed automatically or reviewed manually.

The TF-IDF logistic regression baseline scored **98.1% macro-F1** on **160 held-out BANKING77 examples** across four intents: card delivery, card linking, exchange rates, and unexpected statement charges.

| Confidence threshold | Auto-routed | Sent to review | Accuracy on routed tickets |
|---|---:|---:|---:|
| 0.37 (selected on validation) | 159/160 | 1 | 98.1% |
| 0.45 | 146/160 | 14 | 99.3% |
| 0.65 | 90/160 | 70 | 98.9% |
| 0.75 | 49/160 | 111 | 100% |

The sweep shows the trade-off on this test set. The 0.75 result applies to 49 tickets. Accuracy can move up or down across cutoffs on a finite set. See the [full metrics](output/metrics.json) or [per-ticket predictions](output/predictions.csv).

## Run the demo

With Python 3.10+:

```bash
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Choose the card-delivery example and move the threshold to 100%. The decision changes to manual review. The bottom panel reports the held-out evaluation.

## FastAPI and Docker

```bash
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Swagger UI is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Send `POST /api/route` with the following body:

```json
{"text":"My replacement card still hasn't arrived.", "threshold":0.65}
```

The response includes the top label, uncalibrated score, decision, reason, and all four class scores. Omitting `threshold` uses the saved validation-selected value. The reference server also exposes the same route.

```bash
docker build -t support-ticket-router .
docker run --rm -p 127.0.0.1:8000:8000 support-ticket-router
```

## Reproduce the model

```bash
python train.py
python -m unittest -v
```

The trainer removes normalized duplicates across partitions. It retains the source test split, then splits the remaining development data by intent into 454 training and 114 validation examples. It fits unigram and bigram TF-IDF with a multiclass logistic regression classifier. It selects the cutoff on validation by maximizing coverage subject to at least 99% observed routed accuracy. At the selected cutoff, routed accuracy was 99.1% on validation and 98.1% on the test split.

Optional comparison using a frozen MiniLM encoder and the same train, validation, and test partitions:

```bash
python -m pip install -r requirements-model.txt
python train.py --minilm
```

The first run downloads the encoder. The optional comparison adds metrics to the report. The demo serves the committed TF-IDF model.

## Data and limitations

The CSV files are four-intent extracts of [BANKING77 by Casanueva et al.](https://github.com/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The text and original labels are retained. The splitter removes normalized duplicates and the demo uses human-readable label aliases. See [data attribution](data/README.md).

This benchmark covers a narrow, closed set of intents. Scores are uncalibrated. An unfamiliar ticket with overlapping vocabulary may receive a high score, so the threshold is a review policy, not an out-of-domain detector.

## CV entry

*Built a banking support-ticket classification API and confidence-based review workflow, achieving 98.1% macro-F1 on 160 held-out BANKING77 queries across four intents.*
