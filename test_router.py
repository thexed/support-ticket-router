import io
import json
import unittest
from app import Handler
from router import ROOT, classify, terms
from train import partitions, policy


class RouterTests(unittest.TestCase):
    def test_delivery_example(self):
        result=classify("Where is my replacement card? It hasn't arrived.")
        self.assertEqual(result["category"],"card_arrival")
        self.assertAlmostEqual(sum(p["score"] for p in result["probabilities"]),1,places=4)

    def test_threshold_changes_decision(self):
        text="Where is my card delivery? I am still waiting for it to arrive."
        self.assertEqual(classify(text,.25)["decision"],"auto_route")
        self.assertEqual(classify(text,1)["decision"],"review")

    def test_no_vocabulary_is_always_reviewed(self):
        result=classify("zzapqvt xzrvmwx",.25)
        self.assertIsNone(result["category"])
        self.assertEqual(result["decision"],"review")

    def test_invalid_text_and_threshold(self):
        for text,threshold in [(" ",.5),("valid",1.1),("valid",True),("valid",float("nan"))]:
            with self.subTest(text=text,threshold=threshold), self.assertRaises(ValueError):
                classify(text,threshold)

    def test_partitions_have_no_normalized_overlap(self):
        train,val,test=({tuple(terms(x)) for x,_ in rows} for rows in partitions())
        self.assertEqual((len(train),len(val),len(test)),(454,114,160))
        self.assertFalse(train&val or train&test or val&test)

    def test_saved_benchmark_reconciles(self):
        report=json.loads((ROOT/"output/metrics.json").read_text(encoding="utf-8"))
        result=report["test_policy"]
        self.assertEqual(result["auto_routed"]+result["reviewed"],160)
        self.assertEqual(report["baseline"]["macro_f1"],.981244211176289)
        rows=[{"evidence":True,"confidence":.4,"actual":"a","predicted":"b"}]
        self.assertIsNone(policy(rows,.5)["routed_accuracy"])

    def test_simple_http_route(self):
        body=json.dumps({"text":"My card has not arrived.", "threshold":.25}).encode()
        handler=Handler.__new__(Handler)
        handler.path="/api/route"
        handler.headers={"Content-Length":str(len(body))}
        handler.rfile=io.BytesIO(body)
        responses=[]
        handler.respond=lambda data,status=200:responses.append((data,status))
        handler.do_POST()
        self.assertEqual(responses[0][1],200)
        self.assertEqual(responses[0][0]["category"],"card_arrival")


if __name__=="__main__":
    unittest.main()
