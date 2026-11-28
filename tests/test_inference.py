import json
import unittest
from pathlib import Path
from moderation.inference import classify,load_model
class TestInference(unittest.TestCase):
    def test_sklearn_parity(self):
        model=load_model()
        for f in json.loads((Path(__file__).parent/"parity.json").read_text()):
            r=classify(f["text"],model)
            if r["matched"]:
                for a,b in zip(r["probabilities"],f["probabilities"]):
                    self.assertAlmostEqual(a,b,places=9)
    def test_unknown_and_empty(self):
        self.assertIsNone(classify("1234",load_model())["label"])
        with self.assertRaises(ValueError):classify("",load_model())
