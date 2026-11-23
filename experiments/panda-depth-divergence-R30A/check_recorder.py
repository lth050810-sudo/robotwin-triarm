"""Verify terminal and ordinary outcomes with immutable phase-A requests and receipts."""
import json
from pathlib import Path
import sys
import unittest

J=Path(__file__).resolve().parent
P=J.parent/"panda-depth-pilot-R30"
sys.path.insert(0,str(P))
from replay_receipt import finish_record


def check(event, repeat):
    filename=f"decision-{event:06}.json"
    replay=json.loads((P/("native-1-"+repeat)/"decisions"/filename).read_text())
    original=json.loads((J.parent/"panda-takeover-R26/native-1/retest/decisions"/filename).read_text())
    record={}
    return finish_record(record,replay,original),record


class HistoricalReceipts(unittest.TestCase):
    def test_safety_stop(self):
        stop,r=check(43,"a")
        self.assertTrue(stop)
        self.assertEqual((r["steps"],r["accepted"],r["stop_reason"],r["detail"]),
                         (107,False,"safety_abort","Support approach too fast"))

    def test_missing_fresh_receipt(self):
        stop,r=check(44,"a")
        self.assertTrue(stop)
        self.assertEqual((r["receipt_diff"],r["steps"],r["accepted"]),(["missing_feedback"],None,None))

    def test_zero_step_rejection_can_continue(self):
        stop,r=check(42,"a")
        self.assertFalse(stop)
        self.assertEqual((r["steps"],r["accepted"]),(0,False))

    def test_accepted_action(self):
        stop,r=check(43,"b")
        self.assertFalse(stop)
        self.assertEqual((r["steps"],r["accepted"]),(111,True))


if __name__=="__main__":
    unittest.main()
