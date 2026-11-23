"""Record a fresh replay result and stop when the executor can no longer advance."""
def finish_record(record, new, original):
    fields = ("accepted", "executed_steps", "reason", "policy_contact", "safety_abort", "sim_step", "sim_time")
    feedback = new["feedback"]
    record["request_equal"] = new["request"] == original["request"]
    record["end_equal"] = new["end_step"] == original["end_step"] and new["end_time"] == original["end_time"]
    if feedback is None:
        record.update(receipt_diff=["missing_feedback"], accepted=None, steps=None, stop_reason="missing_feedback")
        return True
    expected = original["feedback"]
    record.update(receipt_diff=[k for k in fields if feedback.get(k) != expected.get(k)],
                  steps=feedback["executed_steps"], accepted=new["returned_accepted"])
    if feedback.get("safety_abort"):
        record["stop_reason"] = "safety_abort"
        record["detail"] = feedback.get("detail")
        return True
    return False
