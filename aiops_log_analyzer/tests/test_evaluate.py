from aiops.ml.evaluate import evaluate_blocks


def test_perfect_predictions():
    truth = {"blk_1": True, "blk_2": False}
    pred = {"blk_1": True, "blk_2": False}
    s = evaluate_blocks(pred, truth)
    assert s.precision == 1.0
    assert s.recall == 1.0
    assert s.f1 == 1.0


def test_f1_harmonic_mean():
    # tp=1, fp=1, fn=1, tn=1 -> p=0.5, r=0.5, f1=0.5
    truth = {"a": True, "b": True, "c": False, "d": False}
    pred = {"a": True, "b": False, "c": True, "d": False}
    s = evaluate_blocks(pred, truth)
    assert s.f1 == 0.5
