import numpy as np


def test_long_protocol_keeps_origin_eligibility_and_dwell_confirmation_within_each_horizon():
    from scripts.v2_fastfolding_long_window import horizon_label

    times = np.arange(-10, 501) * 0.2
    states = np.full(len(times), "A")
    states[(times >= 19.) & (times <= 23.)] = "B"
    assert horizon_label(times, states, 20, 2) == dict(complete=True, eligible=True, hit=False)
    result = horizon_label(times, states, 100, 2)
    assert (result["eligible"], result["hit"], result["enter_ns"], result["confirmed_ns"]) == (True, True, 19., 21.)

    states[times == 0] = "I"
    assert horizon_label(times, states, 100, 2) == dict(complete=True, eligible=False, hit=False)
    assert horizon_label(times[:-1], states[:-1], 100, 2)["complete"] is False
