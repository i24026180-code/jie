import numpy as np

from msf_net.metrics import crossing_rate, pcm, picp


def test_metrics() -> None:
    y = np.array([1.0, 2.0, 3.0])
    lower = np.array([0.0, 1.0, 2.0])
    upper = np.array([2.0, 3.0, 4.0])
    assert picp(y, lower, upper) == 1.0
    assert crossing_rate(lower, upper) == 0.0
    assert pcm(y, y, 1.5, 1.0) == 0.0
