import torch

from msf_net.losses import (
    JointForecastDecisionLoss,
    newsvendor_critical_fractile,
    pinball_loss,
)


def test_pinball_direction() -> None:
    target = torch.tensor([10.0, 10.0])
    pred = torch.tensor([8.0, 12.0])
    loss = pinball_loss(pred, target, 0.10)
    assert torch.allclose(loss, torch.tensor([0.2, 1.8]))


def test_newsvendor_quantile() -> None:
    assert abs(newsvendor_critical_fractile(1.5, 1.0) - 0.4) < 1e-12


def test_joint_loss_runs() -> None:
    outputs = {
        "q_10": torch.zeros(2, 7),
        "q_50": torch.ones(2, 7),
        "q_90": torch.full((2, 7), 2.0),
        "decision": torch.ones(2, 7),
    }
    target = torch.ones(2, 7)
    criterion = JointForecastDecisionLoss([0.1, 0.5, 0.9], 1.5, 1.0)
    losses = criterion(outputs, target)
    assert set(losses) == {"total", "probabilistic", "decision"}
    assert losses["total"].item() >= 0.0
