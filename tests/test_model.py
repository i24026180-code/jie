import torch

from msf_net.model import MSFNet


def test_model_shapes_and_monotonic_option() -> None:
    model = MSFNet(
        demand_dim=13,
        weather_dim=8,
        promo_dim=4,
        seasonal_dim=16,
        horizon=7,
        quantiles=[0.1, 0.5, 0.9],
        d_model=32,
        tcn_dilations=[1, 2],
        weather_layers=1,
        attention_heads=4,
        promo_hidden=16,
    )
    output = model(
        torch.randn(3, 30, 13),
        torch.randn(3, 30, 8),
        torch.randn(3, 30, 4),
        torch.randn(3, 16),
        enforce_monotonic=True,
    )
    assert output["q_10"].shape == (3, 7)
    assert output["decision"].shape == (3, 7)
    assert output["gate_weights"].shape == (3, 3)
    assert torch.all(output["q_10"] <= output["q_50"])
    assert torch.all(output["q_50"] <= output["q_90"])
