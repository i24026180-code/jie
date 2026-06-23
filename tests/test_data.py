from msf_net.data import load_data_bundle


def test_demo_bundle_has_all_splits() -> None:
    bundle = load_data_bundle(
        "data/demo/demo_multisource_daily.csv",
        window=30,
        horizon=7,
        train_fraction=0.70,
        validation_fraction=0.15,
    )
    assert len(bundle.train) > 0
    assert len(bundle.validation) > 0
    assert len(bundle.test) > 0
    sample = bundle.train[0]
    assert sample["demand_path"].shape == (30, 13)
    assert sample["weather_path"].shape == (30, 8)
    assert sample["promotion_path"].shape == (30, 4)
    assert sample["seasonal_context"].shape == (16,)
    assert sample["target"].shape == (7,)
    assert bundle.cost_ratio > 0
