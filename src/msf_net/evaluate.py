from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from .data import load_data_bundle
from .engine import evaluate_loader
from .losses import JointForecastDecisionLoss
from .train import build_model
from .utils import load_config, sha256_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an MSF-Net checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="results/evaluation.json")
    args = parser.parse_args()

    config = load_config(args.config)
    torch.set_num_threads(int(config.get("cpu_threads", 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    data_config = config["data"]
    actual_hash = sha256_file(data_config["file"])
    if actual_hash != state["data_sha256"]:
        raise RuntimeError("Data checksum does not match the checkpoint.")
    bundle = load_data_bundle(
        data_config["file"],
        window=int(data_config["window"]),
        horizon=int(data_config["horizon"]),
        train_fraction=float(data_config["train_fraction"]),
        validation_fraction=float(data_config["validation_fraction"]),
        max_windows_per_split=data_config.get("max_windows_per_split"),
        scaler_state=state["scaler"],
        split_date_state=state["split_dates"],
    )
    loader = DataLoader(
        bundle.test,
        batch_size=int(data_config["batch_size"]),
        shuffle=False,
        num_workers=int(data_config["num_workers"]),
    )
    model = build_model(config, int(data_config["horizon"])).to(device)
    model.load_state_dict(state["model_state"])
    criterion = JointForecastDecisionLoss(
        config["model"]["quantiles"],
        overage_cost=float(state["cost_ratio"]),
        underage_cost=1.0,
        probabilistic_weight=float(config["training"]["probabilistic_weight"]),
        decision_weight=float(config["training"]["decision_weight"]),
    )
    metrics = evaluate_loader(
        model,
        loader,
        criterion,
        device,
        bundle.scaler.target_mean,
        bundle.scaler.target_std,
        float(state["cost_ratio"]),
        1.0,
    )
    write_json(args.output, metrics)
    print(metrics)


if __name__ == "__main__":
    main()
