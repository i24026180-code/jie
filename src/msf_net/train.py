from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import load_data_bundle
from .engine import evaluate_loader, train_epoch
from .losses import JointForecastDecisionLoss
from .model import MSFNet
from .utils import load_config, set_seed, sha256_file, write_json


def build_model(config: dict, horizon: int) -> MSFNet:
    m = config["model"]
    return MSFNet(
        demand_dim=m["demand_dim"],
        weather_dim=m["weather_dim"],
        promo_dim=m["promo_dim"],
        seasonal_dim=m["seasonal_dim"],
        horizon=horizon,
        quantiles=m["quantiles"],
        d_model=m["d_model"],
        tcn_dilations=m["tcn_dilations"],
        tcn_kernel_size=m["tcn_kernel_size"],
        weather_layers=m["weather_layers"],
        attention_heads=m["attention_heads"],
        promo_hidden=m["promo_hidden"],
        dropout=m["dropout"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MSF-Net.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    seed = int(config["seed"])
    set_seed(seed)
    torch.set_num_threads(int(config.get("cpu_threads", 1)))

    data_config = config["data"]
    data_file = Path(data_config["file"])
    bundle = load_data_bundle(
        data_file,
        window=int(data_config["window"]),
        horizon=int(data_config["horizon"]),
        train_fraction=float(data_config["train_fraction"]),
        validation_fraction=float(data_config["validation_fraction"]),
        max_windows_per_split=data_config.get("max_windows_per_split"),
    )
    loaders = {
        "train": DataLoader(
            bundle.train,
            batch_size=int(data_config["batch_size"]),
            shuffle=True,
            num_workers=int(data_config["num_workers"]),
        ),
        "validation": DataLoader(
            bundle.validation,
            batch_size=int(data_config["batch_size"]),
            shuffle=False,
            num_workers=int(data_config["num_workers"]),
        ),
        "test": DataLoader(
            bundle.test,
            batch_size=int(data_config["batch_size"]),
            shuffle=False,
            num_workers=int(data_config["num_workers"]),
        ),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, int(data_config["horizon"])).to(device)
    # Ratio = Co/Cu. Set Cu=1 and Co=ratio without loss of generality.
    overage_cost = float(bundle.cost_ratio)
    underage_cost = 1.0
    training = config["training"]
    criterion = JointForecastDecisionLoss(
        config["model"]["quantiles"],
        overage_cost=overage_cost,
        underage_cost=underage_cost,
        probabilistic_weight=float(training["probabilistic_weight"]),
        decision_weight=float(training["decision_weight"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )

    checkpoint_path = Path(config["output"]["checkpoint"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation = float("inf")
    bad_epochs = 0
    history: list[dict] = []

    for epoch in range(1, int(training["epochs"]) + 1):
        train_metrics = train_epoch(
            model,
            loaders["train"],
            optimizer,
            criterion,
            device,
            float(training["gradient_clip"]),
        )
        validation_metrics = evaluate_loader(
            model,
            loaders["validation"],
            criterion,
            device,
            bundle.scaler.target_mean,
            bundle.scaler.target_std,
            overage_cost,
            underage_cost,
        )
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(row)
        print(
            f"epoch={epoch} "
            f"train_loss={train_metrics['total']:.5f} "
            f"val_mae={validation_metrics['mae_q50']:.4f} "
            f"val_pcm={validation_metrics['pcm_decision']:.4f}"
        )
        score = validation_metrics["mae_q50"]
        if score < best_validation:
            best_validation = score
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "scaler": bundle.scaler.to_dict(),
                    "split_dates": bundle.split_dates,
                    "cost_ratio": bundle.cost_ratio,
                    "data_sha256": sha256_file(data_file),
                    "epoch": epoch,
                },
                checkpoint_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= int(training["patience"]):
                break

    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    test_metrics = evaluate_loader(
        model,
        loaders["test"],
        criterion,
        device,
        bundle.scaler.target_mean,
        bundle.scaler.target_std,
        overage_cost,
        underage_cost,
    )
    output = {
        "device": str(device),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "data_sha256": state["data_sha256"],
        "split_dates": bundle.split_dates,
        "cost_ratio_overage_to_underage": bundle.cost_ratio,
        "decision_quantile": criterion.decision_quantile,
        "train_windows": len(bundle.train),
        "validation_windows": len(bundle.validation),
        "test_windows": len(bundle.test),
        "best_epoch": state["epoch"],
        "history": history,
        "test": test_metrics,
    }
    write_json(config["output"]["metrics"], output)
    print(f"checkpoint={checkpoint_path}")
    print(f"metrics={config['output']['metrics']}")


if __name__ == "__main__":
    main()
