"""Register runs and move aliases in the MLflow model registry (Session 06).

    card-fraud-registry register              register the run card-fraud-train
                                              just recorded, only if it passed the
                                              gate and came from committed code
    card-fraud-registry register --run-id ID  register an earlier run
    card-fraud-registry alias champion 1      point the champion alias at version 1
    card-fraud-registry card 1 docs/model_card.md   attach the model card to version 1
    card-fraud-registry show                  list versions, their gate metric and aliases
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from card_fraud.config import load_config
from card_fraud.logging_setup import setup_logging
from card_fraud.train import LAST_RUN, tracking_uri

logger = logging.getLogger(__name__)


def register(client, config, run_id=None) -> int:
    """Register one run: the one named, or the last one card-fraud-train recorded here."""
    import mlflow

    if run_id is None:
        last = config["paths"]["model_dir"] / LAST_RUN
        if not last.exists():
            logger.error("No run recorded here yet: run card-fraud-train first, or pass --run-id")
            return 1
        run_id = last.read_text().strip()
    run = client.get_run(run_id)
    tags = run.data.tags
    if tags.get("gate_passed") != "true":
        logger.error("Run %s failed the gate (%s): tracked, but not registered",
                     run_id, tags.get("gate_reasons", "no reason recorded"))
        return 1
    if tags.get("git_dirty") != "false":
        logger.error("Run %s came from uncommitted changes (git_dirty=%s): commit, train again, then register",
                     run_id, tags.get("git_dirty"))
        return 1
    version = mlflow.register_model(tags["model_uri"], config["mlflow"]["model_name"])
    logger.info("Registered run %s as %s version %s", run_id, version.name, version.version)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Work with the card-fraud model registry.")
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--run-id")
    alias = sub.add_parser("alias")
    alias.add_argument("name")
    alias.add_argument("version")
    card = sub.add_parser("card")
    card.add_argument("version")
    card.add_argument("path")
    sub.add_parser("show")
    args = parser.parse_args(argv)

    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    config = load_config()

    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri(config))
    client = MlflowClient()
    name = config["mlflow"]["model_name"]
    metric = f"holdout_{config['gate']['metric']}"

    if args.command == "register":
        sys.exit(register(client, config, args.run_id))

    if args.command == "alias":
        client.set_registered_model_alias(name, args.name, args.version)
        logger.info("%s@%s -> version %s", name, args.name, args.version)
    elif args.command == "card":
        client.update_model_version(name, args.version, description=Path(args.path).read_text(encoding="utf-8"))
        logger.info("Model card %s attached to %s version %s", args.path, name, args.version)
    elif args.command == "show":
        if not client.search_registered_models(filter_string=f"name='{name}'"):
            logger.error("No model called %s is registered yet: run make register", name)
            sys.exit(1)
        aliases = {}
        for alias_name, version in client.get_registered_model(name).aliases.items():
            aliases.setdefault(str(version), []).append(alias_name)
        for v in sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
            run = client.get_run(v.run_id)
            value = run.data.metrics.get(metric, float("nan"))
            print(f"version {v.version:>3}  {metric} {value:.4f}  "
                  f"variant {run.data.params.get('variant', '?'):<16} "
                  f"train_start {run.data.params.get('train_start', '?'):<11} "
                  f"run {v.run_id[:8]}  {' '.join(aliases.get(str(v.version), []))}")
    sys.exit(0)


if __name__ == "__main__":
    main()
