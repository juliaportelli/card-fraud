import os
from pathlib import Path

import yaml
from dotenv import load_dotenv


def project_root() -> Path:
    configured = os.environ.get("CARD_FRAUD_PROJECT_ROOT")

    if configured:
        return Path(configured).expanduser().resolve()

    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict:
    """Load project configuration and apply environment settings."""
    root = project_root()

    load_dotenv(root / ".env", override=False)

    if config_path is None:
        config_path = root / "config" / "config.yaml"

    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")

    data_dir = Path(
        os.environ.get("DATASETS_TASKS_DATA", root / "data")
    ).expanduser()

    if not data_dir.is_absolute():
        data_dir = root / data_dir

    config["paths"] = {
        "project_root": root,
        "data_dir": data_dir.resolve(),
        "raw_dir": (data_dir / "raw").resolve(),
        "processed_dir": (data_dir / "processed").resolve(),
        "model_dir": root / "models",
        "evidence_dir": root / "evidence",
    }

    return config