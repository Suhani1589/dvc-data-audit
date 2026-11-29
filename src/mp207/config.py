from pathlib import Path
import yaml


ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "params.yaml"


def load_params() -> dict:
    """Load project settings from params.yaml."""
    with PARAMS_PATH.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)
