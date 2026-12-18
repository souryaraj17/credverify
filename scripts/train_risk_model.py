"""CLI wrapper to train, calibrate, evaluate, and save the CredVerify credit-risk model."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.risk_engine.train_risk_model import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
