"""Settings shared by every step of the pipeline: paths, column names, seed and costs."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "engine_data.csv"
REGISTRATION = ROOT / "data" / "dataset_registration.json"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODEL_FILE = MODELS / "best_model.joblib"
METADATA_FILE = MODELS / "best_model_metadata.json"
MLFLOW_DB = ROOT / "mlruns" / "mlflow.db"
EXPERIMENT = "predictive-maintenance-final"

FEATURES = ["Engine_RPM", "Lub_Oil_Pressure", "Fuel_Pressure", "Coolant_Pressure",
            "Lub_Oil_Temperature", "Coolant_Temperature"]
TARGET = "Engine_Condition"          # 0 = normal, 1 = faulty
SEED = 42                            # one seed drives every random step
TEST_SIZE = 0.20

# The raw file spells some columns differently ("Engine rpm", "lub oil temp"); map them to one name.
ALIASES = {"lub_oil_temp": "Lub_Oil_Temperature", "coolant_temp": "Coolant_Temperature",
           **{name.lower(): name for name in FEATURES + [TARGET]}}

# Business assumption, not a measured figure: one missed fault costs as much as this many false alarms.
MISSED_FAULT_COST = 5
FALSE_ALARM_COST = 1


def standardise_columns(frame):
    """Rename raw column names to the documented names; leave unknown columns as they are."""
    return frame.rename(columns=lambda c: ALIASES.get(c.strip().replace(" ", "_").lower(), c.strip()))


def sha256_of(path):
    """Fingerprint of a file, used to prove that two steps read exactly the same data."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
