import numpy as np
from tsad.config import DATA_DIR

SMD_DIR = DATA_DIR / "SMD"
ASD_DIR = DATA_DIR / "ASD"

def load_smd_machine(machine_id: str):
    """Loads raw SMD machine data from .txt files."""
    train = np.loadtxt(SMD_DIR / "train" / f"machine-{machine_id}.txt", delimiter=",")
    test = np.loadtxt(SMD_DIR / "test" / f"machine-{machine_id}.txt", delimiter=",")
    label = np.loadtxt(SMD_DIR / "test_label" / f"machine-{machine_id}.txt", delimiter=",").reshape(-1)
    return {
        "dataset": "SMD",
        "machine": machine_id,
        "train": train,
        "test": test,
        "labels": label
    }

def load_asd_machine(machine_id: str):
    """Loads raw ASD machine data (omi-X.txt)."""
    train = np.loadtxt(ASD_DIR / "train" / f"omi-{machine_id}.txt", delimiter=",")
    test = np.loadtxt(ASD_DIR / "test" / f"omi-{machine_id}.txt", delimiter=",")
    label = np.loadtxt(ASD_DIR / "test_label" / f"omi-{machine_id}.txt", delimiter=",").reshape(-1)
    return {
        "dataset": "ASD",
        "machine": machine_id,
        "train": train,
        "test": test,
        "labels": label
    }
