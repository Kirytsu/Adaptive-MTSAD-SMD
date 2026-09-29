import numpy as np
from pathlib import Path
from tsad.config import DATA_DIR

SMD_DIR = DATA_DIR / "SMD"
ASD_DIR = DATA_DIR / "ASD"

def _parse_interp(file_path: Path) -> list[dict]:
    """Parses ground truth feature interpretation labels."""
    segs = []
    if not file_path.exists(): return segs
    with open(file_path, "r") as f:
        for line in f:
            try:
                t, d = line.strip().split(":")
                ts, te = map(int, t.split("-"))
                dims = [int(x) for x in d.split(",") if x.strip()]
                segs.append({"t_start": ts, "t_end": te, "dims": dims})
            except: continue
    return segs

def load_smd_machine(machine_id: str):
    """Loads raw SMD machine data from .txt files."""
    train = np.loadtxt(SMD_DIR / "train" / f"machine-{machine_id}.txt", delimiter=",")
    test = np.loadtxt(SMD_DIR / "test" / f"machine-{machine_id}.txt", delimiter=",")
    label = np.loadtxt(SMD_DIR / "test_label" / f"machine-{machine_id}.txt", delimiter=",").reshape(-1)
    interp = _parse_interp(SMD_DIR / "interpretation_label" / f"machine-{machine_id}.txt")
    return {
        "dataset": "SMD", 
        "machine": machine_id, 
        "train": train, 
        "test": test, 
        "labels": label, 
        "interp": interp
    }

def load_asd_machine(machine_id: str):
    """Loads raw ASD machine data (omi-X.txt)."""
    train = np.loadtxt(ASD_DIR / "train" / f"omi-{machine_id}.txt", delimiter=",")
    test = np.loadtxt(ASD_DIR / "test" / f"omi-{machine_id}.txt", delimiter=",")
    label = np.loadtxt(ASD_DIR / "test_label" / f"omi-{machine_id}.txt", delimiter=",").reshape(-1)
    interp = _parse_interp(ASD_DIR / "interpretation_label" / f"omi-{machine_id}.txt")
    return {
        "dataset": "ASD", 
        "machine": machine_id, 
        "train": train, 
        "test": test, 
        "labels": label, 
        "interp": interp
    }
