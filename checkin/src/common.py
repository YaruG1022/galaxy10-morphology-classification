"""Shared paths, constants and helpers for the Galaxy10 DECaLS check-in run."""
import json
import os
import random
from pathlib import Path

import numpy as np

PROJ = Path(os.environ.get("PROJ", "/weka/data/lab/yan/zijian/575"))
RAW_H5 = PROJ / "data/raw/Galaxy10_DECals_NoDuplicated.h5"
PROC = PROJ / "data/processed"
FEAT = PROJ / "features"
RES = PROJ / "results"
FIG = PROJ / "figures"

SEED = 42
K = 10
CLASS_NAMES = [
    "Disturbed",
    "Merging",
    "Round Smooth",
    "In-between Round Smooth",
    "Cigar-Shaped Smooth",
    "Barred Spiral",
    "Unbarred Tight Spiral",
    "Unbarred Loose Spiral",
    "Edge-on without Bulge",
    "Edge-on with Bulge",
]
# Short names for crowded axes (still names, not numbers)
CLASS_SHORT = [
    "Disturbed",
    "Merging",
    "Round Sm.",
    "In-betw. Round Sm.",
    "Cigar Sm.",
    "Barred Sp.",
    "Unbarred Tight Sp.",
    "Unbarred Loose Sp.",
    "Edge-on no Bulge",
    "Edge-on w/ Bulge",
]


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_json(p):
    with open(p) as f:
        return json.load(f)


def save_json(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)


def load_splits():
    return load_json(PROC / "splits.json")


def eval_indices(split: str, final: bool = False):
    """Indices to evaluate on. The test split is locked unless --final is given."""
    if split == "test" and not final:
        raise RuntimeError(
            "Refusing to evaluate on the TEST split without --final. "
            "All check-in numbers must come from the validation split."
        )
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split {split!r}")
    return np.asarray(load_splits()[split], dtype=np.int64)


def add_split_args(parser):
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--final", action="store_true",
                        help="required to touch the test split (NOT used in the check-in run)")
    return parser
