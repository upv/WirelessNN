"""Compatibility imports for existing laboratory callers.

New code should import the stage it needs directly. Numerical processing lives in
receiver.py; dataset, training and evaluation each own their writer-lock scope.
"""

from mimo64_lab.configuration import (
    check_spec,
    initialize,
    rows_with_split,
    specification,
)
from mimo64_lab.dataset import generate, load_sample, manifest, save_npz
from mimo64_lab.evaluation import evaluate
from mimo64_lab.model import build_model
from mimo64_lab.receiver import channel_error_energy, equalize, estimate, losses
from mimo64_lab.training import train

__all__ = [
    "check_spec",
    "initialize",
    "rows_with_split",
    "specification",
    "generate",
    "load_sample",
    "manifest",
    "save_npz",
    "evaluate",
    "build_model",
    "channel_error_energy",
    "equalize",
    "estimate",
    "losses",
    "train",
]
