#!/usr/bin/env python3

import os
import yaml
from pathlib import Path

from enricher import EnricherOpenFE
from utils import exp_utils

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SE_ROOT = os.path.join(PROJECT_ROOT, "src")


if __name__ == "__main__":

    config_path = os.path.join(SE_ROOT, "config.yaml")
    exp_utils.eval_enrich(model="openfe", config_path=config_path)
