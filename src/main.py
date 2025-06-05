#!/usr/bin/env python3

import os
import yaml
from pathlib import Path
import logging
from utils import exp_utils

logging.basicConfig(
    level=logging.INFO,
    format= '[%(asctime)s] {%(pathname)s:%(lineno)d} %(levelname)s - %(message)s',
    datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SE_ROOT = os.path.join(PROJECT_ROOT, "src")


if __name__ == "__main__":

    config_path = os.path.join(SE_ROOT, "config.yaml")
    exp_config_path = os.path.join(SE_ROOT, "exp_config.yaml")
    exp_utils.eval_enrich(model="se", 
                          config_path=config_path,
                          exp_config_path=exp_config_path)
