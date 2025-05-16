#!/usr/bin/env python3

import os
import yaml
from pathlib import Path

from enricher import EnricherOpenFE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SE_ROOT = os.path.join(PROJECT_ROOT, "src")


if __name__ == "__main__":

    # Load configurations.
    with open(os.path.join(SE_ROOT, "config.yaml"), "r") as config_file:
        config = yaml.safe_load(config_file)

    target = config.get("DATASET_POOL").get(config.get("DATASET")).get("Target")
    selection_budget = config.get("SELECTION_BUDGET")
    metric = config.get("EVAL_METRIC")

    config_path = os.path.join(SE_ROOT, "config.yaml")
    enricher_openfe = EnricherOpenFE(config_path=config_path)

    enricher_openfe.data_init()
    pre_model, pre_score = enricher_openfe.pre_eval()
    enricher_openfe.enrich()
    post_model, post_score = enricher_openfe.post_eval()

    enrich_gain = post_score - pre_score

    print(f"Pre-model: {pre_model}, Pre-score: {pre_score}")
    print(f"Post-model: {post_model}, Post-score: {post_score}")
    print(f"Improvement: {enrich_gain}")
