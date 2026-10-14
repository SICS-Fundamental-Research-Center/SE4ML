#!/usr/bin/env python3

import datetime
import os
import subprocess
import time
import pandas as pd
import logging
import yaml
import itertools
from enricher import (
    EnricherZero,
    EnricherSE, 
    EnricherOpenFE,
    EnricherAutofeatPip,
    EnricherAutofeat,
    EnricherRaft,
    EnricherFeatAug,
    EnricherGANBLR,
    EnricherMTR,
    EnricherCAAFE,
    EnricherFeaturePilot,
    EnricherMetam,
    EnricherSEwoAggregation,
    EnricherSEwoExtraction,
    EnricherSEwoLLM,
    EnricherSEwoLLMSuggestion,
    EnricherSEwoRFSuggestion,
    EnricherSEwoSampleGen,
    EnricherSEwoSampleSel,
    EnricherSEwExpertAggregation,
    EnricherSEwoGenerationPhase,
    EnricherSEwoSelectionPhase,
    EnricherSEwoSample,
    EnricherSERandSample,
)


logger = logging.getLogger(__name__)

def exp_config_enum(exp_config_path: str) -> dict:
    with open(exp_config_path, "r") as config_file:
        config = yaml.safe_load(config_file)

    config_enums = {}
    
    for exp_item in config.get("EXP_QUEUE"):
        item_spec = config.get("EXP_POOL").get(exp_item)
        spec_keys = item_spec.keys()
        spec_values = item_spec.values()
        val_enums = itertools.product(*spec_values)
        spec_enums = [
            dict(zip(spec_keys, val_enum)) for val_enum in val_enums
        ]
        config_enums[exp_item] = spec_enums

    return config_enums



def config_inject(default_config: dict, inject_entries: dict) -> dict:
    config = default_config.copy()
    for k, v in inject_entries.items():
        assert k in default_config, f"Key {k} not found in default config."
        config[k] = v
    return config


def eval_enrich(config_path: str, 
                exp_config_path: str) -> None:
    
    with open(config_path, "r") as config_file:
        default_config = yaml.safe_load(config_file)
    
    config_enums = exp_config_enum(exp_config_path=exp_config_path)

    model_dict = {
        "zero": EnricherZero,
        "openfe": EnricherOpenFE,
        "autofeat_pip": EnricherAutofeatPip,
        "autofeat": EnricherAutofeat,
        "se": EnricherSE,
        "raft": EnricherRaft,
        "feataug": EnricherFeatAug,
        "ganblr": EnricherGANBLR,
        "mtr": EnricherMTR,
        "caafe": EnricherCAAFE,
        "featurepilot": EnricherFeaturePilot,
        "metam": EnricherMetam,
        "se_wo_agg": EnricherSEwoAggregation,
        "se_wo_ext": EnricherSEwoExtraction,
        "se_wo_llm": EnricherSEwoLLM,
        "se_wo_llm_suggestion": EnricherSEwoLLMSuggestion,
        "se_wo_rf": EnricherSEwoRFSuggestion,
        "se_wo_sample_gen": EnricherSEwoSampleGen,
        "se_wo_sample_sel": EnricherSEwoSampleSel,
        "se_w_expert_agg": EnricherSEwExpertAggregation,
        "se_wo_gen_phase": EnricherSEwoGenerationPhase,
        "se_wo_sel_phase": EnricherSEwoSelectionPhase,
        "se_wo_sample": EnricherSEwoSample,
        "se_rand_sample": EnricherSERandSample,
    }

    for exp_item, exp_enums in config_enums.items():
        exp_records = {
            "pre_score": [],
            "post_score": [],
            "improvement": [],
            "time": [],
            "spec": [],
        }
        for exp_enum in exp_enums:
            # Cleanup the exp environment.
            cleanup_cmd = "make clr"

            try:
                subprocess.run(
                    cleanup_cmd,
                    shell=True,
                    check=True,
                )
            except subprocess.CalledProcessError as e:
                raise e

            exp_signature = '_'.join(str(v) for v in exp_enum.values())
            injected_config = config_inject(
                default_config=default_config,
                inject_entries=exp_enum
            )

            enricher = model_dict[injected_config["BASELINE"]](config=injected_config)

            try:
                enricher.data_init()
                start_time = time.time()
                enricher.enrich()
                end_time = time.time()
                pre_score = enricher.pre_eval(method=injected_config["BASELINE"])
                post_score = enricher.post_eval(method=injected_config["BASELINE"])

                improvement = (post_score - pre_score)
                exp_records["pre_score"].append(f"{pre_score:.4f}")
                exp_records["post_score"].append(f"{post_score:.4f}")
                exp_records["improvement"].append(f"{improvement:.4f}")
                exp_records["time"].append(f"{end_time - start_time:.2f}")
                exp_records["spec"].append(exp_signature)

                enricher.report()
            except Exception as e:
                raise e
                exp_records["pre_score"].append("0.0")
                exp_records["post_score"].append("0.0")
                exp_records["improvement"].append("0.0")
                exp_records["time"].append("0.0")
                exp_records["spec"].append(exp_signature)
    

        exp_df = pd.DataFrame(exp_records)
        if not os.path.exists("exp_report"):
            os.makedirs("exp_report")
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_df.to_csv(f"exp_report/{exp_signature}_{timestamp}.csv", index=False)
        logger.info(
            f"Experiment {exp_item} completed. "
            f"Results:\n{exp_df}"
        )
