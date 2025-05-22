#!/usr/bin/env python3

import os
import json
import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor
from . import prompts, common
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def sample_data_gen(hot_data: pd.DataFrame, 
                    dataset_name: str,
                    generation_tmp_home: str,
                    ml_model_home: str,
                    eval_metric: str, 
                    ml_model: str,
                    ml_model_shortname: str,
                    target: str, 
                    temperature: float, 
                    random_seed: int) -> pd.DataFrame:

    assert target in hot_data.columns, f"Target {target} not in data columns."
    
    # Load the sampled data if it exists to avoid recomputation.
    sampled_data_path = os.path.join(generation_tmp_home, f"sampled.csv")
    if os.path.exists(sampled_data_path):
        logger.info(f"Loading sampled data from {sampled_data_path}")
        return pd.read_csv(sampled_data_path)

    # Train or load the predictor.
    ml_task_spec = f"{eval_metric}-{ml_model}-{temperature}-{random_seed}"
    ml_model_path = os.path.join(ml_model_home, ml_task_spec)
    if os.path.exists(ml_model_path):
        logger.info(f"Loading predictor from {ml_model_path}")
        predictor = TabularPredictor.load(ml_model_path)
    else:
        predictor = TabularPredictor(
            label=target, 
            eval_metric=eval_metric,
            path=os.path.join(ml_model_path)).fit(
                train_data=hot_data,
                hyperparameters={ml_model_shortname: {}})

    # Compute the prediction probabilities.
    predict_prob = predictor.predict_proba(data=hot_data, model=ml_model)
    
    # Preprocessing: remove 0s to avoid log(0) errors.
    predict_prob = predict_prob.replace(0, 1e-2)

    # Append the class label to the prediction probabilities.
    predict_prob["class"] = hot_data[target]

    # Compute the cross-entropy loss for each tuple.
    predict_prob["loss"] = predict_prob.apply(
        lambda row: -np.log(row[row["class"]]), axis=1)

    # Weighted softmax.
    predict_prob["loss"] *= temperature
    predict_prob["softmax_loss"] =  np.exp(predict_prob["loss"]) / \
            np.sum(np.exp(predict_prob["loss"]))

    # Accept-reject sampling.
    np.random.seed(random_seed)
    random_indicators = np.random.rand(len(hot_data))
    random_indicators /= random_indicators.sum()
    tuple_probs = predict_prob["softmax_loss"].to_numpy()
    accept_vec = random_indicators < tuple_probs

    # Saved sampled data.
    if not os.path.exists(generation_tmp_home):
        os.makedirs(generation_tmp_home)
    sampled_data = hot_data[accept_vec]
    logger.info(f"Saving sampled data to {sampled_data_path}")
    sampled_data.to_csv(sampled_data_path, index=False)

    return sampled_data


def get_aggregation_operators(meta_data_path: str,
                              sampled_data: pd.DataFrame,
                              generation_tmp_home: str,
                              target: str,
                              aggregation_lower_bar: int,
                              llm: str,
                              api_key: str,
                              model_base_url: str) -> list:
    # Load the LLM cache if it exists.
    agg_operations_file = f"agg_operations-{llm}-{aggregation_lower_bar}.json"
    if os.path.exists(os.path.join(generation_tmp_home, agg_operations_file)):
        logger.info(f"Loading aggregation operations from {agg_operations_file}")
        with open(os.path.join(generation_tmp_home, agg_operations_file), "r") as f:
            agg_operations = json.load(f)
        return agg_operations

    # Load the metadata and sampled data.
    with open(meta_data_path, "r", encoding="utf-8") as f:
        metadata_str = f.read()
    data_samples_str = sampled_data.to_csv(index=False)
    
    # Columns that are available for aggregation.
    agg_columns = sampled_data.columns.tolist().remove(target)

    # Prepare the prompt for feature aggregation.
    agg_prompt = prompts.PROMPTS["FEAT_AGG"].format(
        metadata=metadata_str,
        data_samples=data_samples_str,
        target=target,
        min_length=aggregation_lower_bar,
        domain=str(agg_columns),
    )

    # Call the LLM for attribute aggregation.
    resp = common.chat(agg_prompt, llm, api_key, model_base_url)
    resp_content = resp.choices[0].message.content

    # Write the aggregation operations to a file.
    if not os.path.exists(generation_tmp_home):
        os.makedirs(generation_tmp_home)
    with open(os.path.join(generation_tmp_home, agg_operations_file), 
        "w", encoding="utf-8") as f:
        f.write(resp_content)

    return json.load(resp_content)


def transform(df: pd.DataFrame, 
              feature_specs: list,
              generation_tmp_home: str) -> pd.DataFrame:

    result_df = df.copy()

    # Transform for each feature spec.
    for spec in feature_specs:
        name = spec.get("name")
        lambda_str = spec.get("lambda")

        if not name or not lambda_str:
            logger.warning(f"Skipping invalid spec: {spec}")
            continue
        
        try:
            # Evaluate the lambda string safely
            func = eval(lambda_str, {"np": np, "pd": pd})
            
            # Apply the lambda function to the DataFrame
            result = func(df)
            
            # If the result is a valid Series, assign it to the result_df
            if isinstance(result, pd.Series):
                result_df[name] = result
                logger.info(f"Feature '{name}' added successfully.")
            else:
                logger.warning(f"Feature '{name}' did not return a Series.")
        
        except Exception as e:
            logger.warning(f"Failed to compute feature '{name}': {e}")
            continue

    # Persistency.
    if not os.path.exists(generation_tmp_home):
        os.makedirs(generation_tmp_home)
    result_df.to_csv(os.path.join(generation_tmp_home, "agg_data.csv"), index=False)
    
    return result_df
