#!/usr/bin/env python3

import os
import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor
import openai
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def sample_data_gen(hot_data: pd.DataFrame, dataset_name: str,
                    sampled_data_path: str, project_root: str,
                    eval_metric: str, downstream_model: str,
                    downstream_model_shortname: str,
                    target: str, temperature: float, 
                    random_seed: int) -> pd.DataFrame:
    
    if os.path.exists(sampled_data_path):
        logger.info(f"Loading sampled data from {sampled_data_path}")
        return pd.read_csv(sampled_data_path)

    assert target in hot_data.columns, f"Target {target} not in data columns."

    task_spec = f"{dataset_name}-{eval_metric}-{downstream_model}-{temperature}-{random_seed}"
    
    # Train or load the predictor.
    if os.path.exists(os.path.join(project_root, f"src/AutogluonModels/{task_spec}")):
        logger.info(f"Loading predictor from {task_spec}")
        predictor = TabularPredictor.load(
            os.path.join(project_root, f"src/AutogluonModels/{task_spec}"))
    else:
        predictor = TabularPredictor(
            label=target, 
            eval_metric=eval_metric,
            path=os.path.join(project_root, f"src/AutogluonModels/{task_spec}")).fit(
                train_data=hot_data,
                hyperparameters={downstream_model_shortname: {}})

    # Compute the prediction probabilities.
    predict_prob = predictor.predict_proba(data=hot_data, model=downstream_model)
    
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

    sampled_data = hot_data[accept_vec]
    logger.info(f"Saving sampled data to {sampled_data_path}")
    sampled_data.to_csv(sampled_data_path, index=False)

    return sampled_data


def chat(prompt: str, model: str, api_key: str, model_base_url: str) -> str:
    client = openai.OpenAI(api_key=api_key, base_url=model_base_url)
    return client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        extra_body={"enable_thinking": False},
        stream=False,
    )


def apply_feature_lambdas(df: pd.DataFrame, feature_specs: list) -> pd.DataFrame:

    result_df = df.copy()
    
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
    
    return result_df



