#!/usr/bin/env python3

import os
import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor
import openai

import warnings
warnings.filterwarnings("ignore")

def get_representative_data(data_hot: pd.DataFrame, data_test: pd.DataFrame, 
                            eval_metric: str, target: str, 
                            temperature: float, random_seed: int) -> list:
    # TODO: Specify the model used by the predictor.
    downstream_model = 'XGBoost'

    assert target in data_hot.columns, f"Target {target} not in data columns."

    predictor = TabularPredictor(label=target, eval_metric=eval_metric).fit(data_hot)
    predict_probs = predictor.predict_proba_multi(data_hot)
    predict_prob = predict_probs[downstream_model]
    
    # Preprocessing: remove 0s to avoid log(0) errors.
    epsilon = 1e-2
    predict_prob = predict_prob.replace(0, epsilon)

    # Append the class label to the prediction probabilities.
    predict_prob["class"] = data_hot[target]

    # Compute the cross-entropy loss for each tuple.
    predict_prob["loss"] = predict_prob.apply(
        lambda row: -np.log(row[row["class"]]), axis=1)

    # Weighted softmax.
    predict_prob["loss"] *= temperature
    predict_prob["softmax_loss"] =  np.exp(predict_prob["loss"]) / \
            np.sum(np.exp(predict_prob["l oss"]))

    # Accept-reject sampling.
    np.random.seed(random_seed)
    random_indicators = np.random.rand(len(data_hot))
    random_indicators /= random_indicators.sum()
    tuple_probs = predict_prob["softmax_loss"].to_numpy()
    accept_vec = random_indicators < tuple_probs

    return data_hot[accept_vec]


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
            print(f"Skipping invalid spec: {spec}")
            continue
        
        try:
            # Evaluate the lambda string safely
            func = eval(lambda_str, {"np": np, "pd": pd})
            
            # Apply the lambda function to the DataFrame
            result = func(df)
            
            # If the result is a valid Series, assign it to the result_df
            if isinstance(result, pd.Series):
                result_df[name] = result
                print(f"[Info] Feature '{name}' added successfully.")
            else:
                print(f"[Warning] Feature '{name}' did not return a Series.")
        
        except Exception as e:
            print(f"[Error] Failed to compute feature '{name}': {e}")
            continue
    
    return result_df

