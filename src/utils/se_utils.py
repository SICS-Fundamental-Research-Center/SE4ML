#!/usr/bin/env python3

import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor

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
            np.sum(np.exp(predict_prob["loss"]))

    # Accept-reject sampling.
    np.random.seed(random_seed)
    random_indicators = np.random.rand(len(data_hot))
    random_indicators /= random_indicators.sum()
    tuple_probs = predict_prob["softmax_loss"].to_numpy()
    accept_vec = random_indicators < tuple_probs

    return data_hot[accept_vec]

