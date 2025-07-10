#!/usr/bin/env python3

import openai
import pandas as pd
import numpy as np
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.preprocessing import StandardScaler
import logging
import warnings
from . import SEParams

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def chat(prompt: str, 
         model: str, 
         api_key: str, 
         model_base_url: str, 
         seed: int,
         response_format: object={"type": "text"}) -> str:
    client = openai.OpenAI(api_key=api_key, base_url=model_base_url)
    return client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        extra_body={"enable_thinking": False},
        stream=False,
        seed=seed,
        response_format=response_format
    )


def series_fillna(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        series = series.replace("*", 0)
        series = series.replace([np.inf, -np.inf], 0)
        series = series.fillna(0)
    else:
        series = series.replace("*", "NA")
        series = series.fillna("NA")
    return series


def fillna(data: pd.DataFrame) -> pd.DataFrame:
    for col in data.columns:
        data[col] = series_fillna(data[col])
    return data


def encode_categorical(data: pd.DataFrame) -> pd.DataFrame:
    categorical_features = list(data.select_dtypes(exclude=["number"]))
    for feat in categorical_features:
        data[feat] = data[feat].astype("category")
        data[feat] = data[feat].cat.codes
        data[feat] = data[feat].astype("category")
    return data


def binning(data: pd.DataFrame,
            params: SEParams) -> pd.DataFrame:

    numeric_features = list(data.select_dtypes(include=["number"]))
    if params.target in numeric_features:
        numeric_features.remove(params.target)
    for k in params.pk:
        if k in numeric_features:
            numeric_features.remove(k)

    if numeric_features:
        # Standardization
        scaler = StandardScaler()
        data[numeric_features] = scaler.fit_transform(data[numeric_features])

        # Adaptive binning based on unique values and skewness
        for col in numeric_features:
            unique_vals = data[col].nunique()
            skew = data[col].skew()

            if unique_vals <= params.num_bins:
                logger.info(f"Skipping binning for '{col}' due to low unique value count ({unique_vals}).")

                data[col] = data[col].astype("category")
                data[col] = data[col].cat.codes
                data[col] = data[col].astype("category")

                continue

            if abs(skew) < 0.5:
                bin_count = int(params.num_bins * 0.5)
            elif abs(skew) < 1.5:
                bin_count = int(params.num_bins * 0.7)
            else:
                bin_count = params.num_bins

            try:
                discretizer = KBinsDiscretizer(n_bins=bin_count, encode='ordinal', strategy='quantile')
                binned = discretizer.fit_transform(data[[col]]).astype(int).flatten()
                data[col] = binned
                logger.info(f"Binned feature '{col}' updated in-place (bins={bin_count}, skew={skew:.2f})")
            except Exception as e:
                logger.warning(f"Binning failed for feature '{col}': {e}")
                raise e
    
    return data
