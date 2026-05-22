#!/usr/bin/env python3

import openai
from typing import List
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.preprocessing import StandardScaler
import re
import json
import logging
import warnings
from . import SEParams

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class AggregationOperator(BaseModel):
    name: str
    lambda_: str = Field(..., alias="lambda")

"""
The following classes are compatible with pydantic 1.X.
"""
# class AggregationResponse(BaseModel):
#     __root__: List[AggregationOperator]

# class LLMSuggestionResponse(BaseModel):
#     __root__: List[str]


"""
The following two classes are compatible with pydantic 2.X.
"""
from pydantic import RootModel
class AggregationResponse(RootModel[List[AggregationOperator]]):
    pass
class LLMSuggestionResponse(RootModel[List[str]]):
    pass


def extract_json_list(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            json_str = match.group(0)
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
    raise ValueError("No valid JSON array found in the response.")


def chat(prompt: str, 
         model: str, 
         api_key: str, 
         model_base_url: str, 
         seed: int,
         response_class: str="default") -> str:

    print(f"Using model: {model}")
    response_format = {"type": "text"}
    if model in [
        "Qwen3-32B", 
        "Qwen3-235B-A22B", 
        "qwen3-max", 
        "/ssd_data/models/Qwen3.5-4B",
        "/ssd_data/models/Qwen3.5-35B-A3B-FP8",
        ]:
        if response_class == "agg_ops":
            response_format = {"type": "json_object"}
        elif response_class == "llm_suggestion":
            response_format = {"type": "json_object"}
        else:
            raise ValueError(f"Unsupported response class: {response_class}")

    elif model in [
        "o4-mini", 
        "/public/llama3-8b-instruct/", 
        "/public/qwen-2-1.5B/", 
        # "/ssd_data/models/Qwen3.5-4B"
    ]:
        if response_class == "agg_ops":
            response_format = AggregationResponse
        elif response_class == "llm_suggestion":
            response_format = LLMSuggestionResponse
        else:
            raise ValueError(f"Unsupported response class: {response_class}")



    client = openai.OpenAI(api_key=api_key, base_url=model_base_url)

    if model in [
        "/ssd_data/models/Qwen3.5-4B",
        "/ssd_data/models/Qwen3.5-35B-A3B-FP8",
    ]:
        temperature = 0.8
    else:
        temperature = 0.0

    if type(response_format) is dict:
        return client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            seed=seed,
            extra_body={"enable_thinking": False},
            temperature=temperature,
            response_format=response_format
        )
    elif issubclass(response_format, BaseModel):
        return client.beta.chat.completions.parse(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            seed=seed,
            extra_body={"enable_thinking": False},
            temperature=0.0,
            response_format=response_format
        )
    else:
        raise ValueError(f"Unsupported response format: {response_format}")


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

def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all column names are valid strings (no special chars)"""
    df.columns = [
        str(c).replace(" ", "_").replace("(", "_").replace(")", "_").replace("*", "star")
        for c in df.columns
    ]
    return df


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

            # if unique_vals <= params.num_bins:
            #     logger.info(f"Skipping binning for '{col}' due to low unique value count ({unique_vals}).")
            #     continue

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
