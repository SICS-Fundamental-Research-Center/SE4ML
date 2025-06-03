#!/usr/bin/env python3

import os
import json
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from autogluon.tabular import TabularPredictor
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_selector as selector
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import KFold
from . import prompts, common
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class SEParams:

    def __init__(self, config_path: str) -> None:
        with open(config_path, "r") as config_file:
            self.config = yaml.safe_load(config_file)
        
        """
        Runtime parameters for SE4ML.
        """
        # Common parameters.
        self.PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
        self.random_seed = self.config.get("RANDOM_SEED")
        
        # Dataset parameters.
        self.dataset_name = self.config.get("DATASET")
        self.data_file = self.config.get("DATASET_POOL") \
                                    .get(self.dataset_name) \
                                    .get("DATA_FILE")
        self.metadata_file = self.config.get("DATASET_POOL") \
                                    .get(self.dataset_name) \
                                    .get("METADATA_FILE")
        self.data_home = os.path.join(self.PROJECT_ROOT, "data", self.dataset_name)
        self.dataset_path = os.path.join(self.data_home, self.data_file)
        self.metadata_path = os.path.join(self.data_home, self.metadata_file)
        self.target = self.config.get("DATASET_POOL") \
                                 .get(self.dataset_name) \
                                 .get("Target")

        # LLM parameters.
        self.llm_model = self.config.get("LLM_MODEL")
        self.llm_api_key_envir = self.config.get("LLM_MODEL_POOL") \
                                            .get(self.llm_model) \
                                            .get("API_KEY_ENVIR")
        self.llm_api_key = os.environ.get(self.llm_api_key_envir)
        self.llm_base_url = self.config.get("LLM_MODEL_POOL") \
                                       .get(self.llm_model) \
                                       .get("BASE_URL")

        # ML parameters.
        self.ml_model_home = os.path.join(self.PROJECT_ROOT, "src/AutogluonModels")
        self.n_random_forest_estimators = self.config.get("N_RANDOM_FOREST_ESTIMATORS")
        self.test_ratio = self.config.get("TRAIN_RATIO")   # test / (train + test)
        self.valid_ratio = self.config.get("VALID_RATIO")  # valid / train
        self.eval_metric = self.config.get("EVAL_METRIC")
        self.num_folds = self.config.get("NUM_FOLDS")
        self.ml_model = self.config.get("ML_MODEL")
        self.ml_model_shortname = self.config.get("ML_MODEL_POOL") \
                                             .get(self.ml_model) \
                                             .get("SHORTNAME")

        # Generation parameters.
        self.generation_home = os.path.join(self.data_home, "generation")
        self.gen_sampling_temperature = self.config.get("GEN_SAMPLING_TEMPERATURE")
        self.prefiltering_epsilon = self.config.get("PREFILTERING_EPSILON")
        self.aggregation_lower_bar = self.config.get("AGGREGATION_LOWER_BAR")
        self.selection_budget = self.config.get("SELECTION_BUDGET")

        self.gen_sampled_data_file = os.path.join(
            self.generation_home, (
            f"sampled_{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}.csv"
        ))
        self.gen_sampling_ml_model_path = os.path.join(
            self.ml_model_home,
            self.dataset_name, 
            "generation", (
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}"
        ))
        self.gen_agg_ops_file = os.path.join(
            self.generation_home, (
            f"agg_operations_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}.json"
        ))
        self.gen_agg_data_name = os.path.join(
            self.generation_home, (
            f"agg_data_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}"
        ))
        self.gen_prefiltering_file = os.path.join(
            self.generation_home, (
            f"prefilter_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.prefiltering_epsilon}_{self.selection_budget}.json"
        ))
        self.gen_qualified_hot_data_file = os.path.join(
            self.generation_home, (
            f"qualified_aug_hot_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.prefiltering_epsilon}_{self.selection_budget}.csv"
        ))
        self.gen_qualified_test_data_file = os.path.join(
            self.generation_home, (
            f"qualified_aug_test_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.prefiltering_epsilon}_{self.selection_budget}.csv"
        ))

        # Selection parameters.
        self.selection_home = os.path.join(self.data_home, "selection")
        self.rf_suggestion_budget = self.config.get("RANDOM_FOREST_SUGGESTION_BUDGET")
        self.llm_suggestion_budget = self.config.get("LLM_SUGGESTION_BUDGET")
        self.sel_max_sample_size = self.config.get("SEL_MAX_SAMPLE_SIZE")

        self.sel_sample_name = os.path.join(
            self.selection_home, (
            f"sel_sample_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}"
        ))
        self.sel_llm_suggestion_name = os.path.join(
            self.selection_home, (
            f"sel_llm_suggestion_"
            f"{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.llm_suggestion_budget}"
        ))
        self.sel_rf_suggestion_name = os.path.join(
            self.selection_home, (
            f"sel_rf_suggestion_"
            f"{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.rf_suggestion_budget}"
        ))
        self.sel_eval_model_name = os.path.join(
            self.ml_model_home, 
            self.dataset_name,
            "selection", (
            f"{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.rf_suggestion_budget}_"
            f"{self.llm_suggestion_budget}"
        ))
        self.sel_data_hot_aug = os.path.join(
            self.selection_home, (
            f"data_hot_aug_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.rf_suggestion_budget}_"
            f"{self.llm_suggestion_budget}.csv"
        ))
        self.sel_data_test_aug = os.path.join(
            self.selection_home, (
            f"data_test_aug_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.rf_suggestion_budget}_"
            f"{self.llm_suggestion_budget}.csv"
        ))


def generation(hot_data: pd.DataFrame, 
               test_data: pd.DataFrame,
               params: SEParams) -> (list, pd.DataFrame, pd.DataFrame):
    """
    Generate new features and populate the hot and test data with them.

    Input:
        - hot_data: SE4ML-visible data. It contains training and validation parts.
        - test_data: User-visible data. It's only involved in the population phase.
        - params: Runtime parameters.
    Output:
        - qualified_candidates: List of qualified candidate features.
        - qualified_aug_data_hot: Hot data with new features.
        - qualified_aug_data_test: Test data with new features.
    """

    base_features, cand_features = hot_data.columns.tolist(), []

    # 1. Data sampling.
    sampled_set = sample_data_gen(
        hot_data=hot_data, 
        params=params
    )

    # 2. TODO: External feature extraction.

    # 3. Feature aggregation.
    agg_ops = get_aggregation_operators(
        sampled_data=sampled_set, 
        params=params
    )

    # 4. Data population.
    qualified_aug_data_hot, agg_feats_hot = transform(
        df=hot_data, 
        feature_specs=agg_ops, 
        tag="hot",
        params=params
    )
    qualified_aug_data_test, agg_feats_test = transform(
        df=test_data, 
        feature_specs=agg_ops, 
        tag="test",
        params=params
    )
    assert agg_feats_hot == agg_feats_test, (
        f"The aggregated features for hot and test data do not match: "
        f"{agg_feats_hot} != {agg_feats_test}"
    )
    cand_features.extend(agg_feats_hot)

    # 5. Feature prefiltering.
    qualified_candidates = perfilter(
        df=qualified_aug_data_hot,
        base_features=base_features,
        cand_features=cand_features,
        params=params
    )
    qualified_aug_data_hot.drop(
        columns=list(set(cand_features) - set(qualified_candidates)), inplace=True
    )
    qualified_aug_data_hot.reset_index(drop=True, inplace=True)
    qualified_aug_data_hot.to_csv(
        params.gen_qualified_hot_data_file, index=False
    )
    logger.info(
        f"Saved qualified augmented hot data to {params.gen_qualified_hot_data_file}."
    )
    qualified_aug_data_test.drop(
        columns=list(set(cand_features) - set(qualified_candidates)), inplace=True
    )
    qualified_aug_data_test.reset_index(drop=True, inplace=True)
    qualified_aug_data_test.to_csv(
        params.gen_qualified_test_data_file, index=False
    )
    logger.info(
        f"Saved qualified augmented test data to {params.gen_qualified_test_data_file}."
    )

    return qualified_candidates, qualified_aug_data_hot, qualified_aug_data_test


def selection(qualified_aug_data_hot: pd.DataFrame, 
              qualified_aug_data_test: pd.DataFrame,
              base_feats: list,
              selection_pool: list,
              params: SEParams) -> (pd.DataFrame, pd.DataFrame):
    
    """
    Select features from the qualified candidates.
    
    Input:
        - hot_data: SE4ML-visible data. It contains training and validation parts.
        - test_data: User-visible data. It's only involved in the population phase.
        - selection_pool: List of qualified candidate features.
        - params: Runtime parameters.
    Output:
        - data_hot_aug: Hot data with selected features.
        - data_test_aug: Test data with selected features.
    """

    # Integrity checks.
    assert len(selection_pool) >= params.selection_budget, (
        f"The number of qualified candidates {len(selection_pool)} "
        f"is less than the selection budget {params.selection_budget}."
    )

    selected_feats = []
    loss_table = None
    iter_num, prev_acc = 0, 0

    while len(selected_feats) < params.selection_budget:
        # 1. Sample data.
        sampled_set = sample_data_sel(
            hot_data=qualified_aug_data_hot,
            loss_table=loss_table,
            iter_num=iter_num,
            params=params
        )

        # 2. Feature suggestion.
        suggested_feats = feature_suggestion(
            iter_num=iter_num,
            data_sample=sampled_set,
            candidate_feats=selection_pool,
            params=params
        )

        # 3. Monolithic selection.
        selected_feature, acc, loss_series = feature_selection(
            iter_num=iter_num,
            prev_acc=prev_acc,
            qualified_aug_data=qualified_aug_data_hot,
            current_view=base_feats+selected_feats,
            suggested_candidates=suggested_feats,
            params=params
        )

        # 4. Update the loss table.
        if loss_table is None:
            loss_table = pd.DataFrame({
                "avg": 0.0,
                "loss": loss_series,
            })
        else:
            loss_table["avg"] = \
                (loss_table["avg"] * iter_num + loss_series) / (iter_num + 1)
            loss_table["loss"] = loss_series
        
        # 5. Update the selected features.
        selected_feats.append(selected_feature)
        selection_pool.remove(selected_feature)
        logger.info(f"Iteration {iter_num}: Selected feature: {selected_feature}, Accuracy: {acc}")
        logger.info(f"Iteration {iter_num}: Selection pool: {selection_pool}")

        iter_num += 1
    
    # Project the selected features onto the hot and test data.
    data_hot_aug = qualified_aug_data_hot[base_feats + selected_feats]
    data_test_aug = qualified_aug_data_test[base_feats + selected_feats]

    # Save the selected features
    data_hot_aug.to_csv(
        params.sel_data_hot_aug, index=False
    )
    logger.info(
        f"Saved selected features to hot data augmentation file: {params.sel_data_hot_aug}"
    )
    data_test_aug.to_csv(
        params.sel_data_test_aug, index=False
    )
    logger.info(
        f"Saved selected features to test data augmentation file: {params.sel_data_test_aug}"
    )
    return data_hot_aug, data_test_aug


"""
Generation phase:
"""

def sample_data_gen(hot_data: pd.DataFrame, 
                    params: SEParams) -> pd.DataFrame:
    logger.info("Starting data generation...")

    # Integrety checks.
    assert params.target in hot_data.columns, \
        f"Target {params.target} not in data columns."
    
    # Load the sampled data if it exists to avoid recomputation.
    if os.path.exists(params.gen_sampled_data_file):
        logger.info(f"Loading sampled data from {params.gen_sampled_data_file}")
        return pd.read_csv(params.gen_sampled_data_file)

    # Train or load the predictor.
    if os.path.exists(params.gen_sampling_ml_model_path):
        logger.info(f"Loading predictor from {params.gen_sampling_ml_model_path}")
        predictor = TabularPredictor.load(params.gen_sampling_ml_model_path)
    else:
        predictor = TabularPredictor(
            label=params.target, 
            eval_metric=params.eval_metric,
            path=params.gen_sampling_ml_model_path).fit(
                train_data=hot_data,
                hyperparameters={params.ml_model_shortname: {}})

    # Compute the prediction probabilities.
    predict_prob = predictor.predict_proba(data=hot_data, model=params.ml_model)
    
    # Preprocessing: remove 0s to avoid log(0) errors.
    predict_prob = predict_prob.replace(0, 1e-2)

    # Append the class label to the prediction probabilities.
    predict_prob["class"] = hot_data[params.target]

    # Compute the cross-entropy loss for each tuple.
    predict_prob["loss"] = predict_prob.apply(
        lambda row: -np.log(row[row["class"]]), axis=1)

    # Weighted softmax.
    predict_prob["loss"] *= params.gen_sampling_temperature
    predict_prob["softmax_loss"] =  np.exp(predict_prob["loss"]) / \
            np.sum(np.exp(predict_prob["loss"]))

    # Accept-reject sampling.
    np.random.seed(params.random_seed)
    random_indicators = np.random.rand(len(hot_data))
    random_indicators /= random_indicators.sum()
    tuple_probs = predict_prob["softmax_loss"].to_numpy()
    accept_vec = random_indicators < tuple_probs
    sampled_data = hot_data[accept_vec]
    sampled_data.reset_index(drop=True, inplace=True)

    # Saved sampled data.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    logger.info(f"Saving sampled data to {params.gen_sampled_data_file}")
    sampled_data.to_csv(params.gen_sampled_data_file, index=False)

    return sampled_data


def get_aggregation_operators(sampled_data: pd.DataFrame,
                              params: SEParams) -> list:
    logger.info("Starting feature aggregation...")
    
    # Load the LLM cache if it exists.
    if os.path.exists(params.gen_agg_ops_file):
        logger.info(f"Loading aggregation operations from {params.gen_agg_ops_file}")
        with open(params.gen_agg_ops_file, "r") as f:
            agg_operations = json.load(f)
        return agg_operations

    # Load the metadata and sampled data.
    with open(params.metadata_path, "r", encoding="utf-8") as f:
        metadata_str = f.read()
    data_samples_str = sampled_data.to_csv(index=False)
    
    # Columns that are available for aggregation.
    agg_columns = sampled_data.columns.tolist().remove(params.target)

    # Prepare the prompt for feature aggregation.
    agg_prompt = prompts.PROMPTS["FEAT_AGG"].format(
        metadata=metadata_str,
        data_samples=data_samples_str,
        target=params.target,
        min_length=params.aggregation_lower_bar,
        domain=str(agg_columns),
    )

    # Call the LLM for attribute aggregation.
    resp = common.chat(prompt=agg_prompt, 
                       model=params.llm_model, 
                       api_key=params.llm_api_key, 
                       model_base_url=params.llm_base_url,
                       seed=params.random_seed,
                       response_format={"type": "json_object"})
    resp_content = resp.choices[0].message.content

    # Write the aggregation operations to a file.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    with open(params.gen_agg_ops_file, "w", encoding="utf-8") as f:
        f.write(resp_content)

    return json.loads(resp_content)


def transform(df: pd.DataFrame, 
              feature_specs: list,
              tag: str,
              params: SEParams) -> (pd.DataFrame, list):
    
    aug_file_name = f"{params.gen_agg_data_name}_{tag}.csv"
    # Load the aggregated data if it exists to avoid recomputation.
    if os.path.exists(aug_file_name):
        logger.info(f"Loading aggregated data from {aug_file_name}")
        gen_agg_data = pd.read_csv(aug_file_name)
        new_features = list(set(gen_agg_data.columns) - set(df.columns))
        return gen_agg_data, new_features

    result_df = df.copy()
    new_features = []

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
                new_features.append(name)
                logger.info(f"Feature '{name}' added successfully.")
            else:
                logger.warning(f"Feature '{name}' did not return a Series.")
        
        except Exception as e:
            logger.warning(f"Failed to compute feature '{name}': {e}")
            continue

    # Store the aggregated data.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    result_df.to_csv(aug_file_name, index=False)
    logger.info(f"Saved aggregated data to {aug_file_name}")
    
    return result_df, new_features


def compute_mi(df: pd.DataFrame,
               feature: str,
               target: str) -> float:

    def mi_cat_cat(cat_x: pd.Series, cat_y: pd.Series) -> float:
        return mutual_info_score(cat_x.astype("category").cat.codes, 
                                 cat_y.astype("category").cat.codes)
    
    def mi_num_cat(num_x: pd.Series, cat_y: pd.Series) -> float:
        return mutual_info_classif(
            num_x.values.reshape(-1, 1),
            cat_y.astype("category").cat.codes,
            discrete_features=False  # feature is numerical
        )[0]

    def mi_num_num(num_x: pd.Series, num_y: pd.Series) -> float:
        return mutual_info_regression(
            num_x.values.reshape(-1, 1), 
            num_y.values, 
            discrete_features=False
        )[0]

    assert feature in df.columns, f"Feature {feature} not in data columns."
    assert target in df.columns, f"Target {target} not in data columns."


    # Determine the type of variables.
    feature_type, target_type = "cat", "cat"
    if pd.api.types.is_numeric_dtype(df[feature]):
        n_unique = df[feature].nunique(dropna=False)
        # TODO: The determination of categorical variables is hardcoded here.
        if n_unique >= 20 and n_unique / len(df) >= 0.05:
            feature_type = "num"
    if pd.api.types.is_numeric_dtype(df[target]):
        n_unique = df[target].nunique(dropna=False)
        # TODO: The determination of categorical variables is hardcoded here.
        if n_unique >= 20 and n_unique / len(df) >= 0.05:
            target_type = "num"
    
    
    # Compute the mutual information.
    if feature_type == "cat" and target_type == "cat":
        return mi_cat_cat(df[feature], df[target])
    elif feature_type == "num" and target_type == "num":
        return mi_num_num(df[feature], df[target])
    elif feature_type == "num" and target_type == "cat":
        return mi_num_cat(df[feature], df[target])
    elif feature_type == "cat" and target_type == "num":
        return mi_num_cat(df[target], df[feature])
    else:
        raise ValueError(f"Unsupported feature/target types: {feature_type}, {target_type}")
        

def compute_cmi(df: pd.DataFrame, 
                feature: str,
                target: str,
                cond: list) -> float:

    """
    CMI(feature; target | cond) :=
        MI(feature; target) - 
        1/|cond| * sum_{c in cond} MI(feature; c)

    This is an approximation and can be negative.
    """

    cmi = compute_mi(df=df, feature=feature, target=target)
    bias = 0
    for c in cond:
        bias += compute_mi(df=df, feature=feature, target=c)
    bias /= len(cond)
    cmi -= bias

    return cmi


def perfilter(df: pd.DataFrame,
              base_features: list,
              cand_features: list,
              params: SEParams) -> list:
    logger.info("Starting feature prefiltering...")

    # Load the prefiltered features if it exists to avoid recomputation.
    if os.path.exists(params.gen_prefiltering_file):
        logger.info(f"Loading prefiltered features from {params.gen_prefiltering_file}")
        with open(params.gen_prefiltering_file, "r") as f:
            return json.load(f)

    assert len(cand_features) >= params.selection_budget, \
        f"Number of candidate features {len(cand_features)} should be greater than selection budget {params.selection_budget}."
    assert params.target in df.columns, \
        f"Target {params.target} not in data columns."

    qualified_features = []
    top_m_cmis = []
    top_m_avg_cmi = None

    while True:
        # Compute the candidate with the highest CMI with the target.
        highest_cmi, best_feat = -np.inf, None
        for feat in cand_features:
            cond = base_features + qualified_features
            cmi = compute_cmi(df=df, feature=feat, target=params.target, cond=cond)
            if cmi > highest_cmi:
                highest_cmi = cmi
                best_feat = feat
        assert best_feat is not None, "No candidate feature found."

        if len(qualified_features) <= params.selection_budget:
            # Select the greatest feature.
            qualified_features.append(best_feat)
            top_m_cmis.append(highest_cmi)
            cand_features.remove(best_feat)
            logger.info(f"Picked candidate feature: {best_feat}, CMI: {highest_cmi}")

            # Compute the average CMI of the top m features.
            if len(top_m_cmis) == params.selection_budget:
                top_m_avg_cmi = np.mean(top_m_cmis)
            continue
        
        # When the selection budget is reached, check the return condition.
        if highest_cmi >= top_m_avg_cmi / params.prefiltering_epsilon:
            qualified_features.append(best_feat)
            cand_features.remove(best_feat)
            logger.info(f"Selected candidate feature: {best_feat}, CMI: {highest_cmi}")
        else:
            logger.info(f"Prefiltering terminated with qualified features: {str(qualified_features)}")
            break


    # Save the qualified features.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    with open(params.gen_prefiltering_file, "w", encoding="utf-8") as f:
        json.dump(qualified_features, f)
    logger.info(f"Saved qualified attributes to {params.gen_prefiltering_file}")


    return qualified_features


"""
Selection phase:
"""

def sample_data_sel(hot_data: pd.DataFrame, 
                    loss_table: pd.DataFrame,
                    iter_num: int,
                    params: SEParams) -> pd.DataFrame:
    """
    The loss_table is either None or a DataFrame with 
      the loss of each tuple in each evaluation round.

    The loss_table contains two columns:
      - loss: the current round loss.
      - avg: the average loss across all previous rounds.
    """

    sampled_data_path = f"{params.sel_sample_name}_{iter_num}.csv"
    
    # Accept-reject sampling.
    np.random.seed(params.random_seed)
    random_indicators = np.random.rand(len(hot_data))
    random_indicators /= random_indicators.sum()
    loss = None

    if loss_table is None:
        logger.info(
            "Employ uniform sampling since the loss table is"
            "not yet initialized.")
        loss = np.full(len(hot_data), 1 / len(hot_data))
    else:
        """
        p(t) := (exp(l_i(t) + AVG(l(t)))) /
                sum_{t' in D} exp(l_i(t') + AVG(l(t')))
        """
        # Compute softmax loss.
        # TODO: Discss whether to include a temperature parameter.
        loss_table['score'] = np.exp(loss_table['loss'] + loss_table['avg'])
        sum_score = loss_table['score'].sum()
        loss = loss_table['score'] / sum_score

        # Update average loss.
        loss_table['avg'] = \
            (loss_table['avg'] * (iter_num - 1) + loss_table['loss']) / iter_num
    

    accept_vec = random_indicators < loss

    # Data sampling.
    sampled_data = hot_data[accept_vec]
    # Clip the sampled data to fit the max sample size.
    if len(sampled_data) > params.sel_max_sample_size:
        sampled_data = sampled_data.sample(n=params.sel_max_sample_size, random_state=params.random_seed)

    if not os.path.exists(params.selection_home):
        os.makedirs(params.selection_home)
    sampled_data.to_csv(sampled_data_path, index=False)
    logger.info(f"Saved sampled data to {sampled_data_path}")

    return sampled_data


def suggest_by_random_forest(iter_num: int,
                             data_sample: pd.DataFrame,
                             candidate_feats: list,
                             params: SEParams
                            #  target: str,
                            #  random_seed: int,
                            #  n_random_forest_estimators: int,
                            #  random_forest_budget: int,
                            #  selection_tmp_home: int
                             ) -> list:
    # Load the RF cache if it exists.
    rf_suggestion_file = f"{params.sel_rf_suggestion_name}_{iter_num}.json"
    if os.path.exists(rf_suggestion_file):
        logger.info("Loading RF suggested features from cache.")
        with open(rf_suggestion_file, "r") as f:
            return json.load(f)[:params.rf_suggestion_budget]

    assert params.target in data_sample.columns, f"Target {params.target} not in data columns."
    assert len(candidate_feats) >= params.rf_suggestion_budget, \
        f"Number of candidate features {len(candidate_feats)} should be greater than random forest budget {params.rf_suggestion_budget}."
    for feat in candidate_feats:
        assert feat in data_sample.columns, f"Candidate feature {feat} not in data columns."
    
    # Construct the data and label.
    X = data_sample.copy().drop(columns=[params.target])
    y = pd.Series(data_sample[params.target])

    # Split the dataset.
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=params.random_seed)

    # Define column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), selector(dtype_exclude="object")),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), selector(dtype_include="object")),
        ]
    )
    
    # Create a pipeline
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("clf", RandomForestClassifier(random_state=params.random_seed))
    ])
    
    # Fit the model
    pipeline.fit(X_train, y_train)

    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = pipeline.named_steps["clf"].feature_importances_
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    # Select top features based on importance.
    ranked_features = importance_df['Feature'].tolist()
    selected_features, idx = [], 0

    for ranked_feat in ranked_features:
        if ranked_feat[5:] in candidate_feats:
            selected_features.append(ranked_feat[5:])
    assert len(selected_features) >= params.rf_suggestion_budget, \
        f"Number of selected features {len(selected_features)} should be greater than random forest budget {params.rf_suggestion_budget}."

    # Save the selected features to a JSON file.
    if not os.path.exists(params.selection_home):
        os.makedirs(params.selection_home)
    with open(rf_suggestion_file, "w", encoding="utf-8") as f:
        json.dump(selected_features, f)

    return selected_features[:params.rf_suggestion_budget]


def suggest_by_llm(iter_num: int,
                   data_sample: pd.DataFrame,
                   candidate_feats: list,
                   params: SEParams) -> list:
    # Load the LLM cache if it exists.
    llm_suggestion_file = f"{params.sel_llm_suggestion_name}_{iter_num}.json"
    if os.path.exists(llm_suggestion_file):
        logger.info("Loading LLM suggested features from cache.")
        with open(llm_suggestion_file, "r") as f:
            return json.load(f)[:params.llm_suggestion_budget]

    # Load the metadata and the sampled data.
    with open(params.metadata_path, "r", encoding="utf-8") as f:
        metadata_str = f.read()
    data_samples_str = data_sample.to_csv(index=False)

    # Prepare the prompt for feature suggestion.
    suggestion_prompt = prompts.PROMPTS["SUGGEST"].format(
        metadata=metadata_str,
        data_samples=data_samples_str,
        target=params.target,
        domain=str(candidate_feats),
    )

    resp = common.chat(prompt=suggestion_prompt, 
                       model=params.llm_model, 
                       api_key=params.llm_api_key, 
                       model_base_url=params.llm_base_url,
                       seed=params.random_seed,
                       response_format={"type": "json_object"})

    resp_content = resp.choices[0].message.content

    # Write the aggregation operatoins to a file.
    if not os.path.exists(params.selection_home):
        os.makedirs(params.selection_home)
    with open(llm_suggestion_file, "w", encoding="utf-8") as f:
        f.write(resp_content)

    return json.loads(resp_content)[:params.llm_suggestion_budget]


def feature_suggestion(iter_num: int,
                       data_sample: pd.DataFrame,
                       candidate_feats: list,
                       params: SEParams) -> list:
    rf_suggested_features = suggest_by_random_forest(
        iter_num=iter_num,
        data_sample=data_sample,
        candidate_feats=candidate_feats,
        params=params
    )
    logger.info(f"Iteration {iter_num}: RF suggested features: {rf_suggested_features}")

    llm_suggested_features = suggest_by_llm(
        iter_num=iter_num,
        data_sample=data_sample,
        candidate_feats=candidate_feats,
        params=params
    )

    logger.info(f"Iteration {iter_num}: LLM suggested features: {llm_suggested_features}")

    return list(set(rf_suggested_features).union(set(llm_suggested_features)))


def feature_selection(iter_num: int,
                      prev_acc: float,
                      qualified_aug_data: pd.DataFrame,
                      current_view: list,
                      suggested_candidates: list,
                      params: SEParams) -> (str, float, pd.Series):

    # Initialize the KFold.
    kf = KFold(n_splits=params.num_folds, shuffle=True, random_state=params.random_seed)
    
    acc_threshold, selected_feature, loss_series = prev_acc, None, None
    for cand_feat in suggested_candidates:
        assert cand_feat in qualified_aug_data.columns, \
            f"Candidate feature {cand_feat} not in qualified augmented data columns."
        
        # Project the qualified_aug_data.
        train_data = qualified_aug_data[current_view + [cand_feat]]
        
        # Perform k-fold validation.
        scores, losses = [], []
        for fold, (train_idx, val_idx) in enumerate(kf.split(train_data)):
            logger.info(f"Processing fold {fold + 1}/{params.num_folds} in iteraton {iter_num} for feature {cand_feat}")
            
            train_df = train_data.iloc[train_idx]
            val_df = train_data.iloc[val_idx]
            
            model_path = f"{params.sel_eval_model_name}_{iter_num}_{fold}_{cand_feat}"
            if os.path.exists(model_path):
                logger.info(f"Loading predictor from {model_path}")
                predictor = TabularPredictor.load(model_path)
            else:
                predictor = TabularPredictor(
                    label=params.target,
                    eval_metric=params.eval_metric,
                    path=model_path,
                ).fit(
                    train_data=train_df,
                    hyperparameters={params.ml_model_shortname: {}})
            performance = predictor.evaluate(val_df)
            scores.append(performance[params.eval_metric])

            # Collect its loss.
            predict_prob = predictor.predict_proba(data=val_df, model=params.ml_model)
            predict_prob = predict_prob.replace(0, 1e-2)
            predict_prob["class"] = val_df[params.target]
            predict_prob["idx"] = val_idx
            predict_prob["loss"] = predict_prob.apply(
                lambda row: -np.log(row[row["class"]]), axis=1
            )
            predict_prob["softmax_loss"] = np.exp(predict_prob["loss"]) / \
                np.sum(np.exp(predict_prob["loss"]))
            losses.append(predict_prob)
        
        current_round_acc = np.mean(scores)
        if current_round_acc <= acc_threshold:
            logger.info(f"Adding {cand_feat} dose not improve the accuracy: {current_round_acc} < {acc_threshold}")
            continue
        
        acc_threshold = current_round_acc
        selected_feature = cand_feat
        
        # Stack losses vertically.
        stacked_losses = \
            pd.concat(losses, axis=0, ignore_index=True).sort_values(by="idx", ascending=True).reset_index(drop=True)
        assert (stacked_losses["idx"] == stacked_losses.index).all(), f"Invalid data split of cross validation."

        loss_series = stacked_losses["softmax_loss"]

    logger.info(f"In iter {iter_num}, we pick {selected_feature} with accuracy {acc_threshold}")
    return (selected_feature, acc_threshold, loss_series)
