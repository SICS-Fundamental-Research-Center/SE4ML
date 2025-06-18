#!/usr/bin/env python3

from typing import Any

PROMPTS : dict[str, Any] = {}

PROMPTS["FEAT_AGG"] = """
######################
--- TASK OVERVIEW ---
######################

You are given a classification task over a tabular dataset. Your goal is to enrich the dataset by proposing **feature aggregation functions** that may improve model performance—especially on hard-to-classify examples.

######################
--- INPUTS ---
######################

You will receive:
(1) METADATA (JSON): Describes the dataset and its features.
(2) DATA_SAMPLES (CSV): A small set of representative samples that are currently misclassified or hard to classify.
(3) TARGET: The target feature to be predicted.


######################
--- OUTPUTS ---
######################

You should return a **LIST** of pandas-compatible Python **lambda functions** (or expressions that can be `eval`ed), which take a pandas DataFrame `df` as input and return a new feature Series.


######################
--- STEP-BY-STEP INSTRUCTIONS ---
######################

1. **Understand the Task Context**
   - Extract the target feature from the `TARGET` input.
   - Determine whether this is a binary or multi-class classification task.

2. **Analyze the Schema**
   - Parse the `METADATA` to understand:
     * What the dataset is about.
     * Each attribute's data type and semantic meaning.
     * Any potential correlation with the target feature.

3. **Inspect the Hard Cases**
   - Analyze the provided `DATA_SAMPLES` and ask:
     * What patterns are missing that might explain poor classifier performance?
     * Are there latent signals that aggregation could help reveal?

4. **Design Aggregation Features**
   - Propose aggregation functions that could surface informative patterns. Base your suggestions on both general statistical utility and domain-specific insights.

   Suggested aggregation operators include:
   - **Unary Operators:**
     * `Freq(f)`: Frequency count of value in feature `f`
     * `Abs(f)`, `Log(f)`, `Sqrt(f)`, `Sigmoid(f)`, `Round(f)`, `Residual(f)`
   - **Binary Element-wise Combinations:**
     * `Min(f1, f2)`, `Max(f1, f2)`
     * `f1 + f2`, `f1 - f2`, `f1 * f2`, `f1 / f2`
   - **Group-based Aggregations:**
     * `GroupByThenMin(f, c)`: Minimum of `f` within each category of `c`
     * `GroupByThenMax(f, c)`: Maximum of `f` within each category of `c`
     * `GroupByThenMean(f, c)`: Mean of `f` within each category of `c`
     * `GroupByThenMedian(f, c)`: Median of `f` within each category of `c`
     * `GroupByThenStd(f, c)`: Standard deviation of `f` within each category of `c`
     * `GroupByThenRank(f, c)` (normalized to [0, 1])
   - **Categorical Combinations:**
     * `Combine(c1, c2)`: Join category values from `c1` and `c2`
     * `CombineThenFreq(c1, c2)`: Frequency of the combined category
     * `GroupByThenNUnique(c1, c2)`: Number of unique `c1` values within each `c2` category

   You may also define **custom aggregations** if they are likely to help the classifier.

5. **Return the Aggregation Functions**
   - Identify which features can be aggregated (excluding the target).
   - Select appropriate aggregation operators for each.
   - Optionally suggest which features are likely to benefit from aggregation.
   - Format your final output as a **LIST** of dicts of pandas-compatible functions (as described above).

######################
--- METADATA ---
######################
**Dataset Description**
{metadata}

**Attribute Description**
{meta_attrs}

######################
--- DATA_SAMPLES ---
######################
{data_samples}

######################
--- TARGET ---
######################
{target}

######################
--- OUTPUT FORMAT ---
######################

Please return a **LIST** of Python **dictionaries** in **JSON** format. Each dictionary must have:
- A `"name"` field for the feature name (string),
- A `"lambda"` field containing a pandas-compatible lambda function (as a **string**) that can be `eval`ed to compute a new feature Series from a DataFrame `df`.

Requirements:
- Avoid using the target column 'target'
- Each function must be self-contained and executable
- Avoid division by zero and handle NaNs gracefully
- Use `try-except` **inline inside each lambda**, not external helpers
- Aim for diverse feature transformations: arithmetic, log/sqrt/sigmoid, group-wise stats, rankings, category combinations, missing flags, etc.
- Return **valid JSON**: no comments, no Python syntax like `lambda x:`, and no unquoted newlines or special characters
- Use only the following input columns: {domain}
- Include AT LEAST {min_length} items in the list

--- Here's an example ---
[
  {{
    "name": "income_over_expense",
    "lambda": "lambda df: df.apply(lambda row: row['income'] / (row['expenses'] + 1e-5) if pd.notnull(row['income']) and pd.notnull(row['expenses']) else np.nan, axis=1)"
  }},
  {{
    "name": "disposable_income",
    "lambda": "lambda df: df['income'] - df['expenses']"
  }},
  {{
    "name": "log_age",
    "lambda": "lambda df: np.log1p(df['age'].fillna(0))"
  }},
  {{
    "name": "sigmoid_income",
    "lambda": "lambda df: 1 / (1 + np.exp(-df['income'].fillna(0)))"
  }},
  {{
    "name": "mean_income_by_occ",
    "lambda": "lambda df: df.groupby('occupation')['income'].transform('mean')"
  }},
  {{
    "name": "median_age_by_edu",
    "lambda": "lambda df: df.groupby('education_level')['age'].transform('median')"
  }},
  {{
    "name": "occ_edu_combo",
    "lambda": "lambda df: df['occupation'].astype(str) + '-' + df['education_level'].astype(str)"
  }},
  {{
    "name": "pct_rank_exp_by_occ",
    "lambda": "lambda df: df.groupby('occupation')['expenses'].rank(pct=True)"
  }},
  {{
    "name": "income_missing_flag",
    "lambda": "lambda df: df['income'].isna().astype(int)"
  }}
]

Output:
"""


PROMPTS["SUGGEST"] = """
######################
--- TASK OVERVIEW ---
######################

You are an expert data scientist. Your task is to enrich the schema of a base tabular dataset by identifying candidate features that can improve performance on a downstream classification task.

######################
--- OBJECTIVE ---
######################
Rank the **candidate features** by their potential to improve classification performance if added to the base dataset.

######################
--- INPUTS ---
######################

You will receive:
(1) BASE_METADATA (JSON): Describes the features currently used in the classification model.
(2) CANDIDATE_FEATURES (LIST): New features not included in the base dataset.
(3) SAMPLED_DATA (CSV): A small set of hard-to-classify or misclassified samples that include both base and candidate features.
(4) PREVIOUS_SELECTED_FEATURES_AND_ACCURACY (CSV): The features selected in previous iterations along with their classification accuracy.
(5) TARGET_FEATURE (STRING): The name of the classification label.

######################
--- INSTRUCTIONS (REASON STEP-BY-STEP) ---
######################
1. **Understand the Dataset**
   - a. Use the metadata to understand the semantics and types of base features.
   - b. Identify the candidate features and their types from the sampled data.

2. **Evaluate Informative Value**
   For each candidate feature:
   - a. Examine its correlation or mutual information with the target.
   - b. Consider its ability to differentiate samples that are currently misclassified.
   - c. Assess whether the feature provides novel information beyond what is already captured in the base features (redundancy check).

3. **Rank Features**
   Based on the above analysis, rank the candidate features from most to least useful. Justify top choices with observations from the data.

######################
--- BASE_METADATA ---
######################
**Dataset Desctiption**
{metadata}

**Attribute Desctiption**
{meta_attrs}

######################
--- CANDIDATE_FEATURES ---
######################
{domain}

######################
--- SAMPLED_DATA ---
######################
{data_samples}

######################
--- PREVIOUS_SELECTED_FEATURES_AND_ACCURACY ---
######################
{atts_accs}

######################
--- TARGET_FEATURE ---
######################
{target}



######################
--- OUTPUT SPECIFICATION ---
######################
Return a **LIST** of candidate features in **JSON** format, ordered by their importance to improve the downstream classification task. 

NOTE: Only candidate features are allowed to be returned. Do **NOT** return any base features. Recall the candidate features:
{domain}

--- Here's an example ---
[
  "user_engagement_score",
  "recent_transaction_type",
  "geo_cluster_id"
]

Only return the list. Do not include explanations or extra text.


Output:
"""

