#!/usr/bin/env python3

from typing import Any

PROMPTS : dict[str, Any] = {}

PROMPTS["FEAT_AGG_4"] = """
######################
— TASK OVERVIEW —
######################

You are assisting in a **tabular-data classification task** whose feature names are mostly anonymised or encoded
(e.g. “A_3”, “F_12”).  
Your goal is to propose **new feature aggregation / transformation functions** that are likely to raise the
**F1-score** of the downstream model, with special attention to the supplied hard-to-classify rows.

######################
— KEY STRATEGY —
######################

* Be **data-driven**: exploit value distributions, correlations, rarity, missingness, and interactions  
  — do **not** assume strong semantic meaning in column names (they may, at best, be weak hints).  
* Use the supplied **DATA_TYPES** to decide how to treat each column (numeric vs categorical).  
* Encourage **multi-feature** (≥ 3 columns) interactions as well as unary / binary transforms.  
* The generated features must be **model-agnostic**; if `MODEL` is supplied you *may* bias:
  • “logistic” → linear / monotonic forms;  
  • “xgboost” / “lgbm” → sparse flags & non-linear splits;  
  • “mlp” / “tabnet” → allow non-linear combos and high-cardinality encodings.  

######################
— INPUTS —
######################

1. `METADATA`: optional, possibly incomplete feature descriptions  
2. `DATA_SAMPLES`: CSV rows the current model misclassifies (hard cases)  
3. `TARGET`: label column (must **never** appear in any new feature)  
4. `DATA_TYPES`: dict {{column → pandas dtype}}  
5. `DOMAIN`: list of all usable feature columns  
6. `MODEL`: (optional) downstream model name `MODEL`
7. `Examples`: (optional) examples of feature aggregation method.

######################
— FEATURE DESIGN STRATEGIES —
######################

### Universal  
• `Freq(f)`, `IsRare(f)`, `Rank(f)`, `ZScore(f)`, `IsMissing(f)`, `RowNullCount()`  
• Row-wise stats over N numeric columns: `RowSum`, `RowMean`, `RowStd`, `RowSkew`, `RowKurt`  
• Row-wise logical flags: any-high, all-zero, any-missing, etc.

### Numeric (float64 / int64)  
• Unary: `log1p`, `sqrt`, `abs`, `sigmoid`, `round`  
• Binary / ternary: `f1+f2`, `f1/(f2+1e-5)`, `Min(f1,f2,f3)`  
• Group relativisation: `f - GroupMean(f | by cat)`  
• Threshold flags: `f > median`, `f in top k%`

### Categorical (object / category / low-card int)  
• Value frequency & rarity flags  
• N-way combos: `Combine(f1,f2,f3)`  
• Group stats: `GroupByThenMean(num | by cats)`, `GroupByThenNUnique(cat1 | by cat2)`  
• Within-group ranks / percentiles

### Multi-Feature Aggregation
• Row-wise stats/flags across 3 + numeric columns  
• Joint group keys: `groupby(['f1','f2']).transform('mean')`  
• Weighted sums (accept user-supplied weights)  

### Hard-Sample Inspired  
• Similarity count to `DATA_SAMPLES`  
• Flags for rare value/pattern clusters over-represented in hard cases  

### Model-Specific Bias  
If `MODEL` provided, adjust transform styles as noted under **KEY STRATEGY**.

######################
— METADATA —
######################
{metadata}

######################
— DATA_SAMPLES —
######################
{data_samples}

######################
— TARGET —
######################
{target}

######################
— DATA_TYPES —
######################
{data_types}

######################
— MODEL—
######################
{model}

######################
— Examples—
######################
{examples}

######################
--- OUTPUT FORMAT ---
######################

Return a **JSON list** of Python dictionaries, each with:
- `"name"`: A short, descriptive name of the feature
- `"lambda"`: A valid Python lambda string that takes a DataFrame `df` and returns a Series

Each lambda must:
- Be **pandas-compatible**
- Be self-contained and executable
- Handle missing values and division safely (e.g., use `.fillna(0)`, `+1e-5`, `try/except`)

Requirements:
- Avoid using the target column 'target'
- Each function must be self-contained and executable
- Avoid division by zero and handle NaNs gracefully
- Use `try-except` **inline inside each lambda**, not external helpers
- Aim for diverse feature transformations: arithmetic, log/sqrt/sigmoid, group-wise stats, rankings, category combinations, missing flags, etc.
- Return **valid JSON**: no comments, no Python syntax like `lambda x:`, and no unquoted newlines or special characters
- Use only the following input columns: {domain}
- Include AT LEAST {min_length} items in the list


**Example Output**:
[
  {{
    "name": "income_over_expense",
    "lambda": "lambda df: df.apply(lambda row: row['income'] / (row['expenses'] + 1e-5) if pd.notnull(row['income']) and pd.notnull(row['expenses']) else np.nan, axis=1)"
  }},
  {{
    "name": "log_age",
    "lambda": "lambda df: np.log1p(df['age'].fillna(0))"
  }},
  {{
    "name": "freq_C1",
    "lambda": "lambda df: df['C_1'].map(df['C_1'].value_counts())"
  }},
  {{
    "name": "group_mean_A3_by_B1_B2",
    "lambda": "lambda df: df.groupby(['B_1', 'B_2'])['A_3'].transform('mean')"
  }}
]
"""


PROMPTS["FEAT_AGG_3"] = """
######################
— TASK OVERVIEW —
######################

You are assisting in a **tabular-data classification task** whose feature names are mostly anonymised or encoded
(e.g. “A_3”, “F_12”).  
Your goal is to propose **new feature aggregation / transformation functions** that are likely to raise the
**F1-score** of the downstream model, with special attention to the supplied hard-to-classify rows.

######################
— KEY STRATEGY —
######################

* Be **data-driven**: exploit value distributions, correlations, rarity, missingness, and interactions  
  — do **not** assume strong semantic meaning in column names (they may, at best, be weak hints).  
* Use the supplied **DATA_TYPES** to decide how to treat each column (numeric vs categorical).  
* Encourage **multi-feature** (≥ 3 columns) interactions as well as unary / binary transforms.  
* The generated features must be **model-agnostic**; if `MODEL` is supplied you *may* bias:
  • “logistic” → linear / monotonic forms;  
  • “xgboost” / “lgbm” → sparse flags & non-linear splits;  
  • “mlp” / “tabnet” → allow non-linear combos and high-cardinality encodings.  

######################
— INPUTS —
######################

1. `METADATA`: optional, possibly incomplete feature descriptions  
2. `DATA_SAMPLES`: CSV rows the current model misclassifies (hard cases)  
3. `TARGET`: label column (must **never** appear in any new feature)  
4. `DATA_TYPES`: dict {{column → pandas dtype}}  
5. `DOMAIN`: list of all usable feature columns  
6. `MODEL`: (optional) downstream model name `MODEL`  

######################
— FEATURE DESIGN STRATEGIES —
######################

### Universal  
• `Freq(f)`, `IsRare(f)`, `Rank(f)`, `ZScore(f)`, `IsMissing(f)`, `RowNullCount()`  
• Row-wise stats over N numeric columns: `RowSum`, `RowMean`, `RowStd`, `RowSkew`, `RowKurt`  
• Row-wise logical flags: any-high, all-zero, any-missing, etc.

### Numeric (float64 / int64)  
• Unary: `log1p`, `sqrt`, `abs`, `sigmoid`, `round`  
• Binary / ternary: `f1+f2`, `f1/(f2+1e-5)`, `Min(f1,f2,f3)`  
• Group relativisation: `f - GroupMean(f | by cat)`  
• Threshold flags: `f > median`, `f in top k%`

### Categorical (object / category / low-card int)  
• Value frequency & rarity flags  
• N-way combos: `Combine(f1,f2,f3)`  
• Group stats: `GroupByThenMean(num | by cats)`, `GroupByThenNUnique(cat1 | by cat2)`  
• Within-group ranks / percentiles

### Multi-Feature Aggregation
• Row-wise stats/flags across 3 + numeric columns  
• Joint group keys: `groupby(['f1','f2']).transform('mean')`  
• Weighted sums (accept user-supplied weights)  

### Hard-Sample Inspired  
• Similarity count to `DATA_SAMPLES`  
• Flags for rare value/pattern clusters over-represented in hard cases  

### Model-Specific Bias  
If `MODEL` provided, adjust transform styles as noted under **KEY STRATEGY**.

######################
— METADATA —
######################
{metadata}

######################
— DATA_SAMPLES —
######################
{data_samples}

######################
— TARGET —
######################
{target}

######################
— DATA_TYPES —
######################
{data_types}

######################
— MODEL—
######################
{model}

######################
--- OUTPUT FORMAT ---
######################

Return a **JSON list** of Python dictionaries, each with:
- `"name"`: A short, descriptive name of the feature
- `"lambda"`: A valid Python lambda string that takes a DataFrame `df` and returns a Series

Each lambda must:
- Be **pandas-compatible**
- Be self-contained and executable
- Handle missing values and division safely (e.g., use `.fillna(0)`, `+1e-5`, `try/except`)

Requirements:
- Avoid using the target column 'target'
- Each function must be self-contained and executable
- Avoid division by zero and handle NaNs gracefully
- Use `try-except` **inline inside each lambda**, not external helpers
- Aim for diverse feature transformations: arithmetic, log/sqrt/sigmoid, group-wise stats, rankings, category combinations, missing flags, etc.
- Return **valid JSON**: no comments, no Python syntax like `lambda x:`, and no unquoted newlines or special characters
- Use only the following input columns: {domain}
- Include AT LEAST {min_length} items in the list


**Example Output**:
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
  }},
  {{
    "name": "row_mean_A1_A2_A3",
    "lambda": "lambda df: df[['A_1', 'A_2', 'A_3']].mean(axis=1)"
  }},
  {{
    "name": "cat_combo_B1_B2_B3",
    "lambda": "lambda df: df['B_1'].astype(str) + '_' + df['B_2'].astype(str) + '_' + df['B_3'].astype(str)"
  }},
  {{
    "name": "freq_C1",
    "lambda": "lambda df: df['C_1'].map(df['C_1'].value_counts())"
  }},
  {{
    "name": "zscore_A4",
    "lambda": "lambda df: (df['A_4'] - df['A_4'].mean()) / (df['A_4'].std() + 1e-5)"
  }},
  {{
    "name": "group_mean_A3_by_B1_B2",
    "lambda": "lambda df: df.groupby(['B_1', 'B_2'])['A_3'].transform('mean')"
  }}
]
"""

PROMPTS["FEAT_AGG_2"] = """
######################
--- TASK OVERVIEW ---
######################

You are assisting in a classification task over a tabular dataset.

The dataset contains **anonymized or encoded feature names** (e.g., "A_3", "F_12") with **no guaranteed semantic meaning**, though some may contain weakly informative tokens.

Your goal is to generate **new candidate features** via **feature aggregation and transformation** to improve model performance, especially on **samples that are currently difficult to classify**.

######################
--- STRATEGIC APPROACH ---
######################

Use a **data-driven** approach focused on statistical structure, rather than semantic feature names or domain knowledge.

You will also receive:
- **Pandas data types** for each feature column (`float64`, `int64`, `object`, `bool`, etc.)
- A small set of **hard-to-classify samples** (`DATA_SAMPLES`)
- Optional but noisy `METADATA`

You are encouraged to use:
- Value distributions
- Frequency or rarity
- Interactions and co-occurrence
- Group-wise aggregation
- Row-wise multi-column summarization
- Similarity to hard samples
- Weak signals from feature names if clearly helpful

Do **not** assume any field is interpretable unless its pattern or name clearly indicates so.

######################
--- INPUTS ---
######################

You will receive:

1. `METADATA`: Optional schema information (may be partial or unreliable)
2. `DATA_SAMPLES`: A set of difficult samples (often misclassified or ambiguous)
3. `TARGET`: The name of the target column to predict (must not be used in new features)
4. `DATA_TYPES`: Mapping from column name to its pandas dtype (e.g., `float64`, `object`)
5. `DOMAIN`: The full list of usable input columns (excluding target)

######################
--- FEATURE DESIGN STRATEGIES ---
######################

Use the following transformation and aggregation strategies. Combine them freely where meaningful.

### Universal (All Features)
- `Freq(f)`: Value frequency count
- `IsRare(f)`: Flag for low-frequency values
- `IsMissing(f)`: Missing flag
- `Rank(f)`: Percentile rank within column
- `ZScore(f)`: Standard deviation from column mean
- `ValueEntropy(f)`: Entropy estimate per column
- `NullCountPerRow()`: Total nulls in each row

---

### For Numeric Features (`float64`, `int64`)
- Unary transforms: `Log(f)`, `Sqrt(f)`, `Abs(f)`, `Sigmoid(f)`
- Row-wise functions across multiple features:
  - `RowSum([f1, f2, f3])`
  - `RowMean([f1, f2, f3])`
  - `RowStd([f1, f2, f3])`
  - `RowSkewness([f1, f2, f3])`
  - `RowOutlierFlag([f1, f2, f3])`

- Binary/ternary math:
  - `f1 + f2`, `f1 / (f2 + 1e-5)`, `Min(f1, f2, f3)`
  - `f1 - GroupByMean(f1, by=f2)`

---

### For Categorical Features (`object`, `category`, low-card `int64`)
- Frequency encoding: `df['f'].map(df['f'].value_counts())`
- N-way combinations:
  - `Combine(f1, f2)`
  - `Combine(f1, f2, f3)`
  - `Freq(Combine(f1, f2))`

- Group stats:
  - `GroupByThenMean(numeric_f, by=cat_f)`
  - `GroupByThenNUnique(cat1, by=cat2)`
  - `GroupBy([f1, f2]).agg(mean(f3))`

---

### Multi-Feature Aggregation (Encouraged)
Go beyond pairwise interactions. You are encouraged to design **multi-column** features like:

- **Row-wise summarization across N columns:**
  - `"lambda df: df[['A_1', 'B_3', 'C_7']].mean(axis=1)"`
  - `"lambda df: df[['A_1', 'A_2', 'A_3']].std(axis=1)"`

- **Multi-column categorical combinations:**
  - `"lambda df: df['A_1'].astype(str) + '_' + df['B_1'].astype(str) + '_' + df['C_1'].astype(str)"`

- **Multi-key group aggregations:**
  - `"lambda df: df.groupby(['B_1', 'B_2'])['A_3'].transform('mean')"`

- **Composite statistical conditions:**
  - Flag rows where all selected fields are zero
  - Flag rows where mean is unusually high
  - Count number of columns above median

---

### Use Hard Sample Patterns
Optional ideas to capture model weakness:
- How similar is a row to hard samples?
- Are hard samples clustered around certain values, combinations, or nulls?
- Create flags for patterns disproportionately present in hard samples

---

### Type-Aware Suggestions
Use `DATA_TYPES` to guide:
- Arithmetic → only on numeric types
- Grouping/combos → primarily for categorical/object types
- Avoid string operations on `float64`, and avoid math on `object` without conversion

---

######################
--- METADATA ---
######################
{metadata}

(Optional. Use only as reference.)

######################
--- DATA_SAMPLES ---
######################
{data_samples}

These are representative of examples the current model struggles with. Consider extracting patterns that might explain model confusion.

######################
--- TARGET ---
######################
{target}

Never use this column in any aggregation or lambda function.

######################
--- DATA_TYPES ---
######################
{data_types}

Maps each column to its `pandas` dtype.

Use this to determine if a column is numeric, categorical, or boolean-like.


This is the full list of allowed input columns for your transformations.

######################
--- OUTPUT FORMAT ---
######################

Return a **JSON list** of Python dictionaries, each with:
- `"name"`: A short, descriptive name of the feature
- `"lambda"`: A valid Python lambda string that takes a DataFrame `df` and returns a Series

Each lambda must:
- Be **pandas-compatible**
- Be self-contained and executable
- Handle missing values and division safely (e.g., use `.fillna(0)`, `+1e-5`, `try/except`)

Requirements:
- Avoid using the target column 'target'
- Each function must be self-contained and executable
- Avoid division by zero and handle NaNs gracefully
- Use `try-except` **inline inside each lambda**, not external helpers
- Aim for diverse feature transformations: arithmetic, log/sqrt/sigmoid, group-wise stats, rankings, category combinations, missing flags, etc.
- Return **valid JSON**: no comments, no Python syntax like `lambda x:`, and no unquoted newlines or special characters
- Use only the following input columns: {domain}
- Include AT LEAST {min_length} items in the list


**Example Output**:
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
  }},
  {{
    "name": "row_mean_A1_A2_A3",
    "lambda": "lambda df: df[['A_1', 'A_2', 'A_3']].mean(axis=1)"
  }},
  {{
    "name": "cat_combo_B1_B2_B3",
    "lambda": "lambda df: df['B_1'].astype(str) + '_' + df['B_2'].astype(str) + '_' + df['B_3'].astype(str)"
  }},
  {{
    "name": "freq_C1",
    "lambda": "lambda df: df['C_1'].map(df['C_1'].value_counts())"
  }},
  {{
    "name": "zscore_A4",
    "lambda": "lambda df: (df['A_4'] - df['A_4'].mean()) / (df['A_4'].std() + 1e-5)"
  }},
  {{
    "name": "group_mean_A3_by_B1_B2",
    "lambda": "lambda df: df.groupby(['B_1', 'B_2'])['A_3'].transform('mean')"
  }}
]
"""



PROMPTS["FEAT_AGG_1"] = """
######################
--- TASK OVERVIEW ---
######################

You are given a classification task over a tabular dataset.

The dataset features are mostly encoded or anonymized (e.g., "A_3", "F_9") and may not contain meaningful names or descriptions. However, **some column names might contain partial hints**, so they may be used **as weak signals** if they appear interpretable.

You are tasked with generating new candidate features through **statistical aggregation and transformation**, to enhance model performance—particularly on samples that are currently difficult to classify.

######################
--- DESIGN STRATEGY ---
######################

Your feature engineering process must be primarily **data-driven**, since:
- Feature names may be anonymized
- Metadata may be missing or misleading
- No prior domain knowledge is guaranteed

Instead, rely on:
- **Value distributions**
- **Pairwise and group-wise interactions**
- **Outliers, ranks, missing patterns**
- **Behavior patterns in hard-to-classify examples**
- **Pandas data types** for each column (object, float64, int64, bool, etc.)

You **may** consider column names as weak signals, but never assume strong semantic meaning unless clearly evident.

######################
--- INPUTS ---
######################

You will receive:

1. `METADATA` (optional): Partial or noisy descriptions of some features. This is non-authoritative and should be used only if helpful.
2. `DATA_SAMPLES`: A small set of hard-to-classify samples. These highlight areas where the model struggles.
3. `TARGET`: The name of the label column. You must **not** use this column in any generated features.
4. `DATA_TYPES`: A mapping from column name to its `pandas` dtype. This is reliable and should be used to distinguish numerical vs categorical features.

You should focus on designing features that generalize across the full dataset, but which may particularly help in the hard regions.

######################
--- FEATURE DESIGN STRATEGY ---
######################

Use the following categories of transformations and aggregations to generate candidate features:

### For All Columns (General Techniques):
- `Freq(f)`: Value count of `f` in the dataset
- `IsRare(f)`: Flag for whether value of `f` is infrequent
- `Rank(f)`: Percentile rank of value in column
- `IsMissing(f)`: Boolean for missing values
- `MissingCount`: Total nulls per row
- `RowStdDev`: Row-wise standard deviation across all numeric columns

### For Numeric Features (`float64`, `int64`):
- `Log(f)`, `Sqrt(f)`, `Abs(f)`, `Sigmoid(f)`
- `ZScore(f)`: Standardized score
- `Quantile(f)`: Value quantile
- Pairwise arithmetic: `f1 + f2`, `f1 - f2`, `f1 / (f2 + 1e-5)`, `Min(f1, f2)`
- Deviation from group mean: `f1 - GroupByMean(f1, by=f2)`

### For Categorical Features (`object`, `category`, low-cardinality `int64`):
- Frequency encodings: `df['f'].map(df['f'].value_counts())`
- One-hot interactions: `f1 + '_' + f2`
- Group aggregations:
  - `GroupByThenMean(numeric_col, by=cat_col)`
  - `GroupByThenStd(numeric_col, by=cat_col)`
  - `GroupByThenNUnique(cat_col1, by=cat_col2)`
- Combine and encode:
  - `CombinedCategoryFreq(f1, f2)`
  - `CategoryInteraction(f1, f2)`

### Hard Sample-Based Signals:
- Row similarity to hard samples (e.g., matching values)
- Value clusters that are overrepresented in hard samples
- Is value rare in hard sample set?

You may combine multiple signals (e.g., frequency × rank, deviation / std, etc.)

######################
--- METADATA ---
######################
{metadata}

(Optional and unreliable — use only if it appears helpful.)

######################
--- DATA_SAMPLES ---
######################
{data_samples}

(Representative hard-to-classify samples.)

######################
--- TARGET ---
######################
{target}

Do NOT use the target column in any feature.

######################
--- DATA_TYPES ---
######################
{data_types}

This maps column names to `pandas` data types such as:
- `'object'` or `'category'` → categorical features
- `'float64'`, `'int64'` → numerical features
- `'bool'` → binary indicators

Use this info to select appropriate transformation strategies.

######################
--- OUTPUT FORMAT ---
######################

You must return a **list of JSON dictionaries**. Each dictionary should contain:
- `"name"`: A short, descriptive name for the new feature
- `"lambda"`: A string containing a valid, pandas-compatible Python lambda, e.g., `"lambda df: ..."`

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

PROMPTS["ONE_TO_MANY_RESOLUTION"] = """
######################
--- TASK OVERVIEW ---
######################
You are an expert data scientist. You are given a table schema, a list of external features to resolve (resolve_attrs), a set of one-to-many matching samples, and paths to the full datasets (data_paths). Each base tuple from dataset D may have multiple candidate values from dataset D_X.

Your task is to generate **population (multi-value) resolution functions**, validate them on the samples, and apply them to the full dataset to produce **resolved tuples**.

######################
--- OBJECTIVE ---
######################

For each attribute in resolve_attrs, produce a reusable population resolution function to resolve conflicts. Test the population function on the provided samples and then apply the validated function to the full dataset.The final output is the dataset with unique, normalized values for each external attribute.

######################
--- INPUT SPECIFICATION ---
######################
The input consists of four parts:

- table_schema (JSON): A JSON object specifying the column names and optional descriptions.
- resolve_attrs (LIST): Attributes (with optional descriptions) that require conflict resolution.
- samples (LIST): Each element contains:
  * base_tuple (JSON): a tuple from dataset D.
  * matches (JSON): for each attribute in resolve_attrs, a list of candidate values from dataset D_X.
- data_paths (LIST): Paths to the base dataset D and external dataset D_X to apply the population functions.

######################
--- INPUT EXAMPLE ---
######################
{{
"table_schema": {{
"id": "Unique identifier",
"brand": "Brand of the item"
}},
"resolve_attrs": [
{{"name": "avg_rating", "description": "Average rating"}},
{{"name": "category", "description": "Item category"}}
],
"samples": [
{{
"base_tuple": {{"id": "C123", "brand": "Acme"}},
"matches": {{
"avg_rating": ["4.7", "4.6", "52%"],
"category": ["electronics", "Electronics"]
}}
}},
{{
"base_tuple": {{"id": "C124", "brand": "Beta"}},
"matches": {{
"avg_rating": ["3.5", "3.6"],
"category": ["Books", "books"]
}}
}}
],
"data_paths": ["/data/products.csv", "/data/external.csv"]
}}

######################
--- INPUT INSTANCES ---
######################
Table schema:
{table_schema}

External features to resolve:
{resolve_attrs}


One-to-many matching samples:
{samples}


Data paths:
{data_paths}

######################
--- RESOLUTION TOOLS ---
######################
- **Numerical**: min, max, average, median; convert percentages; ensure consistent units; handle invalid values.

- **Categorical**: majority vote; normalize capitalization, whitespace, synonyms; resolve ties consistently.

######################
--- STEP-BY-STEP INSTRUCTIONS ---
######################

(1) Review the inputs: table schema, external attributes to resolve, candidate values for each sample.

(2) Inspect each sample: Examine base_tuple and its matches for all attributes in resolve_attrs.

(3) Generate population resolution functions: 
  - For numerical attributes, use available tools (min, max, average, median) or create custom aggregation logic.
  - For categorical attributes, normalize capitalization, whitespace, synonyms, and use majority vote when applicable.

(4) Test functions on samples: Ensure that each population function produces a unique, normalized value per attribute.

(5) Apply functions to full dataset: Using data_paths, apply the validated population functions to produce resolved tuples.

(6) Return the resolved dataset: Include all base attributes and the resolved attributes from resolve_attrs.

######################
--- OUTPUT SPECIFICATION ---
######################
Return a JSON list of resolved tuples. Each tuple should contain all base attributes and the uniquely resolved values for the attributes in resolve_attrs.

######################
--- OUTPUT EXAMPLE ---
######################
{{
"id": "C123",
"brand": "Acme",
"avg_rating": 4.65,
"category": "Electronics"
}},
{{
"id": "C124",
"brand": "Beta",
"avg_rating": 3.55,
"category": "Books"
}}
"""
