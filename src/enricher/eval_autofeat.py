import os
from sklearn.model_selection import train_test_split
from autotda.autofeat_class import TDA
import time
from autogluon.tabular import TabularPredictor
import pandas as pd
import re
from pathlib import Path


dataset_configs = [
    {
        "repo": "eyemove",
        "base_table": "table_0_0",
        "target": "label",
    },
    {
        "repo": "bioresponse",
        "base_table": "table_0_0",
        "target": "target",
    },
    {
        "repo": "jannis",
        "base_table": "table_0_0",
        "target": "class",
    },
    {
        "repo": "miniboone",
        "base_table": "table_0_0",
        "target": "signal",
    },
    {
        "repo": "school",
        "base_table": "base",
        "target": "class",
    },
    {
        "repo": "Tmall-50k",
        "base_table": "discretized",
        "target": "label",
    },
    {
        "repo": "Tmall-full",
        "base_table": "discretized",
        "target": "label",
    },
    {
        "repo": "InstaCart",
        "base_table": "order_products__train",
        "target": "reordered",
    },
]


repos, results, durs = [], [], []

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


for dataset_config in dataset_configs:

    try:
        tda = TDA(repository_location=os.path.join(PROJECT_ROOT, "data", "autofeat"))

        repo = dataset_config["repo"]
        base_table = dataset_config["base_table"]
        target = dataset_config["target"]

        tda.set_base_table(base_table=f"{repo}/{base_table}.csv", target_column=f"{target}")
        tda.set_dataset_repository(dataset_repository=[f"{repo}"])


        start_time = time.time()
        augmented_table = tda.augment_dataset(algorithm="LR")
        end_time = time.time()

        


        best_result = tda.get_best_result()
        repos.append(repo)
        results.append(best_result.accuracy)
        durs.append(end_time - start_time)
        print(best_result)
        print(f"Time taken for augmentation: {end_time - start_time:.2f} seconds")
    except Exception as e:
        print(f"Error processing dataset {repo}: {e}")
        repos.append(repo)
        results.append(0.0)
        durs.append(0.0)


report_df = pd.DataFrame({
    "repo": repos,
    "accuracy": results,
    "time": durs
})

print(report_df)

report_df.to_csv("report.csv")




