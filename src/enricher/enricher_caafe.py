#!/usr/bin/env python3

import os
import sys
import pandas as pd
import numpy as np
import functools
import warnings
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path

# Add CAAFE to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(os.path.join(PROJECT_ROOT, 'third_party', 'CAAFE'))

# NumPy compatibility
if not hasattr(np, 'warnings'):
    np.warnings = warnings

from .enricher_base import EnricherBase

class EnricherCAAFE(EnricherBase):

    def __init__(self, config: dict) -> None:
        super().__init__(config=config)

        # Configure API for CAAFE
        self._setup_caafe_api()

    def _setup_caafe_api(self):
        """Setup API configuration for CAAFE"""
        # Get API configuration from config.yaml
        llm_config = self.config.get("LLM_MODEL_POOL", {}).get("Qwen3-235B-A22B", {})
        api_key_env = llm_config.get("API_KEY_ENVIR", "BLSC_API_KEY")
        base_url = llm_config.get("BASE_URL", "https://llmapi.blsc.cn/v1/")

        # Configure environment variables
        os.environ['OPENAI_API_KEY'] = os.getenv(api_key_env, '')
        os.environ['OPENAI_API_BASE'] = base_url

        # Patch OpenAI for Qwen models
        try:
            import openai

            original_openai_init = openai.OpenAI.__init__
            @functools.wraps(original_openai_init)
            def patched_init(self, *args, **kwargs):
                kwargs['base_url'] = base_url
                kwargs['api_key'] = os.getenv(api_key_env, '')
                return original_openai_init(self, *args, **kwargs)

            openai.OpenAI.__init__ = patched_init

            original_create = openai.OpenAI().chat.completions.create
            @functools.wraps(original_create)
            def patched_create(*args, **kwargs):
                if 'model' in kwargs and 'Qwen' in kwargs['model']:
                    kwargs['seed'] = 42
                    kwargs['temperature'] = 0.5
                    # Fix enable_thinking parameter for Qwen models
                    kwargs['extra_body'] = {'enable_thinking': False}
                return original_create(*args, **kwargs)

            openai.OpenAI().chat.completions.create = patched_create
        except ImportError:
            print("Warning: OpenAI not available for CAAFE API patching")

    def enrich(self) -> None:
        assert self.data_hot is not None, "data_hot is None. Please call data_init() first."
        assert self.data_test is not None, "data_test is None. Please call data_init() first."
        assert self.target in self.data_hot.columns, f"Target {self.target} not in data_hot columns."

        if len(self.base_schema) > 1:
            # In this case, the data schema is not empty (contains at least one feature besides the target).
            # Project the data_hot and data_test to the base schema.
            self.data_hot = self.data_hot[self.base_schema]
            self.data_test = self.data_test[self.base_schema]

        # Implement CAAFE feature engineering
        try:
            # Import CAAFE after API setup
            from caafe import CAAFEClassifier

            print(f"🚀 Starting CAAFE enrichment for dataset: {self.dataset}")
            print(f"📊 Base schema features: {len(self.base_schema)-1}")  # -1 for target
            print(f"🎯 Selection budget: {self.selection_budget}")

            # Initialize CAAFE with appropriate configuration
            base_clf = RandomForestClassifier(
                n_estimators=50,
                max_depth=3,
                random_state=self.random_seed
            )

            # Determine model name from config - use the full model name that works.
            # The -Instruct-2507 suffix is a BLSC/Qwen-serving requirement; other
            # providers (PIOD iod/DeepSeek-V4-Flash) take the model id verbatim.
            llm_model = self.config.get("LLM_MODEL", "Qwen3-235B-A22B")
            if "Qwen" in llm_model:
                llm_model += "-Instruct-2507"

            caafe_clf = CAAFEClassifier(
                base_classifier=base_clf,
                llm_model=llm_model,
                iterations=self.selection_budget,
            )

            # Create dataset description
            dataset_description = f"{self.dataset} dataset for {self.eval_metric} evaluation"

            print(f"📝 Training CAAFE on {len(self.data_hot)} samples...")

            # Fit CAAFE on training data
            caafe_clf.fit_pandas(
                df=self.data_hot,
                target_column_name=self.target,
                dataset_description=dataset_description
            )

            # Apply feature engineering to get augmented data
            from caafe.preprocessing import make_datasets_numeric
            from caafe.run_llm_code import run_llm_code

            print("🔧 Applying CAAFE feature engineering...")

            # Apply feature engineering with safe execution environment
            try:
                # Apply feature engineering to training data
                train_with_features = run_llm_code(caafe_clf.code, self.data_hot.copy())
                train_with_features = make_datasets_numeric(
                    train_with_features, df_test=None, target_column=self.target
                )[0]

                # Apply feature engineering to test data
                test_with_features = run_llm_code(caafe_clf.code, self.data_test.copy())
                test_with_features = make_datasets_numeric(
                    test_with_features, df_test=None, target_column=self.target
                )[0]
            except Exception as code_error:
                print(f"⚠️  CAAFE code execution failed: {code_error}")
                print("🔄 Using original data without feature engineering")
                # Fall back to original data
                self.data_hot_aug = self.data_hot.copy()
                self.data_test_aug = self.data_test.copy()
                return

            # Respect selection budget - limit features if needed
            original_features = set(self.base_schema)
            new_features = [col for col in train_with_features.columns if col not in original_features]

            if len(new_features) > self.selection_budget:
                # Simple selection: keep first N features
                selected_features = new_features[:self.selection_budget]
                keep_columns = list(original_features) + selected_features

                train_with_features = train_with_features[keep_columns]
                test_with_features = test_with_features[keep_columns]

                print(f"✂️  Limited to {self.selection_budget} features from {len(new_features)} generated")

            # Assign augmented data
            self.data_hot_aug = train_with_features
            self.data_test_aug = test_with_features

            # Print headers as requested
            print("\n" + "="*60)
            print("📋 CAAFE ENRICHMENT RESULTS")
            print("="*60)
            print(f"🔹 Original data_hot shape: {self.data_hot.shape}")
            print(f"🔹 Augmented data_hot_aug shape: {self.data_hot_aug.shape}")
            print(f"🔹 Original data_test shape: {self.data_test.shape}")
            print(f"🔹 Augmented data_test_aug shape: {self.data_test_aug.shape}")
            print()
            print("📋 Original data_hot columns:")
            print(list(self.data_hot.columns))
            print()
            print("📋 Augmented data_hot_aug columns:")
            print(list(self.data_hot_aug.columns))
            print()
            print("📋 Augmented data_test_aug columns:")
            print(list(self.data_test_aug.columns))

            if caafe_clf.code:
                print("\n🧠 CAAFE Generated Features:")
                print(caafe_clf.code)

            print("="*60)

        except Exception as e:
            print(f"❌ CAAFE enrichment failed: {e}")
            # Fall back to original data
            self.data_hot_aug, self.data_test_aug = self.data_hot, self.data_test
            print("🔄 Falling back to original data")
        