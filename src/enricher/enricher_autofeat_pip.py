#!/usr/bin/env python3

import logging
import time
import pandas as pd
from .enricher_base import EnricherBase
from autofeat import AutoFeatClassifier

logger = logging.getLogger(__name__)

class EnricherAutofeatPip(EnricherBase):
    """pip-autofeat baseline enricher (no external data), R4.O3.

    Design decisions (full census: revision/_exp/R4.O3_autofeat_nofeat_ext/results/autofeat_api.txt):
    - selection_budget is NOT mapped: autofeat 2.1.3 exposes no parameter capping the number
      of selected features (featsel_runs = robustness only). Per exp_spec ("do not force it if
      the API has no natural slot"), all autofeat-selected NEW features are kept and the count
      is logged next to selection_budget for the record.
    - autofeat's transform() returns all original columns plus its selected new features, so
      data_hot_aug/data_test_aug = transform(X) + the untouched target column: base schema
      always present, enrichment appended — same aug-frame semantics as the openfe baseline.
    - autofeat 2.1.3 pins numpy<2; installed --no-deps with numpy 2.1.3 kept (untested-by-
      upstream combination, validated by the numpy2_compat_smoke micro-fit) — re-validate at
      probe time.
    - Numeric base schemas only (no categorical_cols support); fits the K7 datasets.
    - The split from data_init() is final: frames are never re-split here.
    """

    def __init__(self, config: str) -> None:
        super().__init__(config=config)

        # autofeat 2.1.3 defaults, except n_jobs pinned to 1 (CPU, matches openfe) and
        # verbose=1 for probe observability.
        self.af = AutoFeatClassifier(
            feateng_steps=2,
            featsel_runs=5,
            n_jobs=1,
            verbose=1,
        )

    def enrich(self) -> None:
        assert self.data_hot is not None, "data_hot is None. Please call data_init() first."
        assert self.data_test is not None, "data_test is None. Please call data_init() first."
        assert self.target in self.data_hot.columns, f"Target {self.target} not in data_hot columns."

        """
        Projecting to the base schema so that autofeat only sees the no-external-data
        features (same guard as the openfe baseline).
        """
        if len(self.base_schema) > 1:
            self.data_hot = self.data_hot[self.base_schema]
            self.data_test = self.data_test[self.base_schema]

        train_x = self.data_hot.drop(columns=[self.target])
        train_y = self.data_hot[self.target]
        test_x = self.data_test.drop(columns=[self.target])
        test_y = self.data_test[self.target]

        # autofeat 2.1.3 fits raw numeric arrays: school's base schema carries an object
        # key column (DBN, e.g. '06M115') -> ValueError in pandas astype(float) (observed
        # 2026-10-06, ic04; first pip-autofeat exposure to a non-numeric schema). Encode
        # object columns for the INTERNAL fit/transform only, then splice the new feature
        # columns back onto the ORIGINAL frames — aug-frame contract unchanged (base
        # schema verbatim, strings included, + appended features), same treatment as the
        # feataug port. Encoder is fit on train+test jointly: transform(test) cannot hit
        # unseen labels.
        from sklearn.preprocessing import LabelEncoder

        obj_cols = [c for c in train_x.columns if train_x[c].dtype == object]
        if obj_cols:
            train_x_enc, test_x_enc = train_x.copy(), test_x.copy()
            for c in obj_cols:
                le = LabelEncoder().fit(
                    pd.concat([train_x[c], test_x[c]], ignore_index=True).astype(str))
                train_x_enc[c] = le.transform(train_x[c].astype(str))
                test_x_enc[c] = le.transform(test_x[c].astype(str))
            logger.info(f"AutoFeat: label-encoded {len(obj_cols)} object base column(s) (internal only)")
        else:
            train_x_enc, test_x_enc = train_x, test_x

        logger.info(f"{'='*70}")
        logger.info(f"AutoFeat: fitting on {len(train_x)} rows x {len(train_x.columns)} base features")
        start = time.perf_counter()

        # fit_transform = fit, and directly returns the train frame with autofeat's
        # selected new features appended; the test frame is only ever transformed.
        hot_aug = self.af.fit_transform(train_x_enc, train_y)
        wall_time = time.perf_counter() - start
        test_aug = self.af.transform(test_x_enc)

        new_features = [c for c in hot_aug.columns if c not in train_x_enc.columns]
        logger.info(f"{'='*70}")
        logger.info(
            f"AutoFeat: kept {len(new_features)} new features "
            f"(selection_budget={self.selection_budget} NOT applied - autofeat selects "
            f"internally, no natural cap parameter; see module docstring)"
        )
        logger.info(f"AutoFeat: feature engineering + selection wall time: {wall_time:.2f}s")
        for i, feature in enumerate(new_features, 1):
            logger.info(f"Feature {i}: {feature}")

        # Splice the new feature columns onto the ORIGINAL frames (row order is
        # preserved by fit_transform/transform) and re-attach the (never re-split)
        # target column; both aug frames carry identical columns since transform()
        # is column-order deterministic. The encoded-originals part of hot_aug/test_aug
        # is discarded — the base schema stays verbatim.
        self.data_hot_aug = train_x.copy()
        self.data_test_aug = test_x.copy()
        self.data_hot_aug[new_features] = hot_aug[new_features].to_numpy()
        self.data_test_aug[new_features] = test_aug[new_features].to_numpy()
        self.data_hot_aug[self.target] = train_y.to_numpy()
        self.data_test_aug[self.target] = test_y.to_numpy()

        assert list(self.data_hot_aug.columns) == list(self.data_test_aug.columns), \
            "AutoFeat produced mismatched columns between data_hot_aug and data_test_aug."
        assert len(self.data_hot_aug) == len(self.data_hot), "AutoFeat changed the train row count."
        assert len(self.data_test_aug) == len(self.data_test), "AutoFeat changed the test row count."
