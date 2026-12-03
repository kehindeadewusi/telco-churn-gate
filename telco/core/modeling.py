"""Stages 3 & 4: Model Selection, Training, Evaluation & Tuning (TODO.md).

Implements the Geron Appendix B Steps 5-6 workflow:
- Stratified 80/20 train/test split (test set untouched until final evaluation)
- 5-fold Stratified CV shortlisting across diverse candidate models, including
  an unrestricted DecisionTreeClassifier with train-vs-val overfitting metrics
- Out-of-fold error analysis on the training split
- Cross-fold hyperparameter tuning (RandomizedSearchCV / GridSearchCV) optimizing
  PR-AUC (average precision)
- Soft-voting ensemble comparison against the best single tuned model
- CV-based decision threshold optimization (TunedThresholdClassifierCV)
- Single final evaluation on the held-out test split (PR-AUC, ROC-AUC, Recall,
  Precision, F1, confusion matrix)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from telco.core.cleaning import TARGET, build_preprocessor
from telco.core.features import ENGINEERED_NUMERICALS, TelcoFeatureEngineer
from telco.core.paths import DEFAULT_MERGED_FILE, DEFAULT_MODEL_FILE

POS_LABEL = "Yes"
RANDOM_STATE = 42
CV_SPLITS = 5


def _roc_auc_pos(y_true, y_score) -> float:
    return float(roc_auc_score((np.asarray(y_true) == POS_LABEL).astype(int), y_score))


SCORING = {
    "pr_auc": make_scorer(
        average_precision_score,
        response_method="predict_proba",
        pos_label=POS_LABEL,
    ),
    "roc_auc": make_scorer(
        _roc_auc_pos,
        response_method="predict_proba",
    ),
    "recall": make_scorer(recall_score, pos_label=POS_LABEL, zero_division=0),
    "precision": make_scorer(precision_score, pos_label=POS_LABEL, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=POS_LABEL, zero_division=0),
}


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split shared by modeling and leak-free EDA."""
    train_split, test_split = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET],
        random_state=random_state,
    )
    return train_split, test_split


def build_pipeline(
    classifier,
    use_feature_engineering: bool = True,
) -> Pipeline:
    """Assemble an unfitted preprocessing + classifier pipeline."""
    steps = []
    if use_feature_engineering:
        steps.append(("features", TelcoFeatureEngineer()))
        steps.append(("preprocessor", build_preprocessor(ENGINEERED_NUMERICALS)))
    else:
        steps.append(("preprocessor", build_preprocessor()))
    steps.append(("classifier", classifier))
    return Pipeline(steps=steps)


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict:
    """Return the candidate model suite for Stage 3 shortlisting.

    Includes an unrestricted DecisionTreeClassifier (``max_depth=None``) to
    explicitly demonstrate and measure overfitting via train-vs-validation gap.
    """
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "decision_tree_unrestricted": DecisionTreeClassifier(
            max_depth=None,
            class_weight="balanced",
            random_state=random_state,
        ),
        "decision_tree_regularized": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=random_state,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            random_state=random_state,
        ),
        "knn": KNeighborsClassifier(
            n_neighbors=15,
            weights="distance",
        ),
    }


def shortlist_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = CV_SPLITS,
    use_feature_engineering: bool = True,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Benchmark all candidate models with Stratified K-Fold CV.

    Returns a DataFrame ranked by validation PR-AUC, including train PR-AUC and
    ``overfit_gap = train_pr_auc - val_pr_auc`` to assess overfitting.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    rows = []
    for name, clf in get_candidate_models(random_state=random_state).items():
        pipeline = build_pipeline(clf, use_feature_engineering=use_feature_engineering)
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=skf,
            scoring=SCORING,
            return_train_score=True,
            n_jobs=-1,
        )
        train_pr = float(np.mean(scores["train_pr_auc"]))
        val_pr = float(np.mean(scores["test_pr_auc"]))
        rows.append(
            {
                "model": name,
                "train_pr_auc": train_pr,
                "val_pr_auc": val_pr,
                "overfit_gap": train_pr - val_pr,
                "val_roc_auc": float(np.mean(scores["test_roc_auc"])),
                "val_recall": float(np.mean(scores["test_recall"])),
                "val_precision": float(np.mean(scores["test_precision"])),
                "val_f1": float(np.mean(scores["test_f1"])),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("val_pr_auc", ascending=False)
        .reset_index(drop=True)
    )


def analyze_errors(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = CV_SPLITS,
    segment_cols: tuple[str, ...] = ("Contract", "Internet Type"),
    random_state: int = RANDOM_STATE,
) -> dict[str, pd.DataFrame]:
    """Analyze out-of-fold false positives and false negatives on training data."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    oof_preds = cross_val_predict(pipeline, X_train, y_train, cv=skf, n_jobs=-1)

    analysis = X_train.copy()
    analysis["actual"] = y_train.values
    analysis["predicted"] = oof_preds
    analysis["outcome"] = np.select(
        [
            (analysis["actual"] == POS_LABEL) & (analysis["predicted"] == POS_LABEL),
            (analysis["actual"] != POS_LABEL) & (analysis["predicted"] == POS_LABEL),
            (analysis["actual"] == POS_LABEL) & (analysis["predicted"] != POS_LABEL),
        ],
        ["TP", "FP", "FN"],
        default="TN",
    )

    reports = {}
    for col in segment_cols:
        if col in analysis.columns:
            series = analysis[col].fillna("None")
            reports[col] = pd.crosstab(series, analysis["outcome"])
    return reports


def get_param_distributions() -> dict[str, dict]:
    """Hyperparameter search spaces for tuneable shortlisted models."""
    return {
        "hist_gradient_boosting": {
            "classifier__learning_rate": [0.02, 0.05, 0.1, 0.15],
            "classifier__max_iter": [100, 200, 300],
            "classifier__max_leaf_nodes": [15, 31, 63],
            "classifier__min_samples_leaf": [10, 20, 40],
            "classifier__l2_regularization": [0.0, 0.1, 1.0, 5.0],
        },
        "gradient_boosting": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__learning_rate": [0.02, 0.05, 0.1],
            "classifier__max_depth": [2, 3, 5],
            "classifier__min_samples_leaf": [10, 20, 40],
            "classifier__subsample": [0.8, 1.0],
        },
        "random_forest": {
            "classifier__n_estimators": [200, 400],
            "classifier__max_depth": [6, 10, 15, None],
            "classifier__min_samples_leaf": [2, 5, 10, 20],
            "classifier__max_features": ["sqrt", "log2", 0.5],
        },
        "logistic_regression": {
            "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        },
        "decision_tree_regularized": {
            "classifier__max_depth": [3, 4, 5, 7, 10],
            "classifier__min_samples_leaf": [10, 20, 40, 60],
        },
        "knn": {
            "classifier__n_neighbors": [5, 11, 15, 25, 35],
            "classifier__weights": ["uniform", "distance"],
            "classifier__p": [1, 2],
        },
    }


def tune_shortlisted_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_names: list[str],
    cv: int = CV_SPLITS,
    search: str = "random",
    n_iter: int = 15,
    use_feature_engineering: bool = True,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Tune shortlisted models via cross-fold RandomizedSearchCV or GridSearchCV."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    candidates = get_candidate_models(random_state=random_state)
    param_spaces = get_param_distributions()

    tuned_pipelines: dict[str, Pipeline] = {}
    rows = []

    for name in model_names:
        if name not in candidates or name not in param_spaces:
            continue
        pipeline = build_pipeline(
            candidates[name], use_feature_engineering=use_feature_engineering
        )
        grid = param_spaces[name]
        if search == "grid":
            searcher = GridSearchCV(
                pipeline,
                param_grid=grid,
                scoring=SCORING["pr_auc"],
                cv=skf,
                refit=True,
                n_jobs=-1,
            )
        else:
            total_combos = int(np.prod([len(v) for v in grid.values()]))
            searcher = RandomizedSearchCV(
                pipeline,
                param_distributions=grid,
                n_iter=min(n_iter, total_combos),
                scoring=SCORING["pr_auc"],
                cv=skf,
                refit=True,
                random_state=random_state,
                n_jobs=-1,
            )
        searcher.fit(X_train, y_train)
        tuned_pipelines[name] = searcher.best_estimator_
        rows.append(
            {
                "model": name,
                "best_cv_pr_auc": float(searcher.best_score_),
                "best_params": searcher.best_params_,
            }
        )

    summary = (
        pd.DataFrame(rows)
        .sort_values("best_cv_pr_auc", ascending=False)
        .reset_index(drop=True)
    )
    return tuned_pipelines, summary


def build_ensemble(
    tuned_models: dict[str, Pipeline],
    tuning_summary: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[str, object, float]:
    """Compare a soft VotingClassifier of top tuned models vs. best single model."""
    best_single_row = tuning_summary.iloc[0]
    best_single_name = str(best_single_row["model"])
    best_single_score = float(best_single_row["best_cv_pr_auc"])
    best_single_estimator = tuned_models[best_single_name]

    if len(tuned_models) < 2:
        return best_single_name, best_single_estimator, best_single_score

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    ensemble = VotingClassifier(
        estimators=list(tuned_models.items()),
        voting="soft",
        n_jobs=-1,
    )
    ens_scores = cross_validate(
        ensemble,
        X_train,
        y_train,
        cv=skf,
        scoring=SCORING["pr_auc"],
        n_jobs=-1,
    )
    ens_pr_auc = float(np.mean(ens_scores["test_score"]))

    if ens_pr_auc > best_single_score:
        ensemble.fit(X_train, y_train)
        return "soft_voting_ensemble", ensemble, ens_pr_auc

    return best_single_name, best_single_estimator, best_single_score


def evaluate_model(pipeline, test_split: pd.DataFrame) -> dict[str, float | list]:
    """Single final evaluation on the held-out test split (PR-AUC, Recall, etc.)."""
    X_test = test_split.drop(columns=[TARGET])
    y_test = test_split[TARGET]

    y_pred = pipeline.predict(X_test)
    pos_idx = list(pipeline.classes_).index(POS_LABEL)
    y_prob = pipeline.predict_proba(X_test)[:, pos_idx]
    y_true_bin = (y_test == POS_LABEL).astype(int)

    cm = confusion_matrix(y_test, y_pred, labels=["No", POS_LABEL])

    return {
        "pr_auc": float(average_precision_score(y_true_bin, y_prob)),
        "roc_auc": float(roc_auc_score(y_true_bin, y_prob)),
        "recall": float(recall_score(y_test, y_pred, pos_label=POS_LABEL)),
        "precision": float(precision_score(y_test, y_pred, pos_label=POS_LABEL)),
        "f1": float(f1_score(y_test, y_pred, pos_label=POS_LABEL)),
        "confusion_matrix": cm.tolist(),
    }


def load_model(path: Path | str = DEFAULT_MODEL_FILE):
    """Load a pipeline saved by ``train_model``.

    Trusts every type in the file, so only use it on artifacts you built yourself.
    """
    return sio.load(path, trusted=sio.get_untrusted_types(file=path))


def train_model(
    input_path: Path | str = DEFAULT_MERGED_FILE,
    output_path: Path | str = DEFAULT_MODEL_FILE,
    tune: bool = True,
    top_k: int = 3,
    n_iter: int = 15,
    use_feature_engineering: bool = True,
    save_metrics: bool = True,
) -> tuple[object, pd.DataFrame, dict]:
    """Run the modeling workflow, save the fitted pipeline, and return metrics.

    When ``tune=True`` (default), shortlists candidate models via 5-fold CV,
    tunes the top ``top_k`` models via ``RandomizedSearchCV``, compares a soft
    voting ensemble against the best single tuned model, optimizes the decision
    threshold via ``TunedThresholdClassifierCV``, and evaluates once on the
    untouched 20% test split.
    """
    np.random.seed(RANDOM_STATE)
    df = pd.read_excel(input_path, keep_default_na=False, na_values=[""])
    train_split, test_split = split_data(df)

    X_train = train_split.drop(columns=[TARGET])
    y_train = train_split[TARGET].copy()

    if tune:
        shortlist_df = shortlist_models(
            X_train,
            y_train,
            use_feature_engineering=use_feature_engineering,
        )
        excluded = {"dummy", "decision_tree_unrestricted"}
        top_models = [m for m in shortlist_df["model"].tolist() if m not in excluded][
            :top_k
        ]

        tuned_models, tuning_summary = tune_shortlisted_models(
            X_train,
            y_train,
            model_names=top_models,
            n_iter=n_iter,
            use_feature_engineering=use_feature_engineering,
        )
        winner_name, winner_estimator, winner_cv_pr_auc = build_ensemble(
            tuned_models,
            tuning_summary,
            X_train,
            y_train,
        )

        skf = StratifiedKFold(
            n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
        )
        final_model = TunedThresholdClassifierCV(
            estimator=winner_estimator,
            scoring=SCORING["f1"],
            response_method="predict_proba",
            cv=skf,
            n_jobs=-1,
        )
        final_model.fit(X_train, y_train)
        selected_info = {
            "selected_model": winner_name,
            "cv_pr_auc": winner_cv_pr_auc,
            "decision_threshold": float(final_model.best_threshold_),
        }
    else:
        final_model = build_pipeline(
            HistGradientBoostingClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            use_feature_engineering=use_feature_engineering,
        )
        final_model.fit(X_train, y_train)
        selected_info = {
            "selected_model": "hist_gradient_boosting_default",
            "cv_pr_auc": None,
            "decision_threshold": 0.5,
        }

    metrics = {**selected_info, **evaluate_model(final_model, test_split)}

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(final_model, output_path)

    if save_metrics:
        metrics_path = output_path.with_name("model_metrics.json")
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return final_model, test_split, metrics
