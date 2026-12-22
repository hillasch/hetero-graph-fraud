"""Heterogeneous graph features for fraud detection (IEEE-CIS).

Modules
-------
graph_features  the 23 graph features of notebook 04 as one function,
                `compute_graph_features(df, fit_mask, ...)`
feature_sets    the feature matrix of each of the four models,
                `load_model_data(model, processed_dir)`
evaluation      PR-AUC and F1, overall and by product group
"""

__version__ = "0.2.0"
