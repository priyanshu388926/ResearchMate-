"""Names of common methods, models, datasets and metrics in fraud and credit risk research.

A fixed list gives one node for "RF" and "Random Forest" and never invents an entity. It cannot
find names that are not listed; the language model extractor covers some of those.

Lower-case aliases match in any case. An alias with a capital letter must match exactly, because
short names such as "GAT" or "PR" are also ordinary words.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

from researchmate.graph.models import EntityKind

_ENTRIES: dict[EntityKind, dict[str, tuple[str, ...]]] = {
    EntityKind.MODEL: {
        "Logistic Regression": ("logistic regression",),
        "Random Forest": ("random forest", "random forests", "RandomForest"),
        "Decision Tree": ("decision tree", "decision trees"),
        "XGBoost": ("xgboost", "XGB", "extreme gradient boosting"),
        "LightGBM": ("lightgbm", "LGBM"),
        "CatBoost": ("catboost",),
        "AdaBoost": ("adaboost",),
        "Support Vector Machine": ("support vector machine", "support vector machines", "SVM"),
        "k-Nearest Neighbours": (
            *("k-nearest neighbors", "k-nearest neighbours", "k nearest neighbors"),
            *("k-nearest neighbor", "KNN", "kNN", "k-NN"),
        ),
        "Naive Bayes": ("naive bayes", "naïve bayes"),
        "Multilayer Perceptron": ("multilayer perceptron", "multi-layer perceptron", "MLP"),
        "Convolutional Neural Network": (
            *("convolutional neural network", "convolutional neural networks", "CNN", "CNNs"),
        ),
        "LSTM": ("long short-term memory", "long short term memory", "LSTM"),
        "GRU": ("gated recurrent unit", "GRU"),
        "Autoencoder": ("autoencoder", "autoencoders", "auto-encoder", "auto encoder"),
        "GAN": ("generative adversarial network", "generative adversarial networks", "GAN"),
        "CTGAN": ("CTGAN",),
        "TVAE": ("TVAE",),
        "Transformer": ("transformer encoder", "transformer model", "transformer-based"),
        "Isolation Forest": ("isolation forest",),
        "One-Class SVM": ("one-class svm", "one-class support vector machine", "OCSVM"),
        "Local Outlier Factor": ("local outlier factor", "LOF"),
        "Hidden Markov Model": ("hidden markov model", "hidden markov models", "HMM"),
        "Explainable Boosting Machine": ("explainable boosting machine", "EBM"),
        "GCN": ("graph convolutional network", "graph convolutional networks", "GCN", "GCNs"),
        "GAT": ("graph attention network", "graph attention networks", "GAT"),
        "GraphSAGE": ("graphsage",),
        "GIN": ("graph isomorphism network", "GIN"),
        "RGCN": ("RGCN", "R-GCN"),
        "CARE-GNN": ("care-gnn",),
        "PC-GNN": ("pc-gnn",),
        "GraphConsis": ("graphconsis",),
        "SemiGNN": ("semignn",),
        "Player2Vec": ("player2vec",),
        "EvolveGCN": ("evolvegcn",),
        "GeniePath": ("geniepath",),
        "HA-GNN": ("ha-gnn",),
        "ASA-GNN": ("asa-gnn",),
        "JA-GNN": ("ja-gnn",),
        "GCD-GNN": ("gcd-gnn",),
        "SilIF": ("silif",),
        "Deep Graph Infomax": ("deep graph infomax", "DGI"),
        "BRCG": ("BRCG", "boolean rule column generation"),
    },
    EntityKind.METHOD: {
        "Graph Neural Networks": ("graph neural network", "graph neural networks", "GNN", "GNNs"),
        "SMOTE": ("SMOTE", "synthetic minority oversampling", "synthetic minority over-sampling"),
        "ADASYN": ("ADASYN",),
        "Random Undersampling": (
            *("random undersampling", "random under-sampling", "random under sampling"),
            "RandomUnderSampler",
        ),
        "Random Oversampling": ("random oversampling", "random over-sampling"),
        "SHAP": ("SHAP", "shapley additive explanations", "shapley values", "shapley value"),
        "LIME": ("LIME", "local interpretable model-agnostic explanations"),
        "Counterfactual Explanations": (
            "counterfactual explanation",
            "counterfactual explanations",
        ),
        "PCA": ("principal component analysis", "PCA"),
        "Weight of Evidence": ("weight of evidence", "weights of evidence"),
        "Ensemble Learning": ("ensemble learning", "stacking ensemble", "voting classifier"),
        "Reinforcement Learning": ("reinforcement learning",),
        "Self-Supervised Learning": ("self-supervised", "self-supervised learning"),
        "Semi-Supervised Learning": ("semi-supervised learning", "semi-supervised"),
        "Attention Mechanism": ("attention mechanism", "attention mechanisms", "self-attention"),
        "Graph Normalisation": ("graphnorm", "graph normalisation", "graph normalization"),
        "Cost-Sensitive Learning": ("cost-sensitive learning", "cost-sensitive"),
        "Cross-Validation": ("cross-validation", "cross validation"),
        "Hyperparameter Search": ("grid search", "GridSearchCV", "random search", "optuna"),
        "Federated Learning": ("federated learning",),
        "Partial Dependence Plots": ("partial dependence plot", "partial dependence plots", "PDP"),
    },
    EntityKind.DATASET: {
        "Elliptic": (
            *("elliptic dataset", "elliptic data set", "elliptic bitcoin", "elliptic data"),
            "elliptic transaction dataset",
        ),
        "Elliptic++": ("elliptic++",),
        "European Credit Card (ULB)": (
            *("european cardholders", "european card holders", "european credit card"),
            *("ULB", "université libre de bruxelles"),
        ),
        "IEEE-CIS": ("ieee-cis", "ieee cis"),
        "YelpChi": ("yelpchi", "yelp dataset"),
        "Amazon Reviews": ("amazon dataset",),
        "T-Finance": ("t-finance",),
        "FDCompCN": ("fdcompcn",),
        "FFSD": ("FFSD",),
        "HELOC": ("HELOC",),
        "Lending Club": ("lending club", "lendingclub"),
        "German Credit": ("german credit",),
        "Australian Credit": ("australian credit",),
        "Give Me Some Credit": ("give me some credit",),
        "Home Credit": ("home credit",),
        "PaySim": ("paysim",),
        "DataCo": ("dataco",),
        "BankSim": ("banksim",),
    },
    EntityKind.METRIC: {
        "ROC AUC": (
            *("roc-auc", "auc-roc", "roc auc", "AUROC", "AUC", "area under the roc curve"),
            "area under the receiver operating characteristic",
        ),
        "PR AUC": (
            *("AUPRC", "pr-auc", "auc-pr", "average precision", "precision-recall auc"),
            "area under the precision-recall curve",
        ),
        "Precision": ("precision",),
        "Recall": ("recall", "true positive rate", "TPR"),
        "F1 Score": ("f1-score", "f1 score", "F1", "f1-macro", "macro-f1", "f-score"),
        "Accuracy": ("accuracy",),
        "G-Mean": ("g-mean", "gmean", "geometric mean"),
        "KS Statistic": ("kolmogorov-smirnov", "KS statistic"),
        "Brier Score": ("brier score",),
        "False Positive Rate": ("false positive rate", "FPR"),
        "Matthews Correlation": ("matthews correlation", "MCC"),
        "Gini Coefficient": ("gini coefficient",),
    },
}


@dataclass(frozen=True)
class Match:
    kind: EntityKind
    name: str
    start: int
    end: int


@lru_cache
def _patterns() -> tuple[re.Pattern[str], re.Pattern[str], dict[str, tuple[EntityKind, str]]]:
    exact: list[str] = []
    folded: list[str] = []
    owners: dict[str, tuple[EntityKind, str]] = {}
    for kind, entries in _ENTRIES.items():
        for name, aliases in entries.items():
            for alias in aliases:
                owners[alias] = (kind, name)
                (folded if alias == alias.lower() else exact).append(alias)

    def compile_all(aliases: list[str], flags: int) -> re.Pattern[str]:
        # Longest first, so "XGBoost" is not read as "XGB".
        options = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
        return re.compile(rf"(?<![\w-])(?:{options})(?![\w+]|-[A-Za-z])", flags)

    return compile_all(exact, 0), compile_all(folded, re.IGNORECASE), owners


def find_entities(text: str) -> list[Match]:
    """All vocabulary names in the text, in order. The longest match wins where they overlap."""
    exact, folded, owners = _patterns()
    found = [Match(*owners[m.group()], m.start(), m.end()) for m in exact.finditer(text)]
    found += [Match(*owners[m.group().lower()], m.start(), m.end()) for m in folded.finditer(text)]
    found.sort(key=lambda match: (match.start, match.start - match.end))
    kept: list[Match] = []
    for match in found:
        if not kept or match.start >= kept[-1].end:
            kept.append(match)
    return kept


def entity_key(kind: EntityKind, name: str) -> str:
    return f"{kind.value}:{' '.join(name.lower().split())}"
