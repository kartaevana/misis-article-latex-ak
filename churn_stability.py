import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def pipeline(model, scale=False):
    parts = [SimpleImputer(strategy='median')]
    if scale:
        parts.append(StandardScaler())
    pre = ColumnTransformer([
        ('numeric', make_pipeline(*parts), make_column_selector(dtype_include=np.number)),
        ('category', make_pipeline(SimpleImputer(strategy='constant', fill_value='(missing)'),
                                   OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
         make_column_selector(dtype_exclude=np.number)),
    ])
    return make_pipeline(pre, model)


def run(path):
    frame = pd.read_csv(path)
    leaked = [c for c in frame if c.startswith('Naive_Bayes_Classifier')]
    assert len(leaked) == 2 and frame.CLIENTNUM.is_unique
    y = frame.Attrition_Flag.map({'Attrited Customer': 1, 'Existing Customer': 0})
    assert y.notna().all()
    y = y.to_numpy()
    x = frame.drop(columns=['CLIENTNUM', 'Attrition_Flag', *leaked])
    repeats = []
    overlap = None
    for seed in range(42, 53):
        train, holdout = train_test_split(np.arange(len(y)), test_size=.4, stratify=y, random_state=seed)
        _, test = train_test_split(holdout, test_size=.5, stratify=y[holdout], random_state=seed)
        test = np.random.default_rng(seed).permutation(test)
        models = {
            'logistic': pipeline(LogisticRegression(C=.5, max_iter=2000), scale=True),
            'forest': pipeline(RandomForestClassifier(n_estimators=200, max_features=.6,
                                                       random_state=42, n_jobs=1)),
            'boosting': pipeline(GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                            learning_rate=.1, random_state=42)),
        }
        k = int(np.ceil(.10 * len(test)))
        picked = {}
        for name, model in models.items():
            model.fit(x.iloc[train], y[train])
            score = model.predict_proba(x.iloc[test])[:, 1]
            picked[name] = set(test[np.argsort(-score, kind='stable')[:k]])
        hits = {name: int(y[sorted(rows)].sum()) for name, rows in picked.items()}
        if seed == 42:
            assert hits == {'logistic': 163, 'forest': 199, 'boosting': 201}
            forest, boosting = picked['forest'], picked['boosting']
            groups = {'both': forest & boosting, 'forest_only': forest - boosting,
                      'boosting_only': boosting - forest}
            overlap = {key: {'customers': len(rows), 'churn': int(y[sorted(rows)].sum())}
                       for key, rows in groups.items()}
        else:
            repeats.append({'seed': seed, 'k': k, 'test_churn': int(y[test].sum()), **hits,
                            'forest_minus_logistic': hits['forest'] - hits['logistic'],
                            'boosting_minus_forest': hits['boosting'] - hits['forest']})
        print(seed, hits, flush=True)
    return {'original_overlap': overlap, 'repeats': repeats}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.csv), indent=2), encoding='utf-8')
