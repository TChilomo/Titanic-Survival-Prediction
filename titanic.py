"""Run from the repository root after adding Kaggle CSVs to data/."""
# %% Load the competition data and inspect missing values
from pathlib import Path
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

root = next((p for p in map(Path, ['data', '/kaggle/input/competitions/titanic',
                                    '/kaggle/input/titanic']) if (p/'train.csv').exists()), None)
if root is None:
    raise FileNotFoundError('Place train.csv and test.csv in data/ or attach Titanic in Kaggle.')
train, test = [pd.read_csv(root/f) for f in ['train.csv', 'test.csv']]
out = Path('outputs')
out.mkdir(exist_ok=True)
print(train.isna().sum())
print(train.pivot_table(index='Sex', columns='Pclass', values='Survived'))

# %% Record cabin missingness without learning from other rows
def features(frame):
    cols = ['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']
    return frame[cols].assign(HasCabin=frame.Cabin.notna().astype(int))

X, y = features(train), train.Survived
cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, min_samples_split=10,
        min_samples_leaf=5, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=300, max_depth=8,
        min_samples_split=5, min_samples_leaf=2, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, learning_rate=.05,
        max_depth=3, min_samples_split=10, min_samples_leaf=5, subsample=.8, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=200, learning_rate=.05, max_depth=4,
        min_child_weight=3, subsample=.8, colsample_bytree=.8, reg_alpha=.1,
        reg_lambda=1, eval_metric='logloss', random_state=42, n_jobs=1)
}

def pipeline(name, holdout=False):
    cats = make_pipeline(SimpleImputer(strategy='most_frequent'),
                         OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    nums = make_pipeline(SimpleImputer(strategy='median'),
        StandardScaler() if name == 'Logistic Regression' else 'passthrough')
    # Preserve the original notebook's different column orders for the two experiments.
    columns = ['Age','Fare','SibSp','Parch','Pclass']
    if holdout:
        columns = ['Pclass','Age','SibSp','Parch','Fare']
    prep = ColumnTransformer([('cat', cats, ['Sex','Embarked']),
                              ('num', nums, columns), ('flag','passthrough',['HasCabin'])])
    return Pipeline([('prep', prep), ('model', clone(models[name]))])

# %% Compare one stratified split with the same five folds for every model
xt, xv, yt, yv = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
rows = []
for name in models:
    hold = pipeline(name, True).fit(xt, yt).score(xv, yv)
    scores = cross_validate(pipeline(name), X, y, cv=cv, error_score='raise',
                            scoring=['accuracy','precision','recall','f1'])
    rows.append({'Model':name, 'Holdout accuracy':hold, 'CV SD':scores['test_accuracy'].std(),
                 **{'CV '+k[5:]:v.mean() for k,v in scores.items() if k.startswith('test_')}})
summary = (pd.DataFrame(rows).set_index('Model')*100).round(2)
print(summary)
summary.to_csv(out/'comparison.csv')

# %% Optional full search. Set RUN_SEARCH to True to repeat 1,620 validation fits.
RUN_SEARCH = False
grids = {
    'Gradient Boosting': dict(n_estimators=[100,150,200], learning_rate=[.03,.05,.1],
        max_depth=[2,3,4], min_samples_leaf=[3,5], subsample=[.8,1.]),
    'Random Forest': dict(n_estimators=[100,200,300], max_depth=[5,8,12,None],
        min_samples_split=[2,5,10], min_samples_leaf=[1,2,4], max_features=['sqrt',.7])
}
if RUN_SEARCH:
    for name, grid in grids.items():
        search = GridSearchCV(pipeline(name), {'model__'+k:v for k,v in grid.items()},
                              cv=cv, scoring='accuracy', n_jobs=2, error_score='raise')
        search.fit(X, y)
        print(name, search.best_params_, search.best_score_)
        pd.DataFrame(search.cv_results_).to_csv(out/(name+'_search.csv'), index=False)

# %% Refit the recorded winning configuration and validate the submission
final = pipeline('Gradient Boosting').set_params(model__n_estimators=100, model__learning_rate=.1)
final.fit(X, y)
submission = test[['PassengerId']].assign(Survived=final.predict(features(test)).astype(int))
assert submission.shape == (418, 2) and submission.PassengerId.is_unique
assert not submission.isna().any().any() and submission.Survived.isin([0,1]).all()
submission.to_csv(out/'submission.csv', index=False)
print(submission.Survived.value_counts())

# Compare normalised CSV content with the original submission, without publishing predictions.
import hashlib
digest = hashlib.sha256(submission.to_csv(index=False, lineterminator='\n').encode()).hexdigest()
print('Matches original predictions:', digest == 'f23f86fd9af4327629946641a78d5efe8929bcf77dcffe19cc026d32d91eca8d')
