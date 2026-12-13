# Titanic survival prediction

**Thomson Chilomo** · Python · scikit-learn · XGBoost

Which model would you choose if you changed the validation split? On the [Kaggle Titanic challenge](https://www.kaggle.com/competitions/titanic), logistic regression led on one split of 179 passengers. Across five folds it ranked last. Gradient boosting led on average, while random forest produced the most consistent scores.

![Accuracy across validation methods](results/comparison.png)

## What changed the decision

I compared five classifiers on 891 labelled records. I kept a binary indicator for whether cabin information was recorded because 687 records lacked a cabin number. I fitted median and mode imputation and one-hot encoding separately within each fold, with numerical scaling for logistic regression. Each model used the same stratified folds and seed 42.

| Model | Single split | Five-fold mean | Fold SD (pp) | Survivor F1 |
|---|---:|---:|---:|---:|
| Gradient boosting | 79.33% | 84.28% | 2.74 | 78.41% |
| Random forest | 79.33% | 83.72% | 1.30 | 77.01% |
| XGBoost | 79.33% | 83.61% | 2.93 | 77.30% |
| Decision tree | 74.86% | 80.58% | 2.59 | 72.71% |
| Logistic regression | 81.01% | 79.24% | 2.26 | 72.44% |

The [full metrics](results/metrics.csv) report fold averages for survivor precision, recall and F1. Fold SD measures variation in accuracy across splits.

## From model selection to Kaggle

GridSearchCV compared 108 gradient boosting and 216 random forest configurations. The best mean scores were [84.62% for gradient boosting](results/tuning.png) and 84.06% for random forest. I selected 100 boosting stages, learning rate 0.1, depth 3, minimum leaf size 5, minimum split size 10 and subsampling fraction 0.8.

After refitting on all 891 records, the model predicted 146 survivors and 272 non-survivors. [Kaggle scored the submission at 0.77511](results/kaggle.png), or **77.51% accuracy**. The 7.11 percentage point gap matters. Selecting the best settings on the same folds can inflate the estimate. The gap alone cannot identify the cause. A follow-up experiment would use nested validation and compare results with and without the cabin indicator.

## Run the analysis

1. Download the [competition data](https://www.kaggle.com/competitions/titanic/data) after accepting Kaggle's terms. Put train.csv and test.csv in a local data folder beside titanic.py.
2. In a Python 3.11+ environment run the commands below, or open [Titanic.ipynb](Titanic.ipynb) in Kaggle with Titanic attached.

~~~sh
python -m pip install -r requirements.txt
python titanic.py
~~~

The default run compares five models and writes outputs/comparison.csv and outputs/submission.csv. Set RUN_SEARCH to True to repeat all 1,620 tuning fits. The final step always uses the recorded winning settings so it can compare the generated CSV with the original via a normalised SHA-256 checksum.

This repository reconstructs the original Kaggle workflow from the recorded experiment. The [original notebook](https://www.kaggle.com/code/thomsonchilomo/titanic-survival-prediction-using-machine-learning) may require access. The results above come from that run. Package versions and column order can affect tree splits. Competition records and passenger-level predictions are excluded.
