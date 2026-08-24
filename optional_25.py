import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

df = pd.read_csv("heart.csv")

print("=" * 60)
print("HEART DISEASE PREDICTION")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

print(df.isnull().sum())

X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

print("\nTarget Column: HeartDisease")

print("\nTarget Distribution:")
print(y.value_counts())

X = pd.get_dummies(X, drop_first=True)

print("\n" + "=" * 60)
print("DATA AFTER ENCODING")
print("=" * 60)

print("Feature Shape:", X.shape)

print("\nFeature Columns:")
print(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n" + "=" * 60)
print("TRAIN-TEST SPLIT")
print("=" * 60)

print("Training Data:", X_train.shape)
print("Testing Data :", X_test.shape)

print("\n" + "=" * 60)
print("MANUAL HYPERPARAMETER TUNING - SVM")
print("=" * 60)

best_manual_accuracy = 0
best_manual_params = {}

manual_results = []

for C in [1, 10, 20]:

    for kernel in ["linear", "rbf"]:

        svm_model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                C=C,
                kernel=kernel
            ))
        ])

        svm_model.fit(X_train, y_train)

        y_pred = svm_model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        manual_results.append({
            "C": C,
            "Kernel": kernel,
            "Accuracy": accuracy
        })

        print(
            f"C = {C:<3} | "
            f"Kernel = {kernel:<6} | "
            f"Accuracy = {accuracy:.4f}"
        )

        if accuracy > best_manual_accuracy:

            best_manual_accuracy = accuracy

            best_manual_params = {
                "C": C,
                "kernel": kernel
            }


print("\nBest Manual SVM Parameters:")
print(best_manual_params)

print(
    f"Best Manual SVM Accuracy: "
    f"{best_manual_accuracy:.4f}"
)

print("\n" + "=" * 60)
print("GRID SEARCH CV - SVM")
print("=" * 60)

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

param_grid = {
    "svm__C": [1, 10, 20],
    "svm__kernel": ["linear", "rbf"]
}

grid_search = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy"
)

grid_search.fit(X_train, y_train)

grid_results = pd.DataFrame(
    grid_search.cv_results_
)

print("\nGrid Search Results:")

print(
    grid_results[
        [
            "param_svm__C",
            "param_svm__kernel",
            "mean_test_score"
        ]
    ]
)

print("\nBest Grid Search Parameters:")
print(grid_search.best_params_)

print(
    f"\nBest Grid Search Score: "
    f"{grid_search.best_score_:.4f}"
)

best_svm = grid_search.best_estimator_

svm_pred = best_svm.predict(X_test)

svm_accuracy = accuracy_score(
    y_test,
    svm_pred
)

print(
    f"Best SVM Test Accuracy: "
    f"{svm_accuracy:.4f}"
)


print("\n" + "=" * 60)
print("RANDOMIZED SEARCH CV - SVM")
print("=" * 60)

random_search = RandomizedSearchCV(
    estimator=svm_pipeline,
    param_distributions=param_grid,
    n_iter=5,
    cv=5,
    random_state=42,
    scoring="accuracy"
)

random_search.fit(X_train, y_train)


random_results = pd.DataFrame(
    random_search.cv_results_
)

print("\nRandomized Search Results:")

print(
    random_results[
        [
            "param_svm__C",
            "param_svm__kernel",
            "mean_test_score"
        ]
    ]
)


print("\nBest Randomized Search Parameters:")
print(random_search.best_params_)

print(
    f"\nBest Randomized Search Score: "
    f"{random_search.best_score_:.4f}"
)

best_random_svm = random_search.best_estimator_

random_svm_pred = best_random_svm.predict(X_test)

random_svm_accuracy = accuracy_score(
    y_test,
    random_svm_pred
)

print(
    f"Randomized Search SVM Test Accuracy: "
    f"{random_svm_accuracy:.4f}"
)


print("\n" + "=" * 60)
print("RANDOM FOREST")
print("=" * 60)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)

print(
    f"Random Forest Accuracy: "
    f"{rf_accuracy:.4f}"
)

print("\n" + "=" * 60)
print("ADABOOST")
print("=" * 60)

ada = AdaBoostClassifier(
    n_estimators=100,
    random_state=42
)

ada.fit(X_train, y_train)

ada_pred = ada.predict(X_test)

ada_accuracy = accuracy_score(
    y_test,
    ada_pred
)

print(
    f"AdaBoost Accuracy: "
    f"{ada_accuracy:.4f}"
)

print("\n" + "=" * 60)
print("GRADIENT BOOSTING")
print("=" * 60)

gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

gb.fit(X_train, y_train)

gb_pred = gb.predict(X_test)

gb_accuracy = accuracy_score(
    y_test,
    gb_pred
)

print(
    f"Gradient Boosting Accuracy: "
    f"{gb_accuracy:.4f}"
)

print("\n" + "=" * 60)
print("XGBOOST")
print("=" * 60)

xgb = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)

xgb_pred = xgb.predict(X_test)

xgb_accuracy = accuracy_score(
    y_test,
    xgb_pred
)

print(
    f"XGBoost Accuracy: "
    f"{xgb_accuracy:.4f}"
)


print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

results = pd.DataFrame({

    "Model": [
        "SVM",
        "Random Forest",
        "AdaBoost",
        "Gradient Boosting",
        "XGBoost"
    ],

    "Accuracy": [
        svm_accuracy,
        rf_accuracy,
        ada_accuracy,
        gb_accuracy,
        xgb_accuracy
    ]
})

results = results.sort_values(
    by="Accuracy",
    ascending=False
).reset_index(drop=True)

results["Accuracy (%)"] = (
    results["Accuracy"] * 100
).round(2)


print("\n")
print(results.to_string(index=False))

best_model_name = results.loc[
    0,
    "Model"
]

best_model_accuracy = results.loc[
    0,
    "Accuracy"
]


print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print("Best Model:", best_model_name)

print(
    f"Best Accuracy: "
    f"{best_model_accuracy:.4f}"
)

print(
    f"Best Accuracy (%): "
    f"{best_model_accuracy * 100:.2f}%"
)

models = {

    "SVM": best_svm,

    "Random Forest": rf,

    "AdaBoost": ada,

    "Gradient Boosting": gb,

    "XGBoost": xgb
}

best_model = models[best_model_name]

model_filename = "heart_disease_best_model.pkl"

joblib.dump(
    best_model,
    model_filename
)

print("\n" + "=" * 60)
print("MODEL SAVED")
print("=" * 60)

print(
    f"Best model saved successfully as: "
    f"{model_filename}"
)

feature_columns = X.columns.tolist()

joblib.dump(
    feature_columns,
    "heart_disease_columns.pkl"
)

print(
    "Feature columns saved as: "
    "heart_disease_columns.pkl"
)

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print("Dataset        : Heart Disease Dataset")
print("Total Records  :", len(df))
print("Total Features :", X.shape[1])
print("Best Model     :", best_model_name)
print(
    "Best Accuracy  : "
    f"{best_model_accuracy * 100:.2f}%"
)

print("\nOptional Task Completed Successfully!")