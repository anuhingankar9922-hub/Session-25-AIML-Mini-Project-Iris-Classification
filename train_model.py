import pandas as pd
import numpy as np
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score

iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

results = []

best_manual_model = None
best_manual_acc = 0

for C in [1,10,20]:
    for kernel in ['linear','rbf']:

        svm = SVC(C=C,
                  kernel=kernel,
                  random_state=42)

        svm.fit(X_train,y_train)

        pred = svm.predict(X_test)

        acc = accuracy_score(y_test,pred)

        print(f"C={C} Kernel={kernel} Accuracy={acc:.4f}")

        if acc > best_manual_acc:
            best_manual_acc = acc
            best_manual_model = svm

results.append(["Manual Search (SVM)",best_manual_acc])

param_grid = {
    "C":[1,10,20],
    "kernel":["linear","rbf"]
}

grid = GridSearchCV(
    SVC(),
    param_grid,
    cv=5
)

grid.fit(X_train,y_train)

grid_model = grid.best_estimator_

pred = grid_model.predict(X_test)

grid_acc = accuracy_score(y_test,pred)

print("\nGrid Best:",grid.best_params_)

results.append(["GridSearchCV",grid_acc])

random = RandomizedSearchCV(
    SVC(),
    param_grid,
    n_iter=5,
    cv=5,
    random_state=42
)

random.fit(X_train,y_train)

random_model = random.best_estimator_

pred = random_model.predict(X_test)

random_acc = accuracy_score(y_test,pred)

print("\nRandom Best:",random.best_params_)

results.append(["RandomizedSearchCV",random_acc])

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train,y_train)

pred = rf.predict(X_test)

rf_acc = accuracy_score(y_test,pred)

results.append(["Random Forest",rf_acc])

ada = AdaBoostClassifier(
    n_estimators=100,
    random_state=42
)

ada.fit(X_train,y_train)

pred = ada.predict(X_test)

ada_acc = accuracy_score(y_test,pred)

results.append(["AdaBoost",ada_acc])

gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

gb.fit(X_train,y_train)

pred = gb.predict(X_test)

gb_acc = accuracy_score(y_test,pred)

results.append(["Gradient Boosting",gb_acc])

xgb = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    eval_metric="mlogloss"
)

xgb.fit(X_train,y_train)

pred = xgb.predict(X_test)

xgb_acc = accuracy_score(y_test,pred)

results.append(["XGBoost",xgb_acc])

comparison = pd.DataFrame(
    results,
    columns=["Model","Accuracy"]
)

comparison = comparison.sort_values(
    by="Accuracy",
    ascending=False
)

print("\nComparison Table\n")
print(comparison)

best_name = comparison.iloc[0]["Model"]

if best_name=="Manual Search (SVM)":
    best_model=best_manual_model

elif best_name=="GridSearchCV":
    best_model=grid_model

elif best_name=="RandomizedSearchCV":
    best_model=random_model

elif best_name=="Random Forest":
    best_model=rf

elif best_name=="AdaBoost":
    best_model=ada

elif best_name=="Gradient Boosting":
    best_model=gb

else:
    best_model=xgb

joblib.dump(best_model,"best_model.pkl")

print("\nBest model saved successfully.")