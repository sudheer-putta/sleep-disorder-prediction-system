from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def train_and_eval(X_train, X_test, y_train, y_test, feature_names=None):
    results = {}
    dt = DecisionTreeClassifier(random_state=42)
    dt_grid = GridSearchCV(dt, {"max_depth":[3,6,10], "min_samples_split":[2,5]}, cv=3, scoring="f1_weighted", n_jobs=1)
    dt_grid.fit(X_train, y_train)
    best_dt = dt_grid.best_estimator_
    y_pred_dt = best_dt.predict(X_test)
    results["Decision Tree"] = {
        "model": best_dt,
        "accuracy": float(accuracy_score(y_test, y_pred_dt)),
        "f1": float(f1_score(y_test, y_pred_dt, average="weighted")),
        "report_text": classification_report(y_test, y_pred_dt),
        "confusion": confusion_matrix(y_test, y_pred_dt)
    }
    if hasattr(best_dt, "feature_importances_") and feature_names is not None:
        results["Decision Tree"]["feature_importances"] = best_dt.feature_importances_

    rf = RandomForestClassifier(random_state=42)
    rf_grid = GridSearchCV(rf, {"n_estimators":[100], "max_depth":[6,10]}, cv=3, scoring="f1_weighted", n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    best_rf = rf_grid.best_estimator_
    y_pred_rf = best_rf.predict(X_test)
    results["Random Forest"] = {
        "model": best_rf,
        "accuracy": float(accuracy_score(y_test, y_pred_rf)),
        "f1": float(f1_score(y_test, y_pred_rf, average="weighted")),
        "report_text": classification_report(y_test, y_pred_rf),
        "confusion": confusion_matrix(y_test, y_pred_rf)
    }
    if hasattr(best_rf, "feature_importances_") and feature_names is not None:
        results["Random Forest"]["feature_importances"] = best_rf.feature_importances_
    return results