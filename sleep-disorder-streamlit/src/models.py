def load_data(file_path):
    import pandas as pd
    df = pd.read_csv(file_path)
    return df

def train_decision_tree(X_train, y_train, params):
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.model_selection import GridSearchCV

    dt = DecisionTreeClassifier(random_state=42)
    dt_grid = GridSearchCV(dt, params, cv=5, scoring='f1_weighted')
    dt_grid.fit(X_train, y_train)
    return dt_grid.best_estimator_

def train_random_forest(X_train, y_train, params):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV

    rf = RandomForestClassifier(random_state=42)
    rf_grid = GridSearchCV(rf, params, cv=5, scoring='f1_weighted', n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    return rf_grid.best_estimator_

def evaluate_model(model, X_test, y_test):
    from sklearn.metrics import classification_report

    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)
    return report

def get_feature_importance(model, feature_names):
    import pandas as pd

    importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    return importance