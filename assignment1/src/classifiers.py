from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

def evaluate_logistic_regression(X_train, y_train, X_val, y_val):
    """Fits and scores a Logistic Regression estimator."""
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    return accuracy_score(y_val, preds), clf

def evaluate_random_forest(X_train, y_train, X_val, y_val):
    """Fits and scores a Random Forest estimator."""
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    return accuracy_score(y_val, preds), clf

def evaluate_xgboost(X_train, y_train, X_val, y_val):
    """Fits and scores an extreme gradient boosted tree estimator."""
    clf = XGBClassifier(eval_metric='mlogloss', random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    return accuracy_score(y_val, preds), clf