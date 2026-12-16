import pandas as pd
from sklearn.metrics import f1_score
from train import load_data, train_model

def test_data_has_5_features_and_10000_rows():
    X_train, X_test, y_train, y_test = load_data()
    assert X_train.shape[1] == 5
    assert X_test.shape[1] == 5
    assert len(X_train) + len(X_test) == 10000

def test_no_missing_values():
    X_train, X_test, y_train, y_test = load_data()
    X = pd.concat([X_train, X_test])
    y = pd.concat([y_train, y_test])
    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0

def test_predictions_are_valid():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    assert len(predictions) == len(X_test)
    assert set(predictions).issubset({0, 1})

def test_f1_score_at_least_070():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    assert f1_score(y_test, predictions) >= 0.70
