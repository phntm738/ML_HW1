from sklearn.base import BaseEstimator, TransformerMixin

class DropCategorical(BaseEstimator, TransformerMixin):
    def __init__(self, numeric_cols):
        self.numeric_cols = numeric_cols
    def fit(self, X, y=None):
        return self                       # ничего не делаем
    def transform(self, X):
        return X[self.numeric_cols]

class ApplyExistingScaler(BaseEstimator, TransformerMixin):
    def __init__(self, scaler):
        self.scaler = scaler
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return self.scaler.transform(X)
