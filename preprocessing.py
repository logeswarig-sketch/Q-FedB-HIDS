import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder

class DataPreprocessor:
    def __init__(self):
        self.minmax = MinMaxScaler()
        self.standard = StandardScaler()
        self.encoder = None

    def load_data(self, path):
        df = pd.read_csv(path)
        return df

    def handle_missing(self, df):
        num_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = df.select_dtypes(include=['object']).columns

        for col in num_cols:
            df[col].fillna(df[col].mean(), inplace=True)

        for col in cat_cols:
            df[col].fillna(df[col].mode()[0], inplace=True)

        return df

    def encode_categorical(self, X):
        cat_cols = X.select_dtypes(include=['object']).columns

        if len(cat_cols) > 0:
            self.encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
            encoded = self.encoder.fit_transform(X[cat_cols])

            encoded_df = pd.DataFrame(
                encoded,
                columns=self.encoder.get_feature_names_out(cat_cols)
            )

            X = X.drop(columns=cat_cols)
            X = pd.concat([X.reset_index(drop=True), encoded_df], axis=1)

        return X

    def normalize(self, X):
        return self.minmax.fit_transform(X)

    def standardize(self, X):
        return self.standard.fit_transform(X)

    def preprocess(self, path):
        df = self.load_data(path)
        df = self.handle_missing(df)

        if 'label' in df.columns:
            y = df['label']
            X = df.drop(columns=['label'])
        else:
            X = df
            y = None

        X = self.encode_categorical(X)
        X = self.normalize(X)
        X = self.standardize(X)

        X = pd.DataFrame(X)

        return X, y
