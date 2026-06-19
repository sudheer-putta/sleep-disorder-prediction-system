import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def handle_missing_values(df):
    df.fillna(df.mode().iloc[0], inplace=True)

def encode_categorical_variables(df):
    le = LabelEncoder()
    categorical_cols = ['Gender', 'Occupation', 'BMI Category', 'Sleep Disorder']
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])
    return df

def split_blood_pressure(df):
    df[['Systolic_BP', 'Diastolic_BP']] = df['Blood Pressure'].str.split('/', expand=True)
    df['Systolic_BP'] = df['Systolic_BP'].astype(int)
    df['Diastolic_BP'] = df['Diastolic_BP'].astype(int)
    df.drop('Blood Pressure', axis=1, inplace=True)
    return df

def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test