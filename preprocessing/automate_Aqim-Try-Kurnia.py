import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'namadataset_raw' / 'Telco-Customer-Churn.csv'
OUTPUT = Path(__file__).resolve().parent / 'namadataset_preprocessing'
SEED = 42
NUMERIC = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']


def preprocess(raw):
    data = raw.drop_duplicates().copy()
    if data['customerID'].isna().any() or data['customerID'].duplicated().any():
        raise ValueError('Setiap customerID harus terisi dan unik setelah deduplikasi.')

    charges = data['TotalCharges'].astype('string').str.strip()
    data['TotalCharges'] = pd.to_numeric(charges, errors='raise')
    never_billed = (charges.isna() | charges.eq('')) & data['tenure'].eq(0)
    data.loc[never_billed, 'TotalCharges'] = 0.0
    data[NUMERIC] = data[NUMERIC].astype('float64')
    data['Churn'] = data['Churn'].map({'No': 0, 'Yes': 1})
    if data.isna().any().any() or set(data['Churn']) != {0, 1}:
        raise ValueError('Ditemukan data kosong atau target tidak memuat kedua kelas.')
    if (data[NUMERIC] < 0).any().any():
        raise ValueError('Fitur numerik harus bernilai nonnegatif.')
    data = data.drop(columns='customerID')
    return train_test_split(data, test_size=0.2, random_state=SEED, stratify=data['Churn'])


def validate(output):
    train = pd.read_csv(output / 'train.csv')
    test = pd.read_csv(output / 'test.csv')
    if train.empty or test.empty or not train.columns.equals(test.columns):
        raise ValueError('Split kosong atau skema train dan test berbeda.')
    for split in (train, test):
        if set(split['Churn']) != {0, 1} or 'customerID' in split or split.isna().any().any():
            raise ValueError('Split harus bersih, bebas ID, dan memuat kedua kelas.')
    print(f'Validasi OK. Train {len(train):,} dan test {len(test):,} baris.')


def main():
    parser = argparse.ArgumentParser(description='Bersihkan dan bagi data IBM Telco.')
    parser.add_argument('--input', type=Path, default=RAW)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    try:
        if not args.validate_only:
            train, test = preprocess(pd.read_csv(args.input))
            args.output.mkdir(parents=True, exist_ok=True)
            train.to_csv(args.output / 'train.csv', index=False)
            test.to_csv(args.output / 'test.csv', index=False)
        validate(args.output)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f'Preprocessing gagal: {exc}\n')


if __name__ == '__main__':
    main()
