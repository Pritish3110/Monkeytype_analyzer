import pandas as pd
import sys

try:
    # Read the Excel file
    df = pd.read_excel('../data/typing dataset.xlsx')
    
    print('=== DATASET STRUCTURE ===')
    print(f'Shape: {df.shape}')
    print(f'Columns: {list(df.columns)}')
    print()
    
    print('=== COLUMN DATA TYPES ===')
    print(df.dtypes)
    print()
    
    print('=== FIRST 10 ROWS ===')
    print(df.head(10))
    print()
    
    print('=== BASIC STATISTICS ===')
    print(df.describe())
    print()
    
    print('=== MISSING VALUES ===')
    print(df.isnull().sum())
    print()
    
    print('=== DATE RANGE ===')
    timestamp_col = None
    for col in df.columns:
        if 'time' in col.lower() or 'date' in col.lower():
            timestamp_col = col
            break
    
    if timestamp_col:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce')
        print(f'Date range: {df[timestamp_col].min()} to {df[timestamp_col].max()}')
        print(f'Total days: {(df[timestamp_col].max() - df[timestamp_col].min()).days}')
    else:
        print('No timestamp column found')
    
    print()
    print('=== UNIQUE VALUES IN CATEGORICAL COLUMNS ===')
    for col in df.columns:
        if df[col].dtype == 'object' and col not in ['timestamp', 'date']:
            print(f'{col}: {df[col].nunique()} unique values')
            if df[col].nunique() < 20:
                print(f'  Values: {list(df[col].unique())}')
    
except Exception as e:
    print(f'Error reading Excel file: {e}')
    import traceback
    traceback.print_exc()
    sys.exit(1)