import pandas as pd
import os
from pathlib import Path

def inspect_data(data_root):
    data_root = Path(data_root)
    csv_path = data_root / 'age_detection.csv'
    
    if not csv_path.exists():
        print(f"Error: {csv_path} does not exist.")
        return

    df = pd.read_csv(csv_path)
    print("Columns:", df.columns)
    print("Head:\n", df.head())
    
    # Check file existence
    data_root_str = str(data_root)
    file_col = 'file' if 'file' in df.columns else 'file_path'
    
    if file_col not in df.columns:
        print(f"Error: Neither 'file' nor 'file_path' found in columns: {df.columns}")
        return

    df['full_path'] = df[file_col].apply(lambda x: os.path.join(data_root_str, x))
    
    exists = df['full_path'].apply(os.path.exists)
    print(f"Files found: {exists.sum()}/{len(df)}")
    
    if exists.sum() < len(df):
        print("Missing files examples:", df[~exists]['full_path'].head())

    # Label distribution
    if 'age' in df.columns:
        print("\nAge Label Distribution:\n", df['age'].value_counts())
    
    return df

if __name__ == "__main__":
    inspect_data(r'c:\Users\Lenovo\Desktop\CV_Final_Project\data\Raw')
