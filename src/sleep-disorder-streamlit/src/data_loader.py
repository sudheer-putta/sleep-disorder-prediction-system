import pandas as pd

def load_data(file_path):
    """
    Load the dataset from a CSV file and return it as a pandas DataFrame.
    
    Parameters:
    - file_path: str, path to the CSV file
    
    Returns:
    - df: pandas DataFrame containing the loaded data
    """
    df = pd.read_csv(file_path)
    return df