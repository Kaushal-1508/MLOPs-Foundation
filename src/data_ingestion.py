from logging import config

import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
import yaml
class DataIngestion:
    def __init__(self, config):
        self.config = config

    def load_data(self, data_url: str) -> pd.DataFrame:
        try:
            df = pd.read_csv(data_url)
            return df
        except pd.errors.ParserError as e:
            print(f"Error: Failed to parse the CSV file from {data_url}.")
            print(e)
            raise
        except Exception as e:
            print(f"Error: An unexpected error occurred while loading the data.")
            print(e)
            raise

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            df.drop(columns=self.config['data']['drop_columns'], inplace=True)
            final_df = df[df['sentiment'].isin(self.config['data']['sentiment_to_keep'])]
            final_df['sentiment'].replace(self.config['data']['sentiment_mapping'], inplace=True)
            return final_df
        except KeyError as e:
            print(f"Error: Missing column {e} in the dataframe.")
            raise
        except Exception as e:
            print(f"Error: An unexpected error occurred during preprocessing.")
            print(e)
            raise

    def save_data(self, train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
        try:
            data_path = os.path.join(data_path, 'raw')
            os.makedirs(data_path, exist_ok=True)
            train_data.to_csv(os.path.join(data_path, "train.csv"), index=False)
            test_data.to_csv(os.path.join(data_path, "test.csv"), index=False)
        except Exception as e:
            print(f"Error: An unexpected error occurred while saving the data.")
            print(e)
            raise
    def run(self):
        try:
            df = self.load_data(data_url=self.config['data']['data_url'])
            final_df = self.preprocess_data(df)
            train_data, test_data = train_test_split(final_df, test_size=self.config['data']['hyperparameters']['test_size'], random_state=self.config['data']['hyperparameters']['random_state'])
            self.save_data(train_data, test_data, data_path='data')
        except Exception as e:
            print(f"Error: {e}")
            print("Failed to complete the data ingestion process.")
def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    ingestion = DataIngestion(config)
    ingestion.run()


if __name__ == "__main__":
    main()




