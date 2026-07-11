
import numpy as np
import pandas as pd
import pickle
import yaml
from sklearn.ensemble import GradientBoostingClassifier

class ModelBuilding:
    def __init__(self, config):
        self.config = config

    def train(self):
# fetch the data from data/processed
        train_data = pd.read_csv('./data/features/train_bow.csv')

        X_train = train_data.iloc[:,0:-1].values
        y_train = train_data.iloc[:,-1].values

# Define and train the XGBoost model
        params = self.config["model_building"]["hyperparameters"]
        model = GradientBoostingClassifier(**params)
        model.fit(X_train, y_train)

# save
        pickle.dump(model, open('model.pkl','wb'))
        return model
def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    model_building = ModelBuilding(config)
    model_building.train()


if __name__ == "__main__":
    main()