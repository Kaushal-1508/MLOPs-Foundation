import numpy as np
import pandas as pd

import pickle
import json

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score, roc_auc_score
import yaml

from data_ingestion import DataIngestion
class ModelEvaluation:
    def __init__(self, config):
        self.config = config

    def evaluate(self):
        model = pickle.load(open('model.pkl','rb'))
        test_data = pd.read_csv('./data/features/test_bow.csv')

        X_test = test_data.iloc[:,0:-1].values
        y_test = test_data.iloc[:,-1].values

        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)

# Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')

        metrics_dict={
             'accuracy':accuracy,
            'precision':precision,
            'recall':recall,
            'auc':auc
            }

        with open('metrics.json', 'w') as file:
            json.dump(metrics_dict, file, indent=4)
        return metrics_dict
def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    model_evaluation = ModelEvaluation(config)
    model_evaluation.evaluate()


if __name__ == "__main__":
    main()