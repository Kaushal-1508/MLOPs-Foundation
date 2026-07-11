import numpy as np
import pandas as pd
import pickle

from sklearn.ensemble import GradientBoostingClassifier
import yaml
with open("configs/config.yaml", "r") as f:
    config = yaml.safe_load(f)
# fetch the data from data/processed
train_data = pd.read_csv('./data/features/train_bow.csv')

X_train = train_data.iloc[:,0:-1].values
y_train = train_data.iloc[:,-1].values

# Define and train the XGBoost model
params = config["model_building"]["hyperparameters"]
clf = GradientBoostingClassifier(**params)
clf.fit(X_train, y_train)

# save
pickle.dump(clf, open('model.pkl','wb'))