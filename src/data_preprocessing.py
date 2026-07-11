import numpy as np
import pandas as pd

import os
import yaml
import re
from data_ingestion import DataIngestion
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
class DataPreprocessing:
    def __init__(self, config):
        self.config = config
        nltk.download('wordnet')
        nltk.download('stopwords')
    def preprocess(self):
        train_data = pd.read_csv('./data/raw/train.csv')
        test_data = pd.read_csv('./data/raw/test.csv')
        train_processed_data = self.normalize_text(train_data)
        test_processed_data = self.normalize_text(test_data)

# store the data inside data/processed
        data_path = os.path.join("data","processed")

        os.makedirs(data_path)

        train_processed_data.to_csv(os.path.join(data_path,"train_processed.csv"),index=False)
        test_processed_data.to_csv(os.path.join(data_path,"test_processed.csv"))




    def lemmatization(self, text):
        lemmatizer= WordNetLemmatizer()

        text = text.split()

        text=[lemmatizer.lemmatize(y) for y in text]

        return " " .join(text)

    def remove_stop_words(self, text):
        stop_words = set(stopwords.words("english"))
        Text=[i for i in str(text).split() if i not in stop_words]
        return " ".join(Text)

    def removing_numbers(self, text):
        text=''.join([i for i in text if not i.isdigit()])
        return text

    def lower_case(self,text):

        text = text.split()

        text=[y.lower() for y in text]

        return " " .join(text)

    def removing_punctuations(self, text):
    ## Remove punctuations
        text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,،-./:;<=>؟?@[\]^_`{|}~"""), ' ', text)
        text = text.replace('؛',"", )

    ## remove extra whitespace
        text = re.sub('\s+', ' ', text)
        text =  " ".join(text.split())
        return text.strip()

    def removing_urls(self, text):
        url_pattern = re.compile(r'https?://\S+|www\.\S+')
        return url_pattern.sub(r'', text)

    def remove_small_sentences(self, df):
        for i in range(len(df)):
         if len(df.text.iloc[i].split()) < 3:
            df.text.iloc[i] = np.nan

    def normalize_text(self, df):
        df["content"] = (df["content"]
        .apply(self.lower_case)
        .apply(self.remove_stop_words)
        .apply(self.removing_numbers)
        .apply(self.removing_punctuations)
        .apply(self.removing_urls)
        .apply(self.lemmatization)
        )
        return df
def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    data_preprocessing = DataPreprocessing(config)
    data_preprocessing.preprocess()


if __name__ == "__main__":
    main()

    

