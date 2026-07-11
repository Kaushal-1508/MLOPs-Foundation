import yaml
from src import data_ingestion, model_building, data_preprocessing, model_evaluation, feature_engineering
if __name__ == "__main__":
    # Load configuration from config.yaml
    
    config = yaml.safe_load(open("configs/config.yaml"))

    # Data Ingestion
    data_ingestion.main()

    # Data Preprocessing
    data_preprocessing.main()

    # Feature Engineering
    feature_engineering.main()

    # Model Building
    model_building.main()

    # Model Evaluation
    model_evaluation.main()