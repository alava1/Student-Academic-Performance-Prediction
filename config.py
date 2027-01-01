import os


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "local-development-key-change-before-deployment")
    DATABASE_PATH = os.environ.get("DATABASE_PATH", "instance/predictions.db")
    MODEL_PATH = os.environ.get("MODEL_PATH", "models/best_model.joblib")
    MODEL_VERSION = os.environ.get("MODEL_VERSION", "random-forest-primary")
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
