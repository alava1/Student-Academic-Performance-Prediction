import os


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "development-only-change-me")
    DATABASE_PATH = os.environ.get("DATABASE_PATH", "instance/students.db")
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
