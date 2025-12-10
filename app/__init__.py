from flask import Flask


def create_app() -> Flask:
    app = Flask(__name__)
    # Routes are registered in server.py when imported by Flask
    return app


