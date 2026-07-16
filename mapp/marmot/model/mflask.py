from flask import Flask
from marmot.mapp.marmot.model.error_manager import ErrorManager


class MFlask(Flask):
    error_manager: ErrorManager
