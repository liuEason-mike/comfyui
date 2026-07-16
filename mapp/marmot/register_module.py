from marmot.mapp.marmot.model.error_manager import ErrorManager
from .errors import errors as common_errors


def register(app):
    app.error_manager.register_errors_from_dict(common_errors())
