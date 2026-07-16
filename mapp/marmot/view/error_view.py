from marmot.mapp.marmot.view.mview import MView
from marmot.mapp.marmot.model.error import Error


class ErrorView(MView):
    def to_dict(self, error: Error) -> dict:
        return {
            "id": error.error_id,
            "description": error.description,
            "field": error.field,
        }
