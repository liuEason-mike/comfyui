from marmot.mapp.marmot.model.error import Error


class ErrorManager:
    def __init__(self):
        self._errors = {}

    def register_error(
        self, error_id: int, description: str, field: str, status_code: int
    ):
        """Register a new error with an optional status code."""
        if error_id not in self._errors:
            self._errors[error_id] = Error(error_id, description, field, status_code)

    def register_errors_from_dict(self, errors_dict):
        """Batch register errors from a dictionary."""
        for error_id, info in errors_dict.items():
            # Assuming each entry in the dict includes a status_code along with description and field
            self.register_error(
                error_id,
                info["description"],
                info["field"],
                info.get("status_code", 500),
            )

    def unregister_error(self, error_id):
        """Unregister an existing error."""
        if error_id in self._errors:
            del self._errors[error_id]

    def get_error(self, error_id) -> Error:
        """Get the specified error's details."""
        if error_id in self._errors:
            return self._errors[error_id]

    def __str__(self):
        return f"ErrorManager with {len(self._errors)} errors registered."
