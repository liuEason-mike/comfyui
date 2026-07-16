class Error:
    def __init__(self, error_id, description, field, status_code=500):
        self._error_id = error_id
        self._description = description
        self._field = field
        self._status_code = status_code  # 默认为 400，可根据需要调整

    @property
    def error_id(self) -> int:
        return self._error_id

    @error_id.setter
    def error_id(self, error_id: int):
        self._error_id = error_id

    @property
    def description(self) -> str:
        return self._description

    @description.setter
    def description(self, description: str):
        self._description = description

    @property
    def field(self) -> str:
        return self._field

    @field.setter
    def field(self, field: str):
        self._field = field

    @property
    def status_code(self) -> int:
        return self._status_code

    @status_code.setter
    def status_code(self, status_code: int):
        self._status_code = status_code

    def __str__(self):
        return f"Error {self._error_id}: {self._description} (Field: {self._field}, Status: {self._status_code})"
