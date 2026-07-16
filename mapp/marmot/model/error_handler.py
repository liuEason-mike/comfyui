class ErrorHandler:
    def __init__(self):
        self._errors = []

    def add_error(self, error):
        """添加一个错误到错误列表中。"""
        self._errors.append(error)

    def get_errors(self):
        """返回当前所有记录的错误，并清空错误列表。"""
        current_errors = self._errors.copy()
        self.clear_errors()
        return current_errors

    def clear_errors(self):
        """清空错误列表。"""
        self._errors = []

    def has_errors(self) -> bool:
        """检查当前是否有错误。"""
        return len(self._errors) > 0

    def __str__(self):
        return f"GlobalErrorHandler with {len(self._errors)} errors."
