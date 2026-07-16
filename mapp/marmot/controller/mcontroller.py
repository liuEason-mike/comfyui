from abc import ABC, abstractmethod

from marmot.mapp.marmot.view.error_view import ErrorView
from marmot.mapp.marmot.view.mview import MView
from flask import g


class MController(ABC):
    def __init__(self):
        self._error_view = ErrorView()

    @property
    @abstractmethod
    def view(self):
        """抽象属性，子类必须实现"""
        pass

    @property
    def error_view(self) -> MView:
        return self._error_view

    def render(self, data):
        if g.error_handler.has_errors():
            return self.error_view.render(g.error_handler.get_errors())

        return self.view.render(data)
