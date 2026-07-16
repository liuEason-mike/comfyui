from abc import ABC


class MObject(ABC):
    def __init__(self, uid: int):
        self._uid: int = uid

    @property
    def uid(self):
        return self._uid

    @uid.setter
    def uid(self, value):
        self._uid = value
