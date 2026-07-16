from abc import ABC, abstractmethod


class MView(ABC):

    @abstractmethod
    def to_dict(self, obj) -> dict:
        pass

    def render(self, data):
        """渲染数据为字典或列表字典"""
        if isinstance(data, list):
            if len(data) > 1:
                # 如果列表长度大于1，返回整个列表的字典格式
                return [self.to_dict(item) for item in data]
            elif len(data) == 1:
                # 如果列表长度为1，返回第一个元素的字典格式
                return self.to_dict(data[0])
            else:
                # 如果列表为空，返回空字典
                return {}
        return self.to_dict(data)
