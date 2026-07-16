from abc import ABC, abstractmethod


# 父类 Command，定义模板方法
class MCommand(ABC):
    def execute(self):
        """模板方法：执行命令，调用子类实现的 executeAction 和 recordAction 方法"""
        self.executeAction()  # 调用具体执行逻辑
        self.recordAction()  # 调用具体记录日志逻辑

    @abstractmethod
    def executeAction(self):
        """子类必须实现的执行命令的具体方法"""
        pass

    @abstractmethod
    def recordAction(self):
        """子类必须实现的记录日志的具体方法"""
        pass
