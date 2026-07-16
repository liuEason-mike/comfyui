## 安装

### 1. 安装 gRPC 和 Protocol Buffers

```
pip install grpcio grpcio-tools -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 编译 `.proto` 文件

#### 2.1 python

```
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. avatar.proto
```

生成结果：

* avatar_pb2.py：用于消息定义。
* avatar_pb2_grpc.py：用于服务定义。

#### 2.2 go

