```
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. courseware.proto
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. voice.proto
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. video.proto
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. document.proto
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. vector.proto
```
