# -*- coding: utf-8 -*-
"""parse_document.proto 的 Python 消息定义。

当前开发环境没有可用的 grpc_tools，本文件按 protoc 生成文件的结构
手写最小兼容实现，字段和 `parse_document.proto` 保持一致。
"""
from google.protobuf import descriptor as _descriptor
from google.protobuf import descriptor_pb2 as _descriptor_pb2
from google.protobuf import descriptor_pool as _descriptor_pool
from google.protobuf import symbol_database as _symbol_database
from google.protobuf.internal import builder as _builder

_sym_db = _symbol_database.Default()


def _field(message, name, number, label, field_type):
    """向 FileDescriptorProto 中追加一个字段。"""
    field = message.field.add()
    field.name = name
    field.number = number
    field.label = label
    field.type = field_type


def _build_serialized_file():
    """构建与 parse_document.proto 等价的描述符。"""
    proto = _descriptor_pb2.FileDescriptorProto()
    proto.name = "parse_document.proto"
    proto.package = "parse_document"
    proto.syntax = "proto3"

    request = proto.message_type.add()
    request.name = "AnalyzeDocumentRequest"
    _field(request, "request_id", 1, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(request, "file_path", 2, _descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, _descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(request, "images_path", 3, _descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, _descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(request, "user_prompt", 4, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(request, "model", 5, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(request, "temperature", 6, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT)
    _field(request, "top_p", 7, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT)
    _field(request, "stream", 8, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_BOOL)
    _field(request, "enable_thinking", 9, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_BOOL)

    response = proto.message_type.add()
    response.name = "AnalyzeDocumentResponse"
    _field(response, "request_id", 1, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(response, "parse_success", 2, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_BOOL)
    _field(response, "content", 3, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(response, "finished", 4, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_BOOL)
    _field(response, "finish_reason", 5, _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, _descriptor_pb2.FieldDescriptorProto.TYPE_STRING)

    service = proto.service.add()
    service.name = "ParseDocumentService"
    method = service.method.add()
    method.name = "AnalyzeDocument"
    method.input_type = ".parse_document.AnalyzeDocumentRequest"
    method.output_type = ".parse_document.AnalyzeDocumentResponse"
    method.server_streaming = True

    return proto.SerializeToString()


try:
    DESCRIPTOR = _descriptor_pool.Default().FindFileByName("parse_document.proto")
except KeyError:
    DESCRIPTOR = _descriptor_pool.Default().AddSerializedFile(_build_serialized_file())

_globals = globals()
_builder.BuildMessageAndEnumDescriptors(DESCRIPTOR, _globals)
_builder.BuildTopDescriptorsAndMessages(DESCRIPTOR, "parse_document_pb2", _globals)
if _descriptor._USE_C_DESCRIPTORS is False:
    DESCRIPTOR._options = None

# @@protoc_insertion_point(module_scope)
