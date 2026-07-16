# Generated-compatible gRPC bindings for parse_document.proto.
"""parse_document.proto 对应的 gRPC 客户端和服务端类。"""
import grpc

try:
    from . import parse_document_pb2 as parse__document__pb2
except ImportError:
    import parse_document_pb2 as parse__document__pb2


class ParseDocumentServiceStub(object):
    """ParseDocumentService 客户端存根。"""

    def __init__(self, channel):
        self.AnalyzeDocument = channel.unary_stream(
            "/parse_document.ParseDocumentService/AnalyzeDocument",
            request_serializer=parse__document__pb2.AnalyzeDocumentRequest.SerializeToString,
            response_deserializer=parse__document__pb2.AnalyzeDocumentResponse.FromString,
        )


class ParseDocumentServiceServicer(object):
    """ParseDocumentService 服务端基类。"""

    def AnalyzeDocument(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented!")
        raise NotImplementedError("Method not implemented!")


def add_ParseDocumentServiceServicer_to_server(servicer, server):
    rpc_method_handlers = {
        "AnalyzeDocument": grpc.unary_stream_rpc_method_handler(
            servicer.AnalyzeDocument,
            request_deserializer=parse__document__pb2.AnalyzeDocumentRequest.FromString,
            response_serializer=parse__document__pb2.AnalyzeDocumentResponse.SerializeToString,
        ),
    }
    generic_handler = grpc.method_handlers_generic_handler(
        "parse_document.ParseDocumentService",
        rpc_method_handlers,
    )
    server.add_generic_rpc_handlers((generic_handler,))


class ParseDocumentService(object):
    """实验性 API 入口，保持与 grpc_tools 生成文件风格一致。"""

    @staticmethod
    def AnalyzeDocument(
        request,
        target,
        options=(),
        channel_credentials=None,
        call_credentials=None,
        insecure=False,
        compression=None,
        wait_for_ready=None,
        timeout=None,
        metadata=None,
    ):
        return grpc.experimental.unary_stream(
            request,
            target,
            "/parse_document.ParseDocumentService/AnalyzeDocument",
            parse__document__pb2.AnalyzeDocumentRequest.SerializeToString,
            parse__document__pb2.AnalyzeDocumentResponse.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
        )
