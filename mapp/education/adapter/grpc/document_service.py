import marmot.mapp.education.adapter.grpc.proto.document_pb2 as document_pb2
import marmot.mapp.education.adapter.grpc.proto.document_pb2_grpc as document_pb2_grpc
from marmot.mapp.education.model.document import Document

class DocumentServiceServicer(document_pb2_grpc.DocumentServiceServicer):
    def Parse(self, request, context):
        try:
            processor = Document(request.file_path)

            # 参数处理（明确支持 overlap_percentage=0）
            chunk_range = (
                request.chunk_range.min_size if request.HasField("chunk_range") else 800,
                request.chunk_range.max_size if request.HasField("chunk_range") else 3000
            )
            overlap_percentage = max(0.0, request.overlap_percentage)  # 确保不小于0

            for chunk in processor.parse(
                chunk_range=chunk_range,
                overlap_percentage=overlap_percentage  # 允许传0
            ):
                if chunk["error"]:
                    yield document_pb2.DocumentChunk(error=chunk["error"])
                else:
                    # 构造响应（overlap字段可为空字符串）
                    yield document_pb2.DocumentChunk(
                        data=document_pb2.ChunkData(
                            text=chunk["text"],
                            overlap=chunk["overlap"],  # 当overlap_percentage=0时这里会是""
                            metadata=document_pb2.ChunkMetadata(
                                chunk_id=str(chunk["metadata"]["chunk_id"]),
                                length=chunk["metadata"]["length"],
                                source=chunk["metadata"]["source"]
                            )
                        )
                    )

        except Exception as e:
            yield document_pb2.DocumentChunk(error=str(e))
