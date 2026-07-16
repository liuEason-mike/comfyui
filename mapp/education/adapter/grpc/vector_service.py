import marmot.mapp.education.adapter.grpc.proto.vector_pb2 as vector_pb2
import marmot.mapp.education.adapter.grpc.proto.vector_pb2_grpc as vector_pb2_grpc
from marmot.mapp.education.model.vector import Vector

class VectorServiceServicer(vector_pb2_grpc.VectorServiceServicer):
    def __init__(self):
        self.search_engine = Vector()

    def InsertText(self, request, context):
        try:
            texts = list(request.texts)
            document_id = request.document_id
            ids = self.search_engine.insert_data(texts, document_id)

            return vector_pb2.InsertResponse(ids=ids, message="插入成功")
        except Exception as e:
            return vector_pb2.InsertResponse(ids=[], message=str(e))

    def SearchSimilarText(self, request, context):
        try:
            results = self.search_engine.search_similar_texts(
                query_text=request.query,
                top_k=request.top_k or 3,
                document_id=request.document_id,
                similarity_threshold=request.similarity_threshold or 0.6
            )

            reply = vector_pb2.SearchResponse()
            for item in results:
                reply.results.append(
                    vector_pb2.SearchResult(
                        similarity=item["similarity"],
                        document_id=item["document_id"],
                        text=item["text"]
                    )
                )
            return reply

        except Exception as e:
            context.set_details(str(e))
            context.set_code(500)
            return vector_pb2.SearchResponse()

