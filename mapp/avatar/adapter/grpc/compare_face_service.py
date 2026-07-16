import  marmot.mapp.avatar.adapter.grpc.proto.compare_pb2 as compare_pb2
import  marmot.mapp.avatar.adapter.grpc.proto.compare_pb2_grpc as compare_pb2_grpc
from marmot.mapp.avatar.model.compare_face import CompareFace

class CompareFaceServiceServicer(compare_pb2_grpc.FaceCompareService):
    def __init__(self):
        self.model = CompareFace()

    def CompareFaces(self, request, context):
        try:
            # 获取请求中的目标图片路径和文件夹路径
            target_img_path = request.target_file
            avatar_dir = request.folder_path

            # 调用 Avatar 模型层的 compare_faces 方法进行人脸对比
            top_5_results = self.model.compare_faces(target_img_path, avatar_dir)

            # 构造 gRPC 响应
            response = compare_pb2.CompareResults()
            for idx, file_path, similarity in top_5_results:
                response.results.append(compare_pb2.CompareResult(
                    id=idx,
                    file_path=file_path,
                    percentage=similarity
                ))

            return response
        except Exception as e:
            return compare_pb2.CompareResults()

