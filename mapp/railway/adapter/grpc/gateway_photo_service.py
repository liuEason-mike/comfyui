from marmot.mapp.railway.model.gateway_photo import GatewayPhoto
import marmot.mapp.railway.adapter.grpc.proto.gateway_photo_pb2 as gateway_photo_pb2
import marmot.mapp.railway.adapter.grpc.proto.gateway_photo_pb2_grpc as gateway_photo_pb2_grpc

class GatewayPhotoServiceServicer(gateway_photo_pb2_grpc.GatewayPhotoServiceServicer):
    def __init__(self):
        self.model = GatewayPhoto()

    def GeneratePhoto(self, request, context):
        try:
            task_id, latest_image_name = self.model.generate_gateway_photo(
                description=request.description,
                save_path=request.save_path,
                source_avatar_path=request.source_avatar_path,
                background_image_path=request.background_image_path
            )

            # 返回任务 ID 和最新文件名
            return gateway_photo_pb2.GenerateGatewayPhotoResponse(
                task_id=task_id,          # 返回任务 ID
                message=latest_image_name # 返回最新图片文件名
            )

        except Exception as e:
            # 如果发生异常，返回错误消息和失败标志
            return gateway_photo_pb2.GenerateGatewayPhotoResponse(
                task_id=0,                # 默认任务 ID 为 0
                message=str(e)           # 错误信息
            )

