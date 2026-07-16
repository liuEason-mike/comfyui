from marmot.mapp.hotel.model.photo import Photo
import marmot.mapp.hotel.adapter.grpc.proto.hotel_photo_pb2 as hotel_photo_pb2
import marmot.mapp.hotel.adapter.grpc.proto.hotel_photo_pb2_grpc as hotel_photo_pb2_grpc


class HotelPhotoServiceServicer(hotel_photo_pb2_grpc.HotelPhotoServiceServicer):
    def __init__(self):
        self.model = Photo()

    def GeneratePhoto(self, request, context):
        try:
            # 调用模型生成头像
            task_id, latest_image_name =  self.model.generate_hotel_photo(
                hotel_base_photo_description=request.hotel_base_photo_description,
                seed=request.seed,
                save_path=request.save_path,
                source_avatar_path=request.source_avatar_path,
            )
            return hotel_photo_pb2.GenerateHotelPhotoResponse(
                task_id=task_id,  # 返回任务 ID
                message=latest_image_name  # 返回最新图片文件名
            )
        except Exception as e:
            return hotel_photo_pb2.GenerateHotelPhotoResponse(
                task_id=0,  # 默认任务 ID 为 0
                message=str(e)  # 错误信息
            )
