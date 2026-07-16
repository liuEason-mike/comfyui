from marmot.mapp.vehicle.model.change_plate import ChangePlate
import marmot.mapp.vehicle.adapter.grpc.proto.change_plate_pb2 as change_plate_pb2
import marmot.mapp.vehicle.adapter.grpc.proto.change_plate_pb2_grpc as change_plate_pb2_grpc

class ChangePlateServiceServicer(change_plate_pb2_grpc.ChangePlateServiceServicer):
    def __init__(self):
        self.model = ChangePlate()

    def ChangePlate(self, request, context):
        try:
            save_path = self.model.change_plate(
                src_image=request.src_image,
                plate_image=request.plate_image,
                save_path=request.save_path
            )

            # 返回任务 ID 和最新文件名
            return change_plate_pb2.GenerateChangePlateResponse(
                message=save_path # 返回最新图片文件名
            )

        except Exception as e:
            # 如果发生异常，返回错误消息和失败标志
            return change_plate_pb2.GenerateChangePlateResponse(
                message=str(e)           # 错误信息
            )