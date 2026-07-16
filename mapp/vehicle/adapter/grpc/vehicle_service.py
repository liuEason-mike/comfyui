from marmot.mapp.vehicle.model.vehicle import Vehicle
import marmot.mapp.vehicle.adapter.grpc.proto.vehicle_pb2 as vehicle_pb2
import marmot.mapp.vehicle.adapter.grpc.proto.vehicle_pb2_grpc as vehicle_pb2_grpc

class VehicleServiceServicer(vehicle_pb2_grpc.VehicleServiceServicer):
    def __init__(self):
        self.model = Vehicle()

    def GenerateVehicle(self, request, context):
        try:
            # 调用 Vehicle 类的 generate_vehicle 方法
            task_id, latest_image_name = self.model.generate_vehicle(
                description=request.text,
                seed=request.seed,
                save_path=request.save_path
            )

            # 返回任务 ID 和最新文件名
            return vehicle_pb2.GenerateVehicleResponse(
                task_id=task_id,          # 返回任务 ID
                message=latest_image_name # 返回最新图片文件名
            )

        except Exception as e:
            # 如果发生异常，返回错误消息和失败标志
            return vehicle_pb2.GenerateVehicleResponse(
                task_id=0,                # 默认任务 ID 为 0
                message=str(e)           # 错误信息
            )
