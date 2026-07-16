from marmot.mapp.traffic_monitor.model.traffic_monitor import TrafficMonitor
import marmot.mapp.traffic_monitor.adapter.grpc.proto.traffic_monitor_photo_pb2 as traffic_monitor_photo_pb2
import marmot.mapp.traffic_monitor.adapter.grpc.proto.traffic_monitor_photo_pb2_grpc as traffic_monitor_photo_pb2_grpc

class TrafficMonitorPhotoServiceServicer(traffic_monitor_photo_pb2_grpc.TrafficMonitorPhotoServiceServicer):
    def __init__(self):
        self.model = TrafficMonitor()

    def GenerateStrategyPhoto(self, request, context):
        try:
            # 调用模型生成头像
            task_id, latest_image_name = self.model.generate_strategy_monitor_photo(
                description=request.description,
                seed=request.seed,
                save_path=request.save_path
            )
            return traffic_monitor_photo_pb2.GenerateStrategyTrafficMonitorPhotoResponse(
                task_id=task_id,  # 返回任务 ID
                message=latest_image_name  # 返回最新图片文件名
            )
        except Exception as e:
            return traffic_monitor_photo_pb2.GenerateStrategyTrafficMonitorPhotoResponse(
                task_id=0,  # 默认任务 ID 为 0
                message=str(e)  # 错误信息
            )

    def GeneratePhoto(self, request, context):
        try:
            # 调用模型生成头像
            task_id, latest_image_name = self.model.generate_monitor_photo(
                description=request.description,
                seed=request.seed,
                save_path=request.save_path,
                source_avatar_path=request.source_avatar_path,
            )
            return traffic_monitor_photo_pb2.GenerateTrafficMonitorPhotoResponse(
                task_id=task_id,  # 返回任务 ID
                message=latest_image_name  # 返回最新图片文件名
            )
        except Exception as e:
            return traffic_monitor_photo_pb2.GenerateTrafficMonitorPhotoResponse(
                task_id=0,  # 默认任务 ID 为 0
                message=str(e)  # 错误信息
            )