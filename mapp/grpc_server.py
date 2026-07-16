import threading
from concurrent import futures
from threading import Thread
import logging
import grpc
import os
from marmot.mapp.comfyui_utils import import_custom_nodes

from marmot.mapp.avatar.adapter.grpc.avatar_service import AvatarServiceServicer
import marmot.mapp.avatar.adapter.grpc.proto.avatar_pb2 as avatar_pb2
import marmot.mapp.avatar.adapter.grpc.proto.avatar_pb2_grpc as avatar_pb2_grpc

from marmot.mapp.avatar.adapter.grpc.compare_face_service import CompareFaceServiceServicer
import marmot.mapp.avatar.adapter.grpc.proto.compare_pb2 as compare_pb2
import marmot.mapp.avatar.adapter.grpc.proto.compare_pb2_grpc as compare_pb2_grpc

from marmot.mapp.hotel.adapter.grpc.hotel_photo_service import HotelPhotoServiceServicer
import marmot.mapp.hotel.adapter.grpc.proto.hotel_photo_pb2 as hotel_pb2
import marmot.mapp.hotel.adapter.grpc.proto.hotel_photo_pb2_grpc as hotel_pb2_grpc

from marmot.mapp.vehicle.adapter.grpc.vehicle_service import VehicleServiceServicer
import marmot.mapp.vehicle.adapter.grpc.proto.vehicle_pb2 as vehicle_pb2
import marmot.mapp.vehicle.adapter.grpc.proto.vehicle_pb2_grpc as vehicle_pb2_grpc

from marmot.mapp.traffic_monitor.adapter.grpc.traffic_monitor_photo_service import TrafficMonitorPhotoServiceServicer
import marmot.mapp.traffic_monitor.adapter.grpc.proto.traffic_monitor_photo_pb2 as traffic_monitor_pb2
import marmot.mapp.traffic_monitor.adapter.grpc.proto.traffic_monitor_photo_pb2_grpc as traffic_monitor_pb2_grpc

from marmot.mapp.vehicle.adapter.grpc.change_plate_service import ChangePlateServiceServicer
import marmot.mapp.vehicle.adapter.grpc.proto.change_plate_pb2_grpc as change_plate_pb2_grpc
import marmot.mapp.vehicle.adapter.grpc.proto.change_plate_pb2 as change_plate_pb2

from marmot.mapp.education.adapter.grpc.courseware_service import CoursewareServiceServicer
import marmot.mapp.education.adapter.grpc.proto.courseware_pb2_grpc as courseware_pb2_grpc
import marmot.mapp.education.adapter.grpc.proto.courseware_pb2 as courseware_pb2

from marmot.mapp.education.adapter.grpc.voice_service import VoiceServiceServicer
import marmot.mapp.education.adapter.grpc.proto.voice_pb2_grpc as voice_pb2_grpc
import marmot.mapp.education.adapter.grpc.proto.voice_pb2 as voice_pb2

from marmot.mapp.education.adapter.grpc.document_service import DocumentServiceServicer
import marmot.mapp.education.adapter.grpc.proto.document_pb2_grpc as document_pb2_grpc
import marmot.mapp.education.adapter.grpc.proto.document_pb2 as document_pb2

from marmot.mapp.parse_document.adapter.grpc.parse_document_service import ParseDocumentServiceServicer
import marmot.mapp.parse_document.adapter.grpc.proto.parse_document_pb2_grpc as parse_document_pb2_grpc

from marmot.mapp.utils.adapter.grpc.cpu_utils_service import CPUUtilsServiceServicer
import marmot.mapp.utils.adapter.grpc.proto.utils_pb2_grpc as utils_pb2_grpc
import marmot.mapp.utils.adapter.grpc.proto.utils_pb2 as utils_pb2

from marmot.mapp.education.adapter.grpc.video_service import VideoServiceServicer
import marmot.mapp.education.adapter.grpc.proto.video_pb2_grpc as video_pb2_grpc
import marmot.mapp.education.adapter.grpc.proto.video_pb2 as video_pb2

from marmot.mapp.education.adapter.grpc.vector_service import VectorServiceServicer
import marmot.mapp.education.adapter.grpc.proto.vector_pb2_grpc as vector_pb2_grpc
import marmot.mapp.education.adapter.grpc.proto.vector_pb2 as vector_pb2

from marmot.mapp.railway.adapter.grpc.gateway_photo_service import GatewayPhotoServiceServicer
import marmot.mapp.railway.adapter.grpc.proto.gateway_photo_pb2 as gateway_photo_pb2
import marmot.mapp.railway.adapter.grpc.proto.gateway_photo_pb2_grpc as gateway_photo_pb2_grpc

# 单线程服务, 需要消耗GPU资源
def single_thread_serve(event):

    print("Waiting for multi-thread server to start...")

    # 等待 multi_thread 完成端口监听后再启动
    event.wait()  # 阻塞直到 multi_thread 调用 event.set()，即服务器准备好

    # 加载comfyui节点
    import_custom_nodes()

    """
    启动 gRPC 服务
    """
    # 创建 gRPC 服务器
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    device_mode = os.getenv("DEVICE", "GPU")
    # 添加服务
    avatar_pb2_grpc.add_AvatarServiceServicer_to_server(AvatarServiceServicer(), server)
    if device_mode == "GPU":
      hotel_pb2_grpc.add_HotelPhotoServiceServicer_to_server(HotelPhotoServiceServicer(), server)
      vehicle_pb2_grpc.add_VehicleServiceServicer_to_server(VehicleServiceServicer(), server)
      traffic_monitor_pb2_grpc.add_TrafficMonitorPhotoServiceServicer_to_server(TrafficMonitorPhotoServiceServicer(), server)
      voice_pb2_grpc.add_VoiceServiceServicer_to_server(VoiceServiceServicer(), server)
      video_pb2_grpc.add_VideoServiceServicer_to_server(VideoServiceServicer(), server)
      #gateway_photo_pb2_grpc.add_GatewayPhotoServiceServicer_to_server(GatewayPhotoServiceServicer(), server)

    # 设置监听端口
    server.add_insecure_port("[::]:50051")
    logging.info("comfyui gRPC server is running on port 50051")

    # 启动服务器
    server.start()
    server.wait_for_termination()

# 多线程运行服务, 不需要消耗GPU资源
def multi_thread_serve(event):
    """
    启动 gRPC 服务
    """
    # 创建 gRPC 服务器
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=20))
    change_plate_pb2_grpc.add_ChangePlateServiceServicer_to_server(ChangePlateServiceServicer(), server)
    utils_pb2_grpc.add_UtilsServiceServicer_to_server(CPUUtilsServiceServicer(), server)
    compare_pb2_grpc.add_FaceCompareServiceServicer_to_server(CompareFaceServiceServicer(), server)
    courseware_pb2_grpc.add_CoursewareServiceServicer_to_server(CoursewareServiceServicer(), server)
    document_pb2_grpc.add_DocumentServiceServicer_to_server(DocumentServiceServicer(), server)
    parse_document_pb2_grpc.add_ParseDocumentServiceServicer_to_server(ParseDocumentServiceServicer(), server)
    vector_pb2_grpc.add_VectorServiceServicer_to_server(VectorServiceServicer(), server)

    # 设置监听端口
    server.add_insecure_port("[::]:50052")
    print("common gRPC server is running on port 50052")

    # 启动服务器
    server.start()

     # 通知 single_thread 服务器已经准备好
    event.set()  # 通知 single_thread 启动

    server.wait_for_termination()


def serve():
    # 创建一个 Event 用于线程间同步
    event = threading.Event()

    single_thread = Thread(target=single_thread_serve, args=(event,), daemon=True)
    multi_thread = Thread(target=multi_thread_serve, args=(event,), daemon=True)
    single_thread.start()
    multi_thread.start()

    single_thread.join()
    multi_thread.join()
