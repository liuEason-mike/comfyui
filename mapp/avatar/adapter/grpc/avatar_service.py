from marmot.mapp.avatar.model.avatar import Avatar
import marmot.mapp.avatar.adapter.grpc.proto.avatar_pb2 as avatar_pb2
import marmot.mapp.avatar.adapter.grpc.proto.avatar_pb2_grpc as avatar_pb2_grpc


class AvatarServiceServicer(avatar_pb2_grpc.AvatarServiceServicer):
    def __init__(self):
        self.model = Avatar()

    def ChangeFace(self, request, context):
        try:
            task_id, latest_image_name = self.model.change_face(
                source_avatar=request.source_avatar,
                input_image=request.input_image,
                input_face_index=request.input_face_index,
                save_path=request.save_path,
            )

            return avatar_pb2.ChangeFaceResponse(
                task_id=task_id,  # 返回任务 ID
                message=latest_image_name  # 返回最新图片文件名
            )

        except Exception as e:
            # 如果发生异常，返回错误消息和失败标志
            return avatar_pb2.ChangeFaceResponse(
                task_id=0,  # 默认任务 ID 为 0
                message=str(e)  # 错误信息
            )

    def GenerateAvatar(self, request, context):
        try:
            # 调用 Avatar 类的 generate_avatar 方法
            task_id, latest_image_name = self.model.generate_avatar(
                description=request.text,
                seed=request.seed,
                save_path=request.save_path
            )

            # 返回任务 ID 和最新文件名
            return avatar_pb2.GenerateAvatarResponse(
                task_id=task_id,          # 返回任务 ID
                message=latest_image_name # 返回最新图片文件名
            )

        except Exception as e:
            # 如果发生异常，返回错误消息和失败标志
            return avatar_pb2.GenerateAvatarResponse(
                task_id=0,                # 默认任务 ID 为 0
                message=str(e)           # 错误信息
            )