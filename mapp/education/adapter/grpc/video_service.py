import marmot.mapp.education.adapter.grpc.proto.video_pb2 as video_pb2
import marmot.mapp.education.adapter.grpc.proto.video_pb2_grpc as video_pb2_grpc
from marmot.mapp.education.model.video import Video

class VideoServiceServicer(video_pb2_grpc.VideoServiceServicer):
    def __init__(self):
        self.model = Video()

    def GenerateVideo(self, request, context):
        try:
            # 调用模型生成头像
            task_id, latest_video_name = self.model.generate_video(
                photo_path=request.photo_path,
                voice_path=request.voice_path,
                save_path=request.save_path,
            )
            return video_pb2.GenerateVideoResponse(
                task_id=task_id,  # 返回任务 ID
                message=latest_video_name  # 返回最新图片文件名
            )
        except Exception as e:
            return video_pb2.GenerateVideoResponse(
                task_id=0,  # 默认任务 ID 为 0
                message=str(e)  # 错误信息
            )

    def CombineManyAndConcat(self, request, context):
        try:
            # 将 proto 请求参数转换为模型参数
            inputs = [
            {"photo": item.photo, "video": item.video} 
            for item in request.inputs]
            fg_size = (request.foreground_width, request.foreground_height) if request.foreground_width > 0 and request.foreground_height > 0 else None
            final_path = self.model.combine_many_and_concat(
                inputs=inputs,  # 输入文件映射
                output_final_path=request.output_final_path,  # 输出路径
                foreground_size=fg_size,  # 前景尺寸
                overlay_position=request.overlay_position,  # 叠加位置
                overlay_margin=(request.overlay_margin_x, request.overlay_margin_y),  # 叠加边距
                preserve_alpha=request.preserve_alpha,  # 是否保留透明通道
                background_even_dims=request.background_even_dims,  # 背景尺寸偶数
                video_codec=request.video_codec or "libx264",  # 视频编码
                video_crf_combine=request.video_crf_combine or 18,  # 合成 CRF
                video_crf_concat=request.video_crf_concat or 23,  # 拼接 CRF
                video_preset=request.video_preset or "fast",  # 编码预设
                pix_fmt=request.pix_fmt or "yuv420p",  # 像素格式
                audio_codec=request.audio_codec or "aac",  # 音频编码
                audio_bitrate=request.audio_bitrate or "192k",  # 音频码率
                faststart=request.faststart,  # faststart
                overwrite=request.overwrite,  # 是否覆盖
                target_resolution=(request.target_width or 2560, request.target_height or 1440),  # 目标分辨率
                normalize_sar=request.normalize_sar,  # 标准化采样宽高比
            )
            # 返回成功响应
            return video_pb2.CombineManyAndConcatResponse(ok=True, message="ok", final_path=final_path)
        except Exception as e:
            # 返回失败响应
            return video_pb2.CombineManyAndConcatResponse(ok=False, message=str(e), final_path="")
