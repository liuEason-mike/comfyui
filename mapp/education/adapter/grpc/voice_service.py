import marmot.mapp.education.adapter.grpc.proto.voice_pb2 as voice_pb2
import marmot.mapp.education.adapter.grpc.proto.voice_pb2_grpc as voice_pb2_grpc
from marmot.mapp.education.model.voice import Voice

class VoiceServiceServicer(voice_pb2_grpc.VoiceServiceServicer):
    def __init__(self):
        self.model = Voice()

    def GenerateAudio(self, request, context):
        try:
            convert_to_wav = getattr(request, "convert_to_wav", False)
            # 确保转为布尔值（兼容整数 0/1 传参）
            convert_to_wav = bool(convert_to_wav)

            output_path = self.model.generate(
                ref_audio=request.ref_audio,
                ref_text=request.ref_text,
                output_dir=request.output_dir,
                gen_text=request.gen_text,
                emo_vector=request.emo_vector,
		convert_to_wav=convert_to_wav
            )
            return voice_pb2.VoiceResponse(
                task_id=0,
                audio_path=output_path
            )
        except Exception as e:
            return voice_pb2.VoiceResponse(
                task_id=0,
                audio_path=""  # 错误信息
            )
