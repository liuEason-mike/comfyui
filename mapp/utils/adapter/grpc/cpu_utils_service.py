from marmot.mapp.utils.model.utils import Utils
import marmot.mapp.utils.adapter.grpc.proto.utils_pb2 as utils_pb2
import marmot.mapp.utils.adapter.grpc.proto.utils_pb2_grpc as utils_pb2_grpc

class CPUUtilsServiceServicer(utils_pb2_grpc.UtilsServiceServicer):
    def __init__(self):
        self.model = Utils()

    def TranslateEnglishToChinese(self, request, context):
        try:
            # 调用模型生成头像
            english = self.model.translate_chinese_to_english(
                chinese=request.chinese
            )
            return utils_pb2.TranslateEnglishToChineseResponse(
                english=english
            )
        except Exception as e:
            print(e)
            return utils_pb2.TranslateEnglishToChineseResponse(
                english=""
            )


    # WAV转中文文本
    def TranslateWavToChinese(self, request, context):
        try:
            # 从请求中读取 WAV 文件路径并调用模型识别
            text = self.model.translate_wav_to_chinese(
                wav_path=request.wav_path
            )
            # 构造响应并返回识别文本
            return utils_pb2.TranslateWavToChineseResponse(
                text=text
            )
        except Exception as e:
            print(e)
            # 异常时返回空字符串
            return utils_pb2.TranslateWavToChineseResponse(
                text=""
            )
