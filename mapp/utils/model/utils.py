from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os
import json
import wave
from vosk import Model, KaldiRecognizer

class Utils:
    def __init__(self):
        # 设置本地模型路径 (需提前下载好模型文件)
        model_dir = "/data/models/opus-mt-zh-e"  # 替换为你的模型目录路径

        # 加载本地模型和分词器
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)

    def translate_chinese_to_english(self, chinese: str) -> str:

        """
        中译英离线翻译函数
        :param chinese: 输入的中文字符串
        :return: 翻译后的英文字符串
        """
        try:
            # 编码输入文本
            inputs = self.tokenizer(
                chinese,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            )

            # 生成翻译结果
            translated = self.model.generate(
                inputs.input_ids,
                max_length=512,
                num_beams=4,
                early_stopping=True
            )

            # 解码输出
            return self.tokenizer.decode(translated[0], skip_special_tokens=True)

        except Exception as e:
            return f"翻译失败: {str(e)}"


    def translate_wav_to_chinese(self, wav_path: str) -> str:

        """
        语音转中文（基于 Vosk）
        :param wav_path: 输入的 WAV 文件路径
        :return: 识别出的中文文本；异常时返回错误信息字符串
        """
        try:
            path_prefix = os.environ.get('OUTPUT_PATH', '')
            local_wav_path = wav_path if os.path.isabs(wav_path) else os.path.join(path_prefix, wav_path.lstrip("/").lstrip("\\"))
            wf = wave.open(local_wav_path, "rb")
            try:
                if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                    print("警告: wav 文件不是单声道16bit PCM，可能需要先转换")

                rec = KaldiRecognizer(self.vosk_model, wf.getframerate())
                results = []

                while True:
                    data = wf.readframes(4000)
                    if len(data) == 0:
                        break
                    if rec.AcceptWaveform(data):
                        res = json.loads(rec.Result())
                        text = res.get("text", "")
                        if text:
                            results.append(text)

                final_res = json.loads(rec.FinalResult())
                final_text = final_res.get("text", "")
                if final_text:
                    results.append(final_text)

                return " ".join(results).strip()
            finally:
                wf.close()
        except Exception as e:
            return f"转写失败: {str(e)}"