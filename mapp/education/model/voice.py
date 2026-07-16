from marmot.mapp.comfyui_utils import (NODE_CLASS_MAPPINGS, get_value_at_index)
import traceback
import torch
import os
import subprocess
import gc

class Voice:
    def __init__(self):
        self.loadaudio = NODE_CLASS_MAPPINGS["LoadAudio"]()
        self.text_multiline = NODE_CLASS_MAPPINGS["Text Multiline"]()
        self.indextts2run = NODE_CLASS_MAPPINGS["IndexTTS2Run"]()
        self.saveaudio = NODE_CLASS_MAPPINGS["SaveAudio"]()

    def generate(self, ref_audio, ref_text, gen_text, output_dir, emo_vector="", convert_to_wav=False):
        # 支持0（False）/1（True），0是返回flac，1转为wav
        convert_to_wav = bool(convert_to_wav)
        try:
            print("Loading audio...")
            loadaudio_11 = self.loadaudio.load(audio=ref_audio)
            print("Audio loaded")
        except Exception as e:
            print("Error in loadaudio.load:")
            print(f"Exception type: {type(e)}")  # 打印异常类型
            print(f"Exception message: {str(e)}")  # 打印异常信息
            return
        
        # Try generating text
        try:
            print("Generating text...")
            text_multiline_13 = self.text_multiline.text_multiline(text=gen_text)
            print("Text generated")
        except Exception as e:
            print("Error in text_multiline.text_multiline:")
            traceback.print_exc()  # Detailed error traceback
            return
        with torch.inference_mode():

            indextts2run_10 = self.indextts2run.clone(
                top_k=30,
                top_p=0.8,
                temperature=0.8,
                num_beams=3,
                max_mel_tokens=1500,
                max_text_tokens_per_sentence=120,
                custom_cuda_kernel=False,
                deepspeed=False,
                unload_model=True,
                emo_alpha=1,
                emo_vector=emo_vector,
                use_emo_text=False,
                emo_text="",
                use_random=False,
                emo_alpha_s2=1,
                emo_vector_s2="",
                use_emo_text_s2=False,
                emo_text_s2="",
                use_random_s2=False,
                audio=get_value_at_index(loadaudio_11, 0),
                text=get_value_at_index(text_multiline_13, 0),
            )

            saveaudio_15 = self.saveaudio.save_flac(
                filename_prefix=output_dir,
                audio=get_value_at_index(indextts2run_10, 0),
            )

            
            audio_info = saveaudio_15['ui']['audio'][0]
            print(f"audio_info: {audio_info}")
            target_dir = audio_info['subfolder']
            audio_name = audio_info['filename']
            flac_path = os.path.join(target_dir, audio_name)

            # 根据 convert_to_wav 决定是否转换
            if convert_to_wav:
                wav_path = os.path.join(target_dir, audio_name.replace('.flac', '.wav'))
                self.flac_to_wav(flac_path, wav_path)
                print(f"已转换为WAV，路径：{wav_path}")
                return os.path.basename(wav_path)
            else:
                # 不需要转WAV：直接返回FLAC文件名（保持原路径逻辑）
                print(f"不转换，返回FLAC，路径：{flac_path}")
                return os.path.basename(flac_path)

    def flac_to_wav(self, flac_path, wav_path, mono=True, target_sr=16000):
        prefix = os.environ.get('OUTPUT_PATH', '')
        # 1. 复用原逻辑：拼接 FLAC 和 WAV 的绝对路径
        local_flac = os.path.join(prefix, str(flac_path).lstrip('/').lstrip('\\'))
        local_wav = os.path.join(prefix, str(wav_path).lstrip('/').lstrip('\\'))
        print(f"FLAC 路径：{local_flac}")
        print(f"目标 WAV 路径：{local_wav}")

        # 2. 确保输出目录存在（否则 FFmpeg 转换失败）
        out_dir = os.path.dirname(local_wav) or "."
        os.makedirs(out_dir, exist_ok=True)

        # 3. 构建 FFmpeg 命令（核心：调用你指定的 FFmpeg 命令）
        # 命令逻辑：-i 输入FLAC -ar 16kHz -ac 1单声道 -sample_fmt s16 16位PCM 输出WAV
        ffmpeg_cmd = [
            "ffmpeg",
            "-i", local_flac,          # 输入 FLAC 绝对路径
            "-ar", str(target_sr),     # 采样率（默认16000Hz）
            "-ac", "1" if mono else "2",  # 声道：单声道（默认）或立体声
            "-sample_fmt", "s16",      # 位深：16位PCM（Unity支持）
            "-y",                      # 可选：覆盖已存在的 WAV 文件（无需手动删除）
            local_wav                  # 输出 WAV 绝对路径
        ]

        try:
            # 4. 执行 FFmpeg 命令（捕获输出，便于调试）
            result = subprocess.run(
                ffmpeg_cmd,
                capture_output=True,  # 捕获命令输出（stdout/stderr）
                text=True,            # 输出转为字符串
                check=True            # 命令执行失败时抛出异常
            )
            print(f"FFmpeg 转换成功！输出日志：{result.stdout}")
        except subprocess.CalledProcessError as e:
            # 命令执行失败（如 FFmpeg 未安装、路径错误）
            print(f"FFmpeg 转换失败！错误日志：{e.stderr}")
            raise  # 抛出异常，让调用方感知失败（可选，也可返回 None）
        # 5. 保持原函数返回值：相对路径（不影响原有调用逻辑）
        return str(wav_path).lstrip('/').lstrip('\\')
	

