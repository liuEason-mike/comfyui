"""视频合成模块：基于 WanVidec 系列节点将静态图与音频合成视频。"""
from marmot.mapp.comfyui_utils import (NODE_CLASS_MAPPINGS, get_value_at_index)
from marmot.mapp.common.model.utils import Utils
import random
import torch
import subprocess
from pathlib import Path
from typing import Dict, Tuple, List
import os
import datetime

class Video(Utils):
    """封装 WanVideo/CLIPVision/Wav2Vec/多音轨嵌入的图转视频流程。"""
    def __init__(self):
        self.wanvideotorchcompilesettings = NODE_CLASS_MAPPINGS[
            "WanVideoTorchCompileSettings"
        ]()
        self.wanvideovaeloader = NODE_CLASS_MAPPINGS["WanVideoVAELoader"]()
        self.clipvisionloader = NODE_CLASS_MAPPINGS["CLIPVisionLoader"]()
        self.wanvideoblockswap = NODE_CLASS_MAPPINGS["WanVideoBlockSwap"]()
        self.wanvideoloraselect = NODE_CLASS_MAPPINGS["WanVideoLoraSelect"]()
        self.wanvideotextencodecached = NODE_CLASS_MAPPINGS["WanVideoTextEncodeCached"]()
        self.downloadandloadwav2vecmodel = NODE_CLASS_MAPPINGS[
            "DownloadAndLoadWav2VecModel"
        ]()
        self.multitalkmodelloader = NODE_CLASS_MAPPINGS["MultiTalkModelLoader"]()
        self.loadimage = NODE_CLASS_MAPPINGS["LoadImage"]()
        self.loadaudio = NODE_CLASS_MAPPINGS["LoadAudio"]()
        self.wanvideomodelloader = NODE_CLASS_MAPPINGS["WanVideoModelLoader"]()
        self.layerutility_imagescalebyaspectratio_v2 = NODE_CLASS_MAPPINGS[
            "LayerUtility: ImageScaleByAspectRatio V2"
        ]()
        self.wanvideoclipvisionencode = NODE_CLASS_MAPPINGS["WanVideoClipVisionEncode"]()
        self.wanvideoimagetovideomultitalk = NODE_CLASS_MAPPINGS[
            "WanVideoImageToVideoMultiTalk"
        ]()
        self.audioseparation = NODE_CLASS_MAPPINGS["AudioSeparation"]()
        self.multitalkwav2vecembeds = NODE_CLASS_MAPPINGS["MultiTalkWav2VecEmbeds"]()
        self.wanvideosampler = NODE_CLASS_MAPPINGS["WanVideoSampler"]()
        self.wanvideodecode = NODE_CLASS_MAPPINGS["WanVideoDecode"]()
        self.easy_imagerembg = NODE_CLASS_MAPPINGS["easy imageRemBg"]()
        self.vhs_videocombine = NODE_CLASS_MAPPINGS["VHS_VideoCombine"]()

        pass

    def generate_video(self, photo_path: str, voice_path: str, save_path: str)-> tuple:
        """
        根据输入图像与音频生成视频。

        参数:
            photo_path (str): 输入图片路径。
            voice_path (str): 输入音频路径。
            save_path (str): 输出前缀。

        返回:
            tuple[int, str]: 任务 ID 与生成视频文件名（webm, `yuva420p`）。

        说明:
            - 关键节点: WanVideoModelLoader, WanVideoSampler, WanVideoDecode,
              AudioSeparation, MultiTalkWav2VecEmbeds, VHS_VideoCombine
        """
        # logging.info("generate_video")
        wanvideotorchcompilesettings_5 = self.wanvideotorchcompilesettings.set_args(
            backend="inductor",
            fullgraph=False,
            mode="default",
            dynamic=False,
            dynamo_cache_size_limit=64,
            compile_transformer_blocks_only=True,
            dynamo_recompile_limit=128,
        )

        wanvideovaeloader_8 = self.wanvideovaeloader.loadmodel(model_name="Wan2_1_VAE_bf16.safetensors", precision="bf16")
        torch.cuda.empty_cache()

        clipvisionloader_15 = self.clipvisionloader.load_clip(clip_name="clip_vision_h.safetensors")
        torch.cuda.empty_cache()

        wanvideoblockswap_22 = self.wanvideoblockswap.setargs(
            blocks_to_swap=30,
            offload_img_emb=False,
            offload_txt_emb=False,
            use_non_blocking=True,
            vace_blocks_to_swap=0,
            prefetch_blocks=0,
            block_swap_debug=False,
        )

        wanvideoloraselect_23 = self.wanvideoloraselect.getlorapath(
            lora="Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank32.safetensors",
            strength=1,
            low_mem_load=False,
            merge_loras=False,
            unique_id=7652942476362084953,
        )

        wanvideotextencodecached_24 = self.wanvideotextencodecached.process(
            model_name="umt5-xxl-enc-fp8_e4m3fn.safetensors",
            precision="bf16",
            positive_prompt="一个人在说话",
            negative_prompt="bright tones, overexposed, static, blurred details, subtitles, paintings, works, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards, cartoonish",
            quantization="disabled",
            use_disk_cache=False,
            device="gpu",
        )
        torch.cuda.empty_cache()

        downloadandloadwav2vecmodel_26 = self.downloadandloadwav2vecmodel.loadmodel(
            model="TencentGameMate/chinese-wav2vec2-base",
            base_precision="fp16",
            load_device="main_device",
        )
        torch.cuda.empty_cache()

        multitalkmodelloader_27 = self.multitalkmodelloader.loadmodel(
            model="Wan2_1-InfiniTetalk-Single_fp16.safetensors"
        )

        loadimage_39 = self.loadimage.load_image(image=photo_path)

        loadaudio_40 = self.loadaudio.load(audio=voice_path)

        with torch.inference_mode():
            wanvideomodelloader_6 = self.wanvideomodelloader.loadmodel(
                model="Wan2_1-I2V-14B-720P_fp8_e4m3fn.safetensors",
                base_precision="fp16_fast",
                quantization="disabled",
                load_device="offload_device",
                attention_mode="sdpa",
                compile_args=get_value_at_index(wanvideotorchcompilesettings_5, 0),
                block_swap_args=get_value_at_index(wanvideoblockswap_22, 0),
                lora=get_value_at_index(wanvideoloraselect_23, 0),
                multitalk_model=get_value_at_index(multitalkmodelloader_27, 0),
            )
            torch.cuda.empty_cache()

            layerutility_imagescalebyaspectratio_v2_54 = (
                self.layerutility_imagescalebyaspectratio_v2.image_scale_by_aspect_ratio(
                    aspect_ratio="original",
                    proportional_width=1,
                    proportional_height=1,
                    fit="letterbox",
                    method="lanczos",
                    round_to_multiple="128",
                    scale_to_side="longest",
                    scale_to_length=768,
                    background_color="#000000",
                    image=get_value_at_index(loadimage_39, 0),
                )
            )
            torch.cuda.empty_cache()

            wanvideoclipvisionencode_14 = self.wanvideoclipvisionencode.process(
                strength_1=1,
                strength_2=1,
                crop="center",
                combine_embeds="average",
                force_offload=True,
                tiles=0,
                ratio=0.5,
                clip_vision=get_value_at_index(clipvisionloader_15, 0),
                image_1=get_value_at_index(layerutility_imagescalebyaspectratio_v2_54, 0),
            )
            torch.cuda.empty_cache()

            wanvideoimagetovideomultitalk_16 = self.wanvideoimagetovideomultitalk.process(
                width=get_value_at_index(layerutility_imagescalebyaspectratio_v2_54, 3),
                height=get_value_at_index(layerutility_imagescalebyaspectratio_v2_54, 4),
                frame_window_size=81,
                motion_frame=9,
                force_offload=True,
                colormatch="disabled",
                tiled_vae=False,
                mode="auto",
                output_path="",
                vae=get_value_at_index(wanvideovaeloader_8, 0),
                start_image=get_value_at_index(layerutility_imagescalebyaspectratio_v2_54, 0),
                clip_embeds=get_value_at_index(wanvideoclipvisionencode_14, 0),
            )
            torch.cuda.empty_cache()

            audioseparation_42 = self.audioseparation.main(
                chunk_fade_shape="linear",
                chunk_length=10,
                chunk_overlap=0.1,
                audio=get_value_at_index(loadaudio_40, 0),
            )
            torch.cuda.empty_cache()

            multitalkwav2vecembeds_33 = self.multitalkwav2vecembeds.process(
                normalize_loudness=True,
                num_frames=1000,
                fps=25,
                audio_scale=1,
                audio_cfg_scale=1,
                multi_audio_type="para",
                wav2vec_model=get_value_at_index(downloadandloadwav2vecmodel_26, 0),
                audio_1=get_value_at_index(audioseparation_42, 3),
            )
            torch.cuda.empty_cache()

            wanvideosampler_12 = self.wanvideosampler.process(
                steps=4,
                cfg=1.0000000000000002,
                shift=11.000000000000002,
                seed=random.randint(1, 2**64),
                force_offload=True,
                scheduler="dpm++_sde",
                riflex_freq_index=0,
                denoise_strength=1,
                batched_cfg=False,
                rope_function="comfy",
                start_step=0,
                end_step=-1,
                add_noise_to_samples=False,
                model=get_value_at_index(wanvideomodelloader_6, 0),
                image_embeds=get_value_at_index(wanvideoimagetovideomultitalk_16, 0),
                text_embeds=get_value_at_index(wanvideotextencodecached_24, 0),
                multitalk_embeds=get_value_at_index(multitalkwav2vecembeds_33, 0),
            )
            torch.cuda.empty_cache()

            wanvideodecode_10 = self.wanvideodecode.decode(
                enable_vae_tiling=False,
                tile_x=272,
                tile_y=272,
                tile_stride_x=144,
                tile_stride_y=128,
                normalization="default",
                vae=get_value_at_index(wanvideovaeloader_8, 0),
                samples=get_value_at_index(wanvideosampler_12, 0),
            )
            torch.cuda.empty_cache()

            easy_imagerembg_49 = self.easy_imagerembg.remove(
                rem_mode="RMBG-2.0",
                image_output="Hide",
                save_prefix="temp-video",
                torchscript_jit=False,
                add_background="none",
                refine_foreground=False,
                images=get_value_at_index(wanvideodecode_10, 0),
            )
            torch.cuda.empty_cache()

            vhs_videocombine_3 = self.vhs_videocombine.combine_video(
                frame_rate=25,
                loop_count=0,
                filename_prefix=save_path,
                format="video/webm",
                pix_fmt="yuva420p",
                crf=20,
                save_metadata=True,
                trim_to_audio=False,
                pingpong=False,
                save_output=True,
                images=get_value_at_index(easy_imagerembg_49, 0),
                audio=get_value_at_index(loadaudio_40, 0),
                unique_id=13724812987274538309,
            )

            video_info = vhs_videocombine_3["ui"]["gifs"][0]
            video_name = video_info["filename"]


            del loadimage_39, loadaudio_40
            del wanvideoimagetovideomultitalk_16, wanvideosampler_12, wanvideodecode_10
            del easy_imagerembg_49, vhs_videocombine_3
            del multitalkwav2vecembeds_33, wanvideotextencodecached_24
            del clipvisionloader_15, wanvideovaeloader_8, multitalkmodelloader_27
            del downloadandloadwav2vecmodel_26, wanvideomodelloader_6

            import gc
            gc.collect()
            torch.cuda.empty_cache()

            return 0, video_name

    def concat_slide_videos(
	self,
        segments: List[str],
        output_path: str,
        target_resolution: Tuple[int, int] = (2560, 1440),
        normalize_sar: bool = True,
        video_codec: str = "libx264",
        video_crf: int = 23,
        video_preset: str = "fast",
        audio_codec: str = "aac",
        audio_bitrate: str = "192k",
        overwrite: bool = True,
    ) -> None:
        """将多个中间视频段统一分辨率并拼接为一个 MP4。

        参数说明：
        - segments：按顺序传入的中间段路径列表（每段应包含视频与音频）。
        - output_path：拼接输出的 MP4 路径。
        - target_resolution：统一到的分辨率，默认 2560x1440。
        - normalize_sar：是否在每路视频末尾追加 setsar=1，以避免 concat 因采样纵横比不一致失败。
        - 其余编码参数与现有脚本保持一致。
        """
        w, h = target_resolution
        # 【强制目标分辨率为偶数】
        w = w if w % 2 == 0 else w - 1
        h = h if h % 2 == 0 else h - 1
        target_resolution = (w, h)

        if not segments:
            raise ValueError("segments is empty: 需要至少一个输入视频段")
        inputs = []
        for p in segments:
            if not Path(p).exists():
                raise FileNotFoundError(f"segment not found: {p}")
            inputs.append(str(p))
        out_p = Path(output_path)
        # 为每路输入构造滤镜：缩放至目标分辨率的最接近值，居中填充，按需 setsar=1
        parts = []
        labels = []
        for i in range(len(inputs)):
            vlab = f"v{i}"
            alab = f"a{i}"
            chain = f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
            if normalize_sar:
                chain += ",setsar=1"
            chain += f"[{vlab}];[{i}:a]anull[{alab}]"
            parts.append(chain)
            labels.append(f"[{vlab}][{alab}]")
        # 将所有标记的轨道连接为 concat 输入，然后输出 [vout][aout]
        concat_inputs = "".join(labels)
        filter_complex = ";".join(parts + [f"{concat_inputs}concat=n={len(inputs)}:v=1:a=1[vout][aout]"])
        cmd: List[str] = [
            "ffmpeg",
            "-y",
        ]
        for inp in inputs:
            cmd.extend(["-i", inp])
        # 指定滤镜与编码参数，映射拼接后的轨道到输出
        cmd.extend([
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx265",
            "-preset",
            video_preset,
            "-crf",
            str(video_crf),
            "-pix_fmt",
            "yuva420p",
            "-c:a",
            audio_codec,
            "-b:a",
            audio_bitrate,
            "-movflags",
            "+faststart",
            str(out_p),
        ])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout)

    def get_media_dimensions(self, media_path: str) -> Tuple[int, int]:
        """获取图片/视频的宽高（兼容PNG/WebM）"""
        cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=p=0",
            str(media_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"获取尺寸失败: {result.stderr}")
        try:
            width, height = map(int, result.stdout.strip().split(','))
            return width, height
        except ValueError:
            raise RuntimeError(f"解析尺寸失败: {result.stdout}")


    def combine_many_and_concat(
        self,
        inputs: List[Dict[str, str]],
        output_final_path: str,
        overlay_position: int = 3,  # 默认调整为右下角
        foreground_ratio: float = 0.3,
        foreground_size: Tuple[int, int] | None = None,
        overlay_margin: Tuple[int, int] = (0, 0),  # 默认去除边距
        preserve_alpha: bool = True,
        background_even_dims: bool = True,
        video_codec: str = "libx264",
        video_crf_combine: int = 18,
        video_crf_concat: int = 23,
        video_preset: str = "fast",
        pix_fmt: str = "yuva420p",  # 保留透明通道格式
        audio_codec: str = "aac",
        audio_bitrate: str = "192k",
        faststart: bool = True,
        overwrite: bool = True,
        target_resolution: Tuple[int, int] = (2560, 1440),
        normalize_sar: bool = True,
    ) -> str:
        if not inputs:
            raise ValueError("inputs is empty: 需要至少一个 {png: webm} 映射")
        if not (0 < foreground_ratio <= 1.0):
            raise ValueError("foreground_ratio必须在(0, 1]范围内")

        # 强制保留透明通道相关设置
        preserve_alpha = True
        pix_fmt = "yuva420p"

        prefix = os.environ.get('OUTPUT_PATH', '')
        dir_local = os.path.join(prefix, str(output_final_path).lstrip('/').lstrip('\\')) if prefix else str(output_final_path)
        out_dir = Path(dir_local)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"final_video_{timestamp}.mp4"
        out_p = out_dir / filename
        
        if not out_dir.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
        seg_paths: List[str] = []
        idx = 1

        for item in inputs:
            slide_png = item.get('photo')
            fg_webm = item.get('video')
            if not slide_png or not fg_webm:
                raise ValueError(f"输入项格式错误: {item}，需包含photo和video字段")

            # 拼接完整路径
            sp_local = os.path.join(prefix, str(slide_png).lstrip('/').lstrip('\\')) if prefix else str(slide_png)
            vp_local = os.path.join(prefix, str(fg_webm).lstrip('/').lstrip('\\')) if prefix else str(fg_webm)
            sp = Path(sp_local)
            vp = Path(vp_local)

            # 检查文件存在性
            if not sp.exists():
                raise FileNotFoundError(f"PNG背景不存在: {sp}")
            if not vp.exists():
                raise FileNotFoundError(f"WebM前景不存在: {vp}")

            # 获取媒体尺寸
            bg_w, bg_h = self.get_media_dimensions(sp)
            # 背景处理：确保宽高为偶数（与ffmpeg命令中的ceil(iw/2)*2逻辑一致）
            bg_w_even = bg_w if bg_w % 2 == 0 else bg_w + 1  # 向上取偶
            bg_h_even = bg_h if bg_h % 2 == 0 else bg_h + 1
            fg_ori_w, fg_ori_h = self.get_media_dimensions(vp)

            # 计算前景缩放尺寸
            if foreground_size is None:
                base_scale = min(bg_w / fg_ori_w, bg_h / fg_ori_h)
                final_scale = base_scale * foreground_ratio
                fg_scaled_w = int(fg_ori_w * final_scale)
                fg_scaled_h = int(fg_ori_h * final_scale)
            else:
                fg_scaled_w, fg_scaled_h = foreground_size

            # 前景尺寸强制偶数
            fg_w_even = fg_scaled_w if fg_scaled_w % 2 == 0 else fg_scaled_w + 1
            fg_h_even = fg_scaled_h if fg_scaled_h % 2 == 0 else fg_scaled_h + 1

            # 构造单段视频
            seg = out_dir / f"slide-video_{timestamp}_{idx:02d}.mp4"
            cmd: List[str] = [
                "ffmpeg",
                "-y" if overwrite else "-n",
                "-loop", "1",
                "-i", str(sp),  # PNG背景
                "-c:v", "libvpx-vp9",  # 新增：显式指定WebM解码器
                "-i", str(vp),  # WebM前景（保留透明）
            ]

            # 背景处理滤镜（对应ffmpeg命令的[0:v]scale=ceil(iw/2)*2:ceil(ih/2)*2[bg]）
            bg_chain = f"[0:v]scale={bg_w_even}:{bg_h_even},setsar=1[bg]"

            # 前景处理滤镜（对应ffmpeg命令的[1:v]format=yuva420p,scale=...[fg]）
            fg_chain = (
                f"[1:v]format=yuva420p,"  # 强制保留透明通道格式
                f"scale={fg_w_even}:{fg_h_even}:force_original_aspect_ratio=decrease,"
                f"setsar=1[fg]"
            )

            # 计算叠加位置（重点修改：实现右下角无边缘叠加）
            mx, my = overlay_margin
            pos = overlay_position
            x_expr = "W-w"  # 右对齐（无边缘）
            y_expr = "H-h"  # 底对齐（无边缘）

            # 其他位置保持原有逻辑（如需）
            if pos == 0:  # 左上
                x_expr = str(mx)
                y_expr = str(my)
            elif pos == 1:  # 中上
                x_expr = "(W-w)/2"
                y_expr = str(my)
            elif pos == 2:  # 右上
                x_expr = "W-w"
                y_expr = str(my)
            elif pos == 4:  # 下中
                x_expr = "(W-w)/2"
                y_expr = "H-h"
            elif pos == 5:  # 左下
                x_expr = str(mx)
                y_expr = "H-h"

            # 叠加滤镜：添加format=auto以正确处理透明通道
            ov = f"[bg][fg]overlay=x={x_expr}:y={y_expr}:shortest=1:format=auto[vout]"

            fc = ";".join([bg_chain, fg_chain, ov])

            # 完整命令
            cmd.extend([
                "-filter_complex", fc,
                "-map", "[vout]",
                "-map", "1:a?",  # 保留webm原声音
                "-shortest",
                "-c:v", video_codec,
                "-preset", video_preset,
                "-pix_fmt", pix_fmt,
                "-crf", str(video_crf_combine),
                "-c:a", audio_codec,
                "-b:a", audio_bitrate,
            ])
            if faststart:
                cmd.extend(["-movflags", "+faststart"])
            cmd.append(str(seg))

            print("Running FFmpeg command:")
            print(" ".join(cmd))

            # 执行命令
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"合成单段视频失败: {proc.stderr or proc.stdout}")
            seg_paths.append(str(seg))
            idx += 1

        # 拼接所有片段
        self.concat_slide_videos(
            segments=seg_paths,
            output_path=str(out_p),
            target_resolution=target_resolution,
            normalize_sar=normalize_sar,
            video_codec=video_codec,
            video_crf=video_crf_concat,
            video_preset=video_preset,
            audio_codec=audio_codec,
            audio_bitrate=audio_bitrate,
            overwrite=overwrite,
        )
        return filename
