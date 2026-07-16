"""火车闸机合成照片生成模块，支持背景图与头像融合并换脸。"""
from marmot.mapp.comfyui_utils import (NODE_CLASS_MAPPINGS, get_value_at_index, import_custom_nodes)
from marmot.mapp.common.model.utils import Utils
import os
import random
import sys
from typing import Sequence, Mapping, Any, Union
import torch


class GatewayPhoto(Utils):
    """基于 Qwen 图像编辑与人脸替换的合成流程封装。"""
    def __init__(self):
        self.checkpointloadersimple = NODE_CLASS_MAPPINGS["CheckpointLoaderSimple"]()
        self.loadimage = NODE_CLASS_MAPPINGS["LoadImage"]()
        self.int = NODE_CLASS_MAPPINGS["Int"]()
        self.faceanalysismodels = NODE_CLASS_MAPPINGS["FaceAnalysisModels"]()
        self.layerutility_imagescalebyaspectratio_v2 = NODE_CLASS_MAPPINGS["LayerUtility: ImageScaleByAspectRatio V2"]()
        self.textencodeqwenimageeditplus = NODE_CLASS_MAPPINGS["TextEncodeQwenImageEditPlus"]()
        self.emptylatentimage = NODE_CLASS_MAPPINGS["EmptyLatentImage"]()
        self.ksampler = NODE_CLASS_MAPPINGS["KSampler"]()
        self.vaedecode = NODE_CLASS_MAPPINGS["VAEDecode"]()
        self.faceboundingbox = NODE_CLASS_MAPPINGS["FaceBoundingBox"]()
        self.reactorfaceswap = NODE_CLASS_MAPPINGS["ReActorFaceSwap"]()
        self.save_as_jpeg = NODE_CLASS_MAPPINGS["Save_as_jpeg"]()
        pass

    def generate_gateway_photo(self, description: str, save_path: str, source_avatar_path: str, background_image_path: str) -> tuple:
        """
        根据描述将背景图与源头像融合，生成火车闸机照片。

        参数:
            description (str): 文本描述，指导合成。
            save_path (str): 输出前缀。
            source_avatar_path (str): 源头像路径。
            background_image_path (str): 背景图片路径。

        返回:
            tuple[int, str]: 任务 ID 与生成图片文件名。

        说明:
            - 主要节点: CheckpointLoaderSimple, LayerUtility: ImageScaleByAspectRatio V2,
              TextEncodeQwenImageEditPlus, EmptyLatentImage, KSampler, VAEDecode,
              FaceBoundingBox, ReActorFaceSwap, Save_as_jpeg
        """

        with torch.inference_mode():
            checkpointloadersimple_1 = self.checkpointloadersimple.load_checkpoint(
                ckpt_name="qwen/Qwen-Rapid-AIO-NSFW-v5.safetensors"
            )
            loadimage_7 = self.loadimage.load_image(image=background_image_path)
            loadimage_8 = self.loadimage.load_image(image=source_avatar_path)

            int_18 = self.int.to_int(Number="1024")
            int_20 = self.int.to_int(Number="512")

            faceanalysismodels_22 = self.faceanalysismodels.load_models(
                library="insightface", provider="CUDA"
            )

            for q in range(1):
                layerutility_imagescalebyaspectratio_v2_13 = (
                    self.layerutility_imagescalebyaspectratio_v2.image_scale_by_aspect_ratio(
                        aspect_ratio="original",
                        proportional_width=1,
                        proportional_height=1,
                        fit="letterbox",
                        method="lanczos",
                        round_to_multiple="16",
                        scale_to_side="longest",
                        scale_to_length=get_value_at_index(int_18, 0),
                        background_color="#000000",
                        image=get_value_at_index(loadimage_7, 0),
                    )
                )

                layerutility_imagescalebyaspectratio_v2_15 = (
                    self.layerutility_imagescalebyaspectratio_v2.image_scale_by_aspect_ratio(
                        aspect_ratio="original",
                        proportional_width=1,
                        proportional_height=1,
                        fit="letterbox",
                        method="lanczos",
                        round_to_multiple="16",
                        scale_to_side="longest",
                        scale_to_length=get_value_at_index(int_18, 0),
                        background_color="#000000",
                        image=get_value_at_index(loadimage_8, 0),
                    )
                )

                textencodeqwenimageeditplus_3 = self.textencodeqwenimageeditplus.EXECUTE_NORMALIZED(
                    prompt=description,
                    clip=get_value_at_index(checkpointloadersimple_1, 1),
                    vae=get_value_at_index(checkpointloadersimple_1, 2),
                    image1=get_value_at_index(
                        layerutility_imagescalebyaspectratio_v2_13, 0
                    ),
                    image2=get_value_at_index(
                        layerutility_imagescalebyaspectratio_v2_15, 0
                    ),
                )

                textencodeqwenimageeditplus_4 = (
                    self.textencodeqwenimageeditplus.EXECUTE_NORMALIZED(
                        prompt="",
                        clip=get_value_at_index(checkpointloadersimple_1, 1),
                        vae=get_value_at_index(checkpointloadersimple_1, 2),
                    )
                )

                emptylatentimage_9 = self.emptylatentimage.generate(
                    width=get_value_at_index(layerutility_imagescalebyaspectratio_v2_13, 3),
                    height=get_value_at_index(
                        layerutility_imagescalebyaspectratio_v2_13, 4
                    ),
                    batch_size=1,
                )

                ksampler_2 = self.ksampler.sample(
                    seed=random.randint(1, 2**64),
                    steps=4,
                    cfg=1,
                    sampler_name="er_sde",
                    scheduler="beta",
                    denoise=1,
                    model=get_value_at_index(checkpointloadersimple_1, 0),
                    positive=get_value_at_index(textencodeqwenimageeditplus_3, 0),
                    negative=get_value_at_index(textencodeqwenimageeditplus_4, 0),
                    latent_image=get_value_at_index(emptylatentimage_9, 0),
                )

                vaedecode_5 = self.vaedecode.decode(
                    samples=get_value_at_index(ksampler_2, 0),
                    vae=get_value_at_index(checkpointloadersimple_1, 2),
                )

                faceboundingbox_21 = self.faceboundingbox.bbox(
                    padding=0,
                    padding_percent=0,
                    index=-1,
                    analysis_models=get_value_at_index(faceanalysismodels_22, 0),
                    image=get_value_at_index(loadimage_8, 0),
                )

                reactorfaceswap_23 = self.reactorfaceswap.execute(
                    enabled=True,
                    swap_model="inswapper_128_fp16.onnx",
                    facedetection="retinaface_resnet50",
                    face_restore_model="codeformer-v0.1.0.pth",
                    face_restore_visibility=1,
                    codeformer_weight=1,
                    detect_gender_input="no",
                    detect_gender_source="no",
                    input_faces_index="0",
                    source_faces_index="0",
                    console_log_level=1,
                    input_image=get_value_at_index(vaedecode_5, 0),
                    source_image=get_value_at_index(faceboundingbox_21, 0),
                )

                save_as_jpeg_12 = self.save_as_jpeg.Save_as_jpeg(
                    filename_prefix=save_path,
                    savePrompt="yes",
                    compression=80,
                    images=get_value_at_index(reactorfaceswap_23, 0),
                )

                filename = save_as_jpeg_12['ui']['images'][0]['filename']

                return 0, filename
