"""酒店照片生成模块，支持将描述与头像融合生成场景图。"""
from marmot.mapp.comfyui_utils import (NODE_CLASS_MAPPINGS, get_value_at_index, import_custom_nodes)
from marmot.mapp.common.model.utils import Utils
import torch
import os


class Photo(Utils):
    """酒店照片生成服务类，封装 ComfyUI 节点编排与结果持久化。"""
    def __init__(self):
        pass

    def generate_hotel_photo(self, hotel_base_photo_description: str, seed: int, save_path: str, source_avatar_path: str) -> tuple:
        """
        根据描述与源头像生成酒店场景照片。

        参数:
            hotel_base_photo_description (str): 场景描述/提示词。
            seed (int): 随机种子。
            save_path (str): 输出前缀。
            source_avatar_path (str): 源头像路径。

        返回:
            tuple[int, str]: 任务 ID 与最新生成图片文件名。

        说明:
            - 主要节点: LoadImage, DualCLIPLoader, UNETLoader, CLIPTextEncode,
              VAELoader, EmptyLatentImage, FaceAnalysisModels, FluxGuidance,
              ConditioningZeroOut, KSampler, VAEDecode, ReActorFaceSwap, Save_as_jpeg
        """

        with torch.inference_mode():
            loadimage = NODE_CLASS_MAPPINGS["LoadImage"]()
            loadimage_1 = loadimage.load_image(image=source_avatar_path)

            dualcliploader = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
            dualcliploader_2 = dualcliploader.load_clip(
                clip_name1="t5xxl_fp8_e4m3fn.safetensors",
                clip_name2="clip_l.safetensors",
                type="flux",
            )

            unetloader = NODE_CLASS_MAPPINGS["UNETLoader"]()
            unetloader_3 = unetloader.load_unet(
                unet_name="pixelwave_flux1_dev_fp8_03.safetensors", weight_dtype="fp8_e4m3fn_fast"
            )

            cliptextencode = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()
            cliptextencode_5 = cliptextencode.encode(
                text=hotel_base_photo_description,
                clip=get_value_at_index(dualcliploader_2, 0),
            )

            vaeloader = NODE_CLASS_MAPPINGS["VAELoader"]()
            vaeloader_7 = vaeloader.load_vae(vae_name="flux.1_ae.safetensors")

            emptylatentimage = NODE_CLASS_MAPPINGS["EmptyLatentImage"]()
            emptylatentimage_8 = emptylatentimage.generate(
                width=480, height=720, batch_size=1
            )

            faceanalysismodels = NODE_CLASS_MAPPINGS["FaceAnalysisModels"]()
            faceanalysismodels_10 = faceanalysismodels.load_models(
                library="insightface", provider="CUDA"
            )

            cliptextencode_11 = cliptextencode.encode(
                text="", clip=get_value_at_index(dualcliploader_2, 0)
            )

            fluxguidance = NODE_CLASS_MAPPINGS["FluxGuidance"]()
            faceboundingbox = NODE_CLASS_MAPPINGS["FaceBoundingBox"]()
            conditioningzeroout = NODE_CLASS_MAPPINGS["ConditioningZeroOut"]()
            ksampler = NODE_CLASS_MAPPINGS["KSampler"]()
            vaedecode = NODE_CLASS_MAPPINGS["VAEDecode"]()
            easy_cleangpuused = NODE_CLASS_MAPPINGS["easy cleanGpuUsed"]()
            reactorfaceswap = NODE_CLASS_MAPPINGS["ReActorFaceSwap"]()
            save_as_jpeg = NODE_CLASS_MAPPINGS["Save_as_jpeg"]()

            for q in range(1):
                fluxguidance_6 = fluxguidance.append(
                    guidance=3.5, conditioning=get_value_at_index(cliptextencode_5, 0)
                )

                faceboundingbox_9 = faceboundingbox.bbox(
                    padding=0,
                    padding_percent=0,
                    index=-1,
                    analysis_models=get_value_at_index(faceanalysismodels_10, 0),
                    image=get_value_at_index(loadimage_1, 0),
                )

                conditioningzeroout_12 = conditioningzeroout.zero_out(
                    conditioning=get_value_at_index(cliptextencode_11, 0)
                )

                ksampler_13 = ksampler.sample(
                    seed=seed,
                    steps=28,
                    cfg=1,
                    sampler_name="euler",
                    scheduler="beta",
                    denoise=1,
                    model=get_value_at_index(unetloader_3, 0),
                    positive=get_value_at_index(fluxguidance_6, 0),
                    negative=get_value_at_index(conditioningzeroout_12, 0),
                    latent_image=get_value_at_index(emptylatentimage_8, 0),
                )

                vaedecode_15 = vaedecode.decode(
                    samples=get_value_at_index(ksampler_13, 0),
                    vae=get_value_at_index(vaeloader_7, 0),
                )

                easy_cleangpuused_21 = easy_cleangpuused.empty_cache(
                    anything=get_value_at_index(vaedecode_15, 0),
                    unique_id=4298704282010526572,
                )

                reactorfaceswap_17 = reactorfaceswap.execute(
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
                    input_image=get_value_at_index(easy_cleangpuused_21, 0),
                    source_image=get_value_at_index(faceboundingbox_9, 0),
                )

                save_as_jpeg_25 = save_as_jpeg.Save_as_jpeg(
                    filename_prefix=save_path,
                    savePrompt="yes",
                    compression=80,
                    images=get_value_at_index(reactorfaceswap_17, 0),
                )

                # 获取最新的图片文件名
                latest_image_name = self.get_latest_file_name_from_path(save_path, "jpeg")

                # 固定返回任务ID 0 和最新文件名
                return 0, latest_image_name
