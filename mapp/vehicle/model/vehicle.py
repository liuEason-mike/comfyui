"""车辆图像生成模块。基于 ComfyUI 节点编排，提供按文本描述生成车辆图片的能力。"""
from marmot.mapp.comfyui_utils import (NODE_CLASS_MAPPINGS, get_value_at_index, import_custom_nodes)
from marmot.mapp.common.model.utils import Utils
import torch 
import os

class Vehicle(Utils):
    """车辆生成服务类。封装车辆图像生成流程与持久化策略。"""
    def __init__(self):
        pass

    def generate_vehicle(self, description:str, seed: int, save_path: str) -> tuple:
        """
        根据文本描述生成车辆图片。

        参数:
            description (str): 文本提示词，用于引导图像生成。
            seed (int): 随机种子，保证可复现性。
            save_path (str): 输出前缀，最终文件保存在 `OUTPUT_PATH` 拼接后的目录中。

        返回:
            tuple[int, str]: 固定任务 ID 与最新生成图片的文件名。

        说明:
            - 使用的主要 ComfyUI 节点: EmptyLatentImage, DualCLIPLoader, CLIPTextEncode,
              UNETLoader, VAELoader, KSampler, VAEDecode, Save_as_jpeg
            - 最新文件名通过 `Utils.get_latest_file_name_from_path` 获取
        """
        with torch.inference_mode():
            emptylatentimage = NODE_CLASS_MAPPINGS["EmptyLatentImage"]()
            emptylatentimage_5 = emptylatentimage.generate(
                width=720, height=480, batch_size=1
            )

            dualcliploader = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
            dualcliploader_11 = dualcliploader.load_clip(
                clip_name1="t5xxl_fp16.safetensors",
                clip_name2="clip_l.safetensors",
                type="flux",
                # device="default",
            )

            cliptextencode = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()
            cliptextencode_6 = cliptextencode.encode(
                text=description,
                clip=get_value_at_index(dualcliploader_11, 0),
            )

            cliptextencode_7 = cliptextencode.encode(
                text="", clip=get_value_at_index(dualcliploader_11, 0)
            )

            unetloader = NODE_CLASS_MAPPINGS["UNETLoader"]()
            unetloader_10 = unetloader.load_unet(
                unet_name="pixelwave_flux1_dev_bf16_03.safetensors", weight_dtype="default"
            )

            vaeloader = NODE_CLASS_MAPPINGS["VAELoader"]()
            vaeloader_12 = vaeloader.load_vae(vae_name="flux.1_ae.safetensors")

            ksampler = NODE_CLASS_MAPPINGS["KSampler"]()
            vaedecode = NODE_CLASS_MAPPINGS["VAEDecode"]()
            save_as_jpeg = NODE_CLASS_MAPPINGS["Save_as_jpeg"]()

            for q in range(1):
                ksampler_3 = ksampler.sample(
                    seed=seed,
                    steps=28,
                    cfg=1,
                    sampler_name="dpmpp_2m",
                    scheduler="sgm_uniform",
                    denoise=1,
                    model=get_value_at_index(unetloader_10, 0),
                    positive=get_value_at_index(cliptextencode_6, 0),
                    negative=get_value_at_index(cliptextencode_7, 0),
                    latent_image=get_value_at_index(emptylatentimage_5, 0),
                )

                vaedecode_8 = vaedecode.decode(
                    samples=get_value_at_index(ksampler_3, 0),
                    vae=get_value_at_index(vaeloader_12, 0),
                )

                save_as_jpeg_59 = save_as_jpeg.Save_as_jpeg(
                    filename_prefix=save_path,
                    savePrompt="yes",
                    compression=80,
                    images=get_value_at_index(vaedecode_8, 0),
                )

                # 获取最新的图片文件名
                latest_image_name = self.get_latest_file_name_from_path(save_path, "jpeg")

                # 固定返回任务ID 0 和最新文件名
                return 0, latest_image_name
