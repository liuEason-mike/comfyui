"""头像生成与换脸模块：提供基于 ComfyUI 节点的头像生成与人脸替换。"""
from marmot.mapp.comfyui_utils import (NODE_CLASS_MAPPINGS, get_value_at_index, import_custom_nodes)
from marmot.mapp.common.model.utils import Utils
import torch
import os

class Avatar(Utils):
    """头像服务类：封装换脸与生成流程，统一结果输出。"""
    def __init__(self):
        self.save_as_jpeg = NODE_CLASS_MAPPINGS["Save_as_jpeg"]()
        self.device = os.getenv("DEVICE", "GPU")

    def change_face(self, source_avatar: str, input_image: str, input_face_index: int, save_path: str) -> tuple:
        """
        将 `input_image` 的目标人脸替换为 `source_avatar` 中指定索引的人脸。

        参数:
            source_avatar (str): 源头像路径。
            input_image (str): 目标图片路径。
            input_face_index (int): 源头像的人脸索引（字符串形式传入到节点）。
            save_path (str): 输出前缀。

        返回:
            tuple[int, str]: 任务 ID 与最新生成图片文件名。

        说明:
            - 关键节点: LoadImage, FaceAnalysisModels, FaceBoundingBox, ReActorFaceSwap,
              Save_as_jpeg
        """
        torch.cuda.empty_cache()
        with torch.inference_mode():

            loadimage = NODE_CLASS_MAPPINGS["LoadImage"]()
            loadimage_7 = loadimage.load_image(image=source_avatar)

            faceanalysismodels = NODE_CLASS_MAPPINGS["FaceAnalysisModels"]()

            provider = "CUDA" if self.device == "GPU" else "CPU"
            faceanalysismodels_9 = faceanalysismodels.load_models(
                library="insightface",
                provider=provider
            )

            loadimage_44 = loadimage.load_image(image=input_image)

            faceboundingbox = NODE_CLASS_MAPPINGS["FaceBoundingBox"]()
            reactorfaceswap = NODE_CLASS_MAPPINGS["ReActorFaceSwap"]()

            faceboundingbox_10 = faceboundingbox.bbox(
                padding=0,
                padding_percent=0,
                index=-1,
                analysis_models=get_value_at_index(faceanalysismodels_9, 0),
                image=get_value_at_index(loadimage_7, 0),
            )

            reactorfaceswap_29 = reactorfaceswap.execute(
                enabled=True,
                swap_model="inswapper_128.onnx",
                facedetection="retinaface_resnet50",
                face_restore_model="codeformer-v0.1.0.pth",
                face_restore_visibility=1,
                codeformer_weight=1,
                detect_gender_input="no",
                detect_gender_source="no",
                input_faces_index=str(input_face_index),
                source_faces_index="0",
                console_log_level=1,
                input_image=get_value_at_index(loadimage_44, 0),
                source_image=get_value_at_index(faceboundingbox_10, 0),
            )

            save_as_jpeg_25 = self.save_as_jpeg.Save_as_jpeg(
                filename_prefix=save_path,
                savePrompt="yes",
                compression=80,
                images=get_value_at_index(reactorfaceswap_29, 0),
            )

            # 获取最新的图片文件名
            latest_image_name = self.get_latest_file_name_from_path(save_path, "jpeg")

            # 固定返回任务ID 0 和最新文件名
            return 0, latest_image_name



    # 主函数，运行整个流程
    def generate_avatar(self, description:str, seed: int, save_path: str) -> tuple:
        """
           生成图像的函数，接受文本描述和随机种子作为参数。

           Args:
               description (str): 图像生成的文本描述。
               seed (int): 用于图像生成的随机种子。
               save_path (str): 图片保存路径
           """

        # 使用推理模式，禁用梯度计算
        with torch.inference_mode():
            # 加载 DualCLIPLoader 节点
            dualcliploader = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
            dualcliploader_2 = dualcliploader.load_clip(
                clip_name1="t5xxl_fp8_e4m3fn.safetensors",
                clip_name2="clip_l.safetensors",
                type="flux",
            )

            # 加载 VAE 模型
            vaeloader = NODE_CLASS_MAPPINGS["VAELoader"]()
            vaeloader_4 = vaeloader.load_vae(vae_name="flux.1_ae.safetensors")


            # 加载 UNet 模型
            unetloader = NODE_CLASS_MAPPINGS["UNETLoader"]()
            unetloader_25 = unetloader.load_unet(
                unet_name="pixelwave_flux1_dev_fp8_03.safetensors", weight_dtype="fp8_e4m3fn_fast"
            )

            loraloader = NODE_CLASS_MAPPINGS["LoraLoader"]()
            loraloader_73 = loraloader.load_lora(
                lora_name="SameFace_Fix.safetensors",
                strength_model=-0.6,
                strength_clip=1,
                model=get_value_at_index(unetloader_25, 0),
                clip=get_value_at_index(dualcliploader_2, 0),
            )

            # 加载并编码文本描述
            cliptextencode = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()
            cliptextencode_5 = cliptextencode.encode(
                text=description,
                clip=get_value_at_index(loraloader_73, 1),
            )

            cliptextencode_52 = cliptextencode.encode(
                text="", clip=get_value_at_index(loraloader_73, 1)
            )

            # 初始化所需的其他节点
            fluxguidance = NODE_CLASS_MAPPINGS["FluxGuidance"]()
            conditioningzeroout = NODE_CLASS_MAPPINGS["ConditioningZeroOut"]()
            emptylatentimage = NODE_CLASS_MAPPINGS["EmptyLatentImage"]()
            ksampler = NODE_CLASS_MAPPINGS["KSampler"]()
            vaedecode = NODE_CLASS_MAPPINGS["VAEDecode"]()
            save_as_jpeg = NODE_CLASS_MAPPINGS["Save_as_jpeg"]()

            # 执行主要生成流程
            for q in range(1):
                fluxguidance_66 = fluxguidance.append(
                    guidance=3.5, conditioning=get_value_at_index(cliptextencode_5, 0)
                )

                conditioningzeroout_49 = conditioningzeroout.zero_out(
                    conditioning=get_value_at_index(cliptextencode_52, 0)
                )

                emptylatentimage_9 = emptylatentimage.generate(
                    width=360,
                    height=448,
                    batch_size=1,
                )

                ksampler_7 = ksampler.sample(
                    seed=seed,
                    steps=28,
                    cfg=1,
                    sampler_name="euler",
                    scheduler="beta",
                    denoise=1,
                    model=get_value_at_index(loraloader_73, 0),
                    positive=get_value_at_index(fluxguidance_66, 0),
                    negative=get_value_at_index(conditioningzeroout_49, 0),
                    latent_image=get_value_at_index(emptylatentimage_9, 0),
                )

                vaedecode_10 = vaedecode.decode(
                    samples=get_value_at_index(ksampler_7, 0),
                    vae=get_value_at_index(vaeloader_4, 0),
                )

                save_as_jpeg_75 = save_as_jpeg.Save_as_jpeg(
                    filename_prefix=save_path,
                    savePrompt="yes",
                    compression=80,
                    images=get_value_at_index(vaedecode_10, 0),
                )

                # 获取最新的图片文件名
                latest_image_name = self.get_latest_file_name_from_path(save_path, "jpeg")

                # 固定返回任务ID 0 和最新文件名
                return 0, latest_image_name
