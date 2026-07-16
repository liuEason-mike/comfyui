"""交通监控图像生成模块"""
from marmot.mapp.comfyui_utils import (NODE_CLASS_MAPPINGS, get_value_at_index, import_custom_nodes)
from marmot.mapp.common.model.utils import Utils
import torch
import random
import os
import hashlib
import glob

class TrafficMonitor(Utils):
    """封装交通监控场景的图像生成流程，预加载常用 ComfyUI 节点以降低每次调用的开销。"""
    def __init__(self):
        # 在初始化时加载所有需要的模型，只加载一次
        self.fluxguidance = NODE_CLASS_MAPPINGS["FluxGuidance"]()
        self.faceboundingbox = NODE_CLASS_MAPPINGS["FaceBoundingBox"]()
        self.ksampler = NODE_CLASS_MAPPINGS["KSampler"]()
        self.vaedecode = NODE_CLASS_MAPPINGS["VAEDecode"]()
        self.save_as_jpeg = NODE_CLASS_MAPPINGS["Save_as_jpeg"]()
        self.controlnetapplyadvanced = NODE_CLASS_MAPPINGS["ControlNetApplyAdvanced"]()
        self.easy_cleangpuused = NODE_CLASS_MAPPINGS["easy cleanGpuUsed"]()
        self.reactorfaceswap = NODE_CLASS_MAPPINGS["ReActorFaceSwap"]()
        self.dualcliploader = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
        self.unetloader = NODE_CLASS_MAPPINGS["UNETLoader"]()
        self.cliptextencode = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()
        self.vaeloader = NODE_CLASS_MAPPINGS["VAELoader"]()
        self.emptylatentimage = NODE_CLASS_MAPPINGS["EmptyLatentImage"]()
        self.loadimage = NODE_CLASS_MAPPINGS["LoadImage"]()
        self.loraloadermodelonly = NODE_CLASS_MAPPINGS["LoraLoaderModelOnly"]()
        self.faceanalysismodels = NODE_CLASS_MAPPINGS["FaceAnalysisModels"]()
        self.controlnetloader = NODE_CLASS_MAPPINGS["ControlNetLoader"]()
        self.conditioningzeroout = NODE_CLASS_MAPPINGS["ConditioningZeroOut"]()
        self.setunioncontrolnettype = NODE_CLASS_MAPPINGS["SetUnionControlNetType"]()

        self.dualcliploader_1 = self.dualcliploader.load_clip(
            clip_name1="t5xxl_fp16.safetensors",
            clip_name2="clip_l.safetensors",
            type="flux",
            # device="default",
        )
        self.unetloader_2 = self.unetloader.load_unet(
            unet_name="flux1-dev-fp8.safetensors", weight_dtype="default"
        )
        self.vaeloader_5 = self.vaeloader.load_vae(vae_name="flux.1_ae.safetensors")
        self.emptylatentimage_6 = self.emptylatentimage.generate(
            width=1024, height=1024, batch_size=1
        )
        self.loraloadermodelonly_17 = self.loraloadermodelonly.load_lora_model_only(
            lora_name="jaq-flux-lora-000001.safetensors",
            strength_model=1,
            model=get_value_at_index(self.unetloader_2, 0),
        )
        self.faceanalysismodels_9 = self.faceanalysismodels.load_models(
            library="insightface", provider="CUDA"
        )
        self.cliptextencode_13 = self.cliptextencode.encode(
            text="", clip=get_value_at_index(self.dualcliploader_1, 0)
        )
        self.controlnetloader_19 = self.controlnetloader.load_controlnet(
            control_net_name="jasperai-Controlnet-Upscaler.safetensors"
        )
        self.conditioningzeroout_14 = self.conditioningzeroout.zero_out(
            conditioning=get_value_at_index(self.cliptextencode_13, 0)
        )
        self.setunioncontrolnettype_20 = self.setunioncontrolnettype.set_controlnet_type(
            type="auto", control_net=get_value_at_index(self.controlnetloader_19, 0)
        )
        pass

    def get_cache_hash(self, description: str, seed: int) -> str:
        """
        根据描述与种子生成缓存键的哈希值。

        参数:
            description (str): 文本描述。
            seed (int): 随机种子。

        返回:
            str: 用于缓存文件命名的 SHA-256 十六进制字符串。
        """
        hash_object = hashlib.sha256((description + str(seed)).encode())
        return hash_object.hexdigest()  # 返回一个32字符的十六进制字符串

    # 制作特殊的交通监控图片
    def generate_strategy_monitor_photo(self, description: str, seed: int, save_path: str) -> tuple:
        """
        根据描述生成策略监控图片。

        参数:
            description (str): 图像生成提示词。
            seed (int): 随机种子。
            save_path (str): 输出前缀。

        返回:
            tuple[int, str]: 任务 ID 与最新图片文件名。

        说明:
            - 主要节点: DualCLIPLoader, UNETLoader, CLIPTextEncode, VAELoader,
              EmptyLatentImage, KSampler, VAEDecode, ControlNet(类型自动), Save_as_jpeg
        """

        with torch.inference_mode():
            dualcliploader = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
            dualcliploader_1 = dualcliploader.load_clip(
                clip_name1="t5xxl_fp16.safetensors",
                clip_name2="clip_l.safetensors",
                type="flux",
                # device="default",
            )

            unetloader = NODE_CLASS_MAPPINGS["UNETLoader"]()
            unetloader_2 = unetloader.load_unet(
                unet_name="flux1-dev-fp8.safetensors", weight_dtype="default"
            )

            cliptextencode = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()
            cliptextencode_3 = cliptextencode.encode(
                text=description,
                clip=get_value_at_index(dualcliploader_1, 0),
            )

            vaeloader = NODE_CLASS_MAPPINGS["VAELoader"]()
            vaeloader_5 = vaeloader.load_vae(vae_name="flux.1_ae.safetensors")

            emptylatentimage = NODE_CLASS_MAPPINGS["EmptyLatentImage"]()
            emptylatentimage_6 = emptylatentimage.generate(
                width=1024, height=1024, batch_size=1
            )

            cliptextencode_13 = cliptextencode.encode(
                text="", clip=get_value_at_index(dualcliploader_1, 0)
            )

            loraloadermodelonly = NODE_CLASS_MAPPINGS["LoraLoaderModelOnly"]()
            loraloadermodelonly_17 = loraloadermodelonly.load_lora_model_only(
                lora_name="jaq-flux-lora-000001.safetensors",
                strength_model=1,
                model=get_value_at_index(unetloader_2, 0),
            )

            controlnetloader = NODE_CLASS_MAPPINGS["ControlNetLoader"]()
            controlnetloader_19 = controlnetloader.load_controlnet(
                control_net_name="jasperai-Controlnet-Upscaler.safetensors"
            )

            fluxguidance = NODE_CLASS_MAPPINGS["FluxGuidance"]()
            conditioningzeroout = NODE_CLASS_MAPPINGS["ConditioningZeroOut"]()
            ksampler = NODE_CLASS_MAPPINGS["KSampler"]()
            vaedecode = NODE_CLASS_MAPPINGS["VAEDecode"]()
            setunioncontrolnettype = NODE_CLASS_MAPPINGS["SetUnionControlNetType"]()
            controlnetapplyadvanced = NODE_CLASS_MAPPINGS["ControlNetApplyAdvanced"]()
            save_as_jpeg = NODE_CLASS_MAPPINGS["Save_as_jpeg"]()

            for q in range(1):
                fluxguidance_4 = fluxguidance.append(
                    guidance=3.5, conditioning=get_value_at_index(cliptextencode_3, 0)
                )

                conditioningzeroout_14 = conditioningzeroout.zero_out(
                    conditioning=get_value_at_index(cliptextencode_13, 0)
                )

                ksampler_12 = ksampler.sample(
                    seed=seed,
                    steps=28,
                    cfg=1,
                    sampler_name="euler",
                    scheduler="beta",
                    denoise=1,
                    model=get_value_at_index(loraloadermodelonly_17, 0),
                    positive=get_value_at_index(fluxguidance_4, 0),
                    negative=get_value_at_index(conditioningzeroout_14, 0),
                    latent_image=get_value_at_index(emptylatentimage_6, 0),
                )

                vaedecode_15 = vaedecode.decode(
                    samples=get_value_at_index(ksampler_12, 0),
                    vae=get_value_at_index(vaeloader_5, 0),
                )

                setunioncontrolnettype_20 = setunioncontrolnettype.set_controlnet_type(
                    type="auto", control_net=get_value_at_index(controlnetloader_19, 0)
                )

                controlnetapplyadvanced_18 = controlnetapplyadvanced.apply_controlnet(
                    strength=0.6,
                    start_percent=0,
                    end_percent=1,
                    positive=get_value_at_index(fluxguidance_4, 0),
                    negative=get_value_at_index(conditioningzeroout_14, 0),
                    control_net=get_value_at_index(setunioncontrolnettype_20, 0),
                    image=get_value_at_index(vaedecode_15, 0),
                    vae=get_value_at_index(vaeloader_5, 0),
                )

                fluxguidance_21 = fluxguidance.append(
                    guidance=3.5,
                    conditioning=get_value_at_index(controlnetapplyadvanced_18, 0),
                )

                ksampler_22 = ksampler.sample(
                    seed=random.randint(1, 2 ** 64),
                    steps=28,
                    cfg=1,
                    sampler_name="euler",
                    scheduler="simple",
                    denoise=1,
                    model=get_value_at_index(unetloader_2, 0),
                    positive=get_value_at_index(fluxguidance_21, 0),
                    negative=get_value_at_index(controlnetapplyadvanced_18, 1),
                    latent_image=get_value_at_index(emptylatentimage_6, 0),
                )

                vaedecode_23 = vaedecode.decode(
                    samples=get_value_at_index(ksampler_22, 0),
                    vae=get_value_at_index(vaeloader_5, 0),
                )

                save_as_jpeg_40 = save_as_jpeg.Save_as_jpeg(
                    filename_prefix=save_path,
                    savePrompt="yes",
                    compression=80,
                    images=get_value_at_index(vaedecode_23, 0),
                )

                # 获取最新的图片文件名
                latest_image_name = self.get_latest_file_name_from_path(save_path, "jpeg")

                # 固定返回任务ID 0 和最新文件名
                return 0, latest_image_name

    def generate_monitor_photo(self, description: str, seed: int, save_path: str, source_avatar_path: str) -> tuple:
        """
        生成监控图片，优先命中缓存。

        参数:
            description (str): 图像生成提示词。
            seed (int): 随机种子。
            save_path (str): 输出前缀，若为空则返回缓存路径。
            source_avatar_path (str): 源头像路径，用于人脸分析与融合。

        返回:
            tuple[int, str]: 任务 ID 与最新图片文件名或缓存文件名。

        说明:
            - 缓存目录: `cache/traffic_monitor/`，受 `OUTPUT_PATH` 影响
            - 命中缓存时跳过重采样，直接使用缓存图并应用 ControlNet 增强
            - 主要节点: FaceBoundingBox, ControlNetApplyAdvanced, KSampler, VAEDecode,
              ReActorFaceSwap, Save_as_jpeg
        """

        with torch.inference_mode():
            local_cliptextencode_3 = self.cliptextencode.encode(
                text=description,
                clip=get_value_at_index(self.dualcliploader_1, 0),
            )
            loadimage_7 = self.loadimage.load_image(image=source_avatar_path)

            cache_hash = self.get_cache_hash(description, seed)
            # List files in the directory
            path_prefix = os.environ.get('OUTPUT_PATH', '')  # 设置默认值
            cache_dir = os.path.join(path_prefix, "cache/traffic_monitor/")
            input_dir_prefix = "output_bind"

            fluxguidance_4 = self.fluxguidance.append(
                guidance=3.5, conditioning=get_value_at_index(local_cliptextencode_3, 0)
            )

            faceboundingbox_10 = self.faceboundingbox.bbox(
                padding=0,
                padding_percent=0,
                index=-1,
                analysis_models=get_value_at_index(self.faceanalysismodels_9, 0),
                image=get_value_at_index(loadimage_7, 0),
            )

            pattern = os.path.join(cache_dir, f"{cache_hash}*.jpeg")
            matching_files = glob.glob(pattern)

            if matching_files:
                # If matching files are found, load the first one
                cache_file_path = os.path.join(cache_dir, matching_files[0])
                loadimage = NODE_CLASS_MAPPINGS["LoadImage"]()
                cache_file_path = os.path.join(input_dir_prefix, cache_file_path)
                print(f"找到缓存文件: {cache_file_path}")  # 打印找到的缓存文件路径
                # 生成缓存
                if save_path is None or save_path == "":
                    return 0, cache_file_path

                loadimage_cache = loadimage.load_image(image=cache_file_path)

                controlnetapplyadvanced_18 = self.controlnetapplyadvanced.apply_controlnet(
                    strength=0.6,
                    start_percent=0,
                    end_percent=1,
                    positive=get_value_at_index(fluxguidance_4, 0),
                    negative=get_value_at_index(self.conditioningzeroout_14, 0),
                    control_net=get_value_at_index(self.setunioncontrolnettype_20, 0),
                    image=get_value_at_index(loadimage_cache, 0),
                    vae=get_value_at_index(self.vaeloader_5, 0),
                )
            else:
                print("未找到缓存文件，正在重新生成图像...")  # 打印未找到缓存的提示
                ksampler_12 = self.ksampler.sample(
                    seed=seed,
                    steps=30,
                    cfg=1,
                    sampler_name="euler",
                    scheduler="beta",
                    denoise=1,
                    model=get_value_at_index(self.loraloadermodelonly_17, 0),
                    positive=get_value_at_index(fluxguidance_4, 0),
                    negative=get_value_at_index(self.conditioningzeroout_14, 0),
                    latent_image=get_value_at_index(self.emptylatentimage_6, 0),
                )

                vaedecode_15 = self.vaedecode.decode(
                    samples=get_value_at_index(ksampler_12, 0),
                    vae=get_value_at_index(self.vaeloader_5, 0),
                )

                save_as_jpeg_cacge = self.save_as_jpeg.Save_as_jpeg(
                    filename_prefix="cache/traffic_monitor/" + cache_hash + "_" + str(seed),
                    savePrompt="yes",
                    compression=80,
                    images=get_value_at_index(vaedecode_15, 0),
                )

                # 生成缓存
                if save_path is None or save_path == "":
                    return 0, "cache/traffic_monitor/" + cache_hash + "_" + str(seed)

                controlnetapplyadvanced_18 = self.controlnetapplyadvanced.apply_controlnet(
                    strength=0.6,
                    start_percent=0,
                    end_percent=1,
                    positive=get_value_at_index(fluxguidance_4, 0),
                    negative=get_value_at_index(self.conditioningzeroout_14, 0),
                    control_net=get_value_at_index(self.setunioncontrolnettype_20, 0),
                    image=get_value_at_index(vaedecode_15, 0),
                    vae=get_value_at_index(self.vaeloader_5, 0),
                )

            fluxguidance_21 = self.fluxguidance.append(
                guidance=3.5,
                conditioning=get_value_at_index(controlnetapplyadvanced_18, 0),
            )

            ksampler_22 = self.ksampler.sample(
                seed=random.randint(1, 2 ** 64),
                steps=28,
                cfg=1,
                sampler_name="euler",
                scheduler="simple",
                denoise=1,
                model=get_value_at_index(self.unetloader_2, 0),
                positive=get_value_at_index(fluxguidance_21, 0),
                negative=get_value_at_index(controlnetapplyadvanced_18, 1),
                latent_image=get_value_at_index(self.emptylatentimage_6, 0),
            )

            vaedecode_23 = self.vaedecode.decode(
                samples=get_value_at_index(ksampler_22, 0),
                vae=get_value_at_index(self.vaeloader_5, 0),
            )

            easy_cleangpuused_28 = self.easy_cleangpuused.empty_cache(
                anything=get_value_at_index(vaedecode_23, 0),
                unique_id=6837489367070480865,
            )

            reactorfaceswap_29 = self.reactorfaceswap.execute(
                enabled=True,
                swap_model="inswapper_128.onnx",
                facedetection="retinaface_resnet50",
                face_restore_model="codeformer-v0.1.0.pth",
                face_restore_visibility=1,
                codeformer_weight=1,
                detect_gender_input="no",
                detect_gender_source="no",
                input_faces_index="0",
                source_faces_index="0",
                console_log_level=1,
                input_image=get_value_at_index(easy_cleangpuused_28, 0),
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
