import os
import random
import sys
from typing import Sequence, Mapping, Any, Union
import torch


# 获取序列或字典中指定索引的值
def get_value_at_index(obj: Union[Sequence, Mapping], index: int) -> Any:
    """Returns the value at the given index of a sequence or mapping.

    If the object is a sequence (like list or string), returns the value at the given index.
    If the object is a mapping (like a dictionary), returns the value at the index-th key.

    Some return a dictionary, in these cases, we look for the "results" key

    Args:
        obj (Union[Sequence, Mapping]): The object to retrieve the value from.
        index (int): The index of the value to retrieve.

    Returns:
        Any: The value at the given index.

    Raises:
        IndexError: If the index is out of bounds for the object and the object is not a mapping.
    """
    try:
        return obj[index]
    except KeyError:
        return obj["result"][index]

# 递归查找指定目录或其父目录中的指定文件或文件夹
def find_path(name: str, path: str = None) -> str:
    """
    Recursively looks at parent folders starting from the given path until it finds the given name.
    Returns the path as a Path object if found, or None otherwise.
    """
    # 如果未指定路径，使用当前工作目录
    if path is None:
        path = os.getcwd()

    # 检查当前目录是否包含目标名称
    if name in os.listdir(path):
        path_name = os.path.join(path, name)
        print(f"{name} found: {path_name}")
        return path_name

    # 获取父目录
    parent_directory = os.path.dirname(path)

    # 如果已到达根目录，停止递归
    if parent_directory == path:
        return None

    # 递归调用函数以检查父目录
    return find_path(name, parent_directory)

# 将 ComfyUI 目录添加到 sys.path 中
def add_comfyui_directory_to_sys_path() -> None:
    """
    Add 'ComfyUI' to the sys.path
    """
    comfyui_path = find_path("ComfyUI")
    if comfyui_path is not None and os.path.isdir(comfyui_path):
        sys.path.append(comfyui_path)
        print(f"'{comfyui_path}' added to sys.path")

# 解析并添加额外模型路径到环境变量中
def add_extra_model_paths() -> None:
    """
    Parse the optional extra_model_paths.yaml file and add the parsed paths to the sys.path.
    """
    try:
        from main import load_extra_path_config
    except ImportError:
        print(
            "Could not import load_extra_path_config from main.py. Looking in utils.extra_config instead."
        )
        from utils.extra_config import load_extra_path_config

    extra_model_paths = find_path("extra_model_paths.yaml")

    if extra_model_paths is not None:
        load_extra_path_config(extra_model_paths)
    else:
        print("Could not find the extra_model_paths config file.")


# 初始化 ComfyUI 环境
add_comfyui_directory_to_sys_path()
add_extra_model_paths()

# 导入自定义节点并初始化相关服务
def import_custom_nodes() -> None:
    """Find all custom nodes in the custom_nodes folder and add those node objects to NODE_CLASS_MAPPINGS

    This function sets up a new asyncio event loop, initializes the PromptServer,
    creates a PromptQueue, and initializes the custom nodes.
    """
    import asyncio
    import execution
    from nodes import init_extra_nodes
    import server

    # 创建新的事件循环并设置为默认循环
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # 使用事件循环初始化 PromptServer
    server_instance = server.PromptServer(loop)
    execution.PromptQueue(server_instance)

    # 初始化自定义节点, 加载 额外的自定义节点（extra nodes）
    init_extra_nodes()

# NODE_CLASS_MAPPINGS 是一个字典，映射节点名称到实际的类实现
from nodes import NODE_CLASS_MAPPINGS

# 主函数，运行整个流程
def generate_avatar(text:str, seed:int, save_path:str) -> None:
    """
       生成图像的函数，接受文本描述和随机种子作为参数。

       Args:
           text (str): 图像生成的文本描述。
           seed (int): 用于图像生成的随机种子。
           save_path (str): 图片保存路径
       """

    import_custom_nodes()

    # 使用推理模式，禁用梯度计算
    with torch.inference_mode():
        # 加载 DualCLIPLoader 节点
        dualcliploader = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
        dualcliploader_2 = dualcliploader.load_clip(
            clip_name1="t5xxl_fp16.safetensors",
            clip_name2="clip_l.safetensors",
            type="flux",
        )

        # 加载 VAE 模型
        vaeloader = NODE_CLASS_MAPPINGS["VAELoader"]()
        vaeloader_4 = vaeloader.load_vae(vae_name="flux.1_ae.safetensors")

        # 加载并编码文本描述
        cliptextencode = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()

        cliptextencode_5 = cliptextencode.encode(
            text=text,
            clip=get_value_at_index(dualcliploader_2, 0),
        )

        # 加载 UNet 模型
        unetloader = NODE_CLASS_MAPPINGS["UNETLoader"]()
        unetloader_25 = unetloader.load_unet(
            unet_name="pixelwave_flux1_dev_fp8_03.safetensors", weight_dtype="default"
        )

        cliptextencode_52 = cliptextencode.encode(
            text="", clip=get_value_at_index(dualcliploader_2, 0)
        )

        # 定义一些常量
        intconstant = NODE_CLASS_MAPPINGS["INTConstant"]()
        intconstant_53 = intconstant.get_value(value=360)

        intconstant_54 = intconstant.get_value(value=440)

        # 随机生成种子
        seed_rgthree = NODE_CLASS_MAPPINGS["Seed (rgthree)"]()
        seed_rgthree_59 = seed_rgthree.main(
            seed=random.randint(1, 2**64), unique_id=13571539344334536185
        )

        # 初始化所需的其他节点
        fluxguidance = NODE_CLASS_MAPPINGS["FluxGuidance"]()
        conditioningzeroout = NODE_CLASS_MAPPINGS["ConditioningZeroOut"]()
        emptylatentimage = NODE_CLASS_MAPPINGS["EmptyLatentImage"]()
        ksampler = NODE_CLASS_MAPPINGS["KSampler"]()
        vaedecode = NODE_CLASS_MAPPINGS["VAEDecode"]()
        saveimage = NODE_CLASS_MAPPINGS["SaveImage"]()

        # 执行主要生成流程
        for q in range(1):
            fluxguidance_66 = fluxguidance.append(
                guidance=3.5, conditioning=get_value_at_index(cliptextencode_5, 0)
            )

            conditioningzeroout_49 = conditioningzeroout.zero_out(
                conditioning=get_value_at_index(cliptextencode_52, 0)
            )

            emptylatentimage_9 = emptylatentimage.generate(
                width=get_value_at_index(intconstant_53, 0),
                height=get_value_at_index(intconstant_54, 0),
                batch_size=1,
            )

            ksampler_7 = ksampler.sample(
                seed=seed,
                steps=30,
                cfg=1,
                sampler_name="euler",
                scheduler="beta",
                denoise=1,
                model=get_value_at_index(unetloader_25, 0),
                positive=get_value_at_index(fluxguidance_66, 0),
                negative=get_value_at_index(conditioningzeroout_49, 0),
                latent_image=get_value_at_index(emptylatentimage_9, 0),
            )

            vaedecode_10 = vaedecode.decode(
                samples=get_value_at_index(ksampler_7, 0),
                vae=get_value_at_index(vaeloader_4, 0),
            )

            saveimage_64 = saveimage.save_images(
                filename_prefix=save_path,
                images=get_value_at_index(vaedecode_10, 0),
            )


generate_avatar(
    text="plain white background,Show a clear face, The lighting is soft and natural,serious expression,ugly,thin,Chinese,Short hair,Standard ID photo,HDR, UHD, 64K,Highly detailed,Professional,60 years old, sagging skin, visible wrinkles, gray or white hair,male",
    seed=random.randint(1, 2**64),
    save_path="person/avatar/01_",
)
