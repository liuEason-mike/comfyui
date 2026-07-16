import os
import random
import sys
from typing import Sequence, Mapping, Any, Union
import torch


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


def find_path(name: str, path: str = None) -> str:
    """
    Recursively looks at parent folders starting from the given path until it finds the given name.
    Returns the path as a Path object if found, or None otherwise.
    """
    # If no path is given, use the current working directory
    if path is None:
        path = os.getcwd()

    # Check if the current directory contains the name
    if name in os.listdir(path):
        path_name = os.path.join(path, name)
        print(f"{name} found: {path_name}")
        return path_name

    # Get the parent directory
    parent_directory = os.path.dirname(path)

    # If the parent directory is the same as the current directory, we've reached the root and stop the search
    if parent_directory == path:
        return None

    # Recursively call the function with the parent directory
    return find_path(name, parent_directory)


def add_comfyui_directory_to_sys_path() -> None:
    """
    Add 'ComfyUI' to the sys.path
    """
    comfyui_path = find_path("ComfyUI")
    if comfyui_path is not None and os.path.isdir(comfyui_path):
        sys.path.append(comfyui_path)
        print(f"'{comfyui_path}' added to sys.path")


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


add_comfyui_directory_to_sys_path()
add_extra_model_paths()


def import_custom_nodes() -> None:
    """Find all custom nodes in the custom_nodes folder and add those node objects to NODE_CLASS_MAPPINGS

    This function sets up a new asyncio event loop, initializes the PromptServer,
    creates a PromptQueue, and initializes the custom nodes.
    """
    import asyncio
    import execution
    from nodes import init_extra_nodes
    import server

    # Creating a new event loop and setting it as the default loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # Creating an instance of PromptServer with the loop
    server_instance = server.PromptServer(loop)
    execution.PromptQueue(server_instance)

    # Initializing custom nodes
    init_extra_nodes()


from nodes import NODE_CLASS_MAPPINGS


def generate_hotel_photo(hotel_base_photo_description:str,seed:int,save_path:str,source_avatar_path:str):
    import_custom_nodes()
    with torch.inference_mode():
        loadimage = NODE_CLASS_MAPPINGS["LoadImage"]()
        loadimage_1 = loadimage.load_image(image=source_avatar_path)

        dualcliploader = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
        dualcliploader_2 = dualcliploader.load_clip(
            clip_name1="t5xxl_fp16.safetensors",
            clip_name2="clip_l.safetensors",
            type="flux",
        )

        unetloader = NODE_CLASS_MAPPINGS["UNETLoader"]()
        unetloader_3 = unetloader.load_unet(
            unet_name="pixelwave_flux1_dev_fp8_03.safetensors", weight_dtype="default"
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
        saveimage = NODE_CLASS_MAPPINGS["SaveImage"]()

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
                steps=30,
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

            saveimage_18 = saveimage.save_images(
                filename_prefix=save_path,
                images=get_value_at_index(reactorfaceswap_17, 0),
            )


generate_hotel_photo(
    hotel_base_photo_description="40 years old,male, Hotel check-in photo,indoor,UHD, 64K,Highly detailed,Professional, The lighting is soft and natural,In the background is the hotel lobby. The lobby is very simple, with a small round table and a few chairs,The walls are made of cheap wooden planks,Simple geometric color matching,natural light,chinese,serious expression,Random Casual Clothing,upper body,front photo,stand at attention,  thin body type,  Normal hair length",
    seed = random.randint(1, 2 ** 64),
    save_path = "hotel/jaq/01_",
    source_avatar_path="person/avatar/01__00001_.png"
)