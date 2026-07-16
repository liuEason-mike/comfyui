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
    loop.run_until_complete(init_extra_nodes())


from nodes import NODE_CLASS_MAPPINGS


def main():
    import_custom_nodes()
    with torch.inference_mode():
        dualcliploader = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
        dualcliploader_2 = dualcliploader.load_clip(
            clip_name1="t5xxl_fp16.safetensors",
            clip_name2="clip_l.safetensors",
            type="flux",
            device="default",
        )

        vaeloader = NODE_CLASS_MAPPINGS["VAELoader"]()
        vaeloader_4 = vaeloader.load_vae(vae_name="flux.1_ae.safetensors")

        cliptextencode = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()
        cliptextencode_5 = cliptextencode.encode(
            text="plain white background,Show a clear face, The lighting is soft and natural,serious expression,ugly,fat,Chinese,Short hair,Standard ID photo,HDR, UHD, 64K,Highly detailed,Professional,60 years old, sagging skin, visible wrinkles, gray or white hair,male",
            clip=get_value_at_index(dualcliploader_2, 0),
        )

        unetloader = NODE_CLASS_MAPPINGS["UNETLoader"]()
        unetloader_25 = unetloader.load_unet(
            unet_name="pixelwave_flux1_dev_fp8_03.safetensors", weight_dtype="default"
        )

        cliptextencode_52 = cliptextencode.encode(
            text="", clip=get_value_at_index(dualcliploader_2, 0)
        )

        intconstant = NODE_CLASS_MAPPINGS["INTConstant"]()
        intconstant_53 = intconstant.get_value(value=360)

        intconstant_54 = intconstant.get_value(value=440)

        seed_rgthree = NODE_CLASS_MAPPINGS["Seed (rgthree)"]()
        seed_rgthree_59 = seed_rgthree.main(
            seed=random.randint(1, 2**64), unique_id=3100315826919046141
        )

        fluxguidance = NODE_CLASS_MAPPINGS["FluxGuidance"]()
        conditioningzeroout = NODE_CLASS_MAPPINGS["ConditioningZeroOut"]()
        emptylatentimage = NODE_CLASS_MAPPINGS["EmptyLatentImage"]()
        ksampler = NODE_CLASS_MAPPINGS["KSampler"]()
        vaedecode = NODE_CLASS_MAPPINGS["VAEDecode"]()
        saveimage = NODE_CLASS_MAPPINGS["SaveImage"]()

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
                seed=random.randint(1, 2**64),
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
                filename_prefix="person/avatar",
                images=get_value_at_index(vaedecode_10, 0),
            )


if __name__ == "__main__":
    main()

