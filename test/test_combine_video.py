import os
from pathlib import Path
from typing import Dict,List
import subprocess
from marmot.mapp.education.model.video import Video


def _probe(path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height",
        "-of", "json",
        path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {}
    import json
    return json.loads(proc.stdout or "{}")


def build_inputs_from_server_assets() -> List[Dict[str, str]]:
    # 服务器素材根路径由 run.sh 设置：OUTPUT_PATH=/data/ComfyUI/output
    # 仅传相对路径，模型内部用 OUTPUT_PATH 前缀拼接
    slide_dir = "audio/test_combine_video"
    # 假设三张图片与三个视频，示例命名如下（按你的上传规范）
    pngs = [
        f"{slide_dir}/slide-test01.png",
	f"{slide_dir}/slide-test02.png",
    ]
    webms = [
        f"{slide_dir}/video_test1-audio.webm",
 	f"{slide_dir}/video_test2-audio.webm",
    ]
    # 使用列表嵌套字典的形式返回，每个字典包含一组图片和视频的对应关系
    return [{"photo": png, "video": webm} for png, webm in zip(pngs, webms)]

def _assets_exist(inputs: List[Dict[str, str]]) -> bool:
    prefix = os.environ.get("OUTPUT_PATH", "").strip()
    def _full(p: str) -> str:
        full_path = os.path.join(prefix, p) if prefix else p
        print(f"检查文件是否存在: {full_path}")  # 新增打印
        return os.path.join(prefix, p) if prefix else p
    for item in inputs:
        # 检查每个字典中的图片和视频路径是否存在
        image_path = item.get("photo")
        video_path = item.get("video")
        if not image_path or not video_path:
            return False
        if not Path(_full(image_path)).exists() or not Path(_full(video_path)).exists():
            return False
    return True

def run(pos: int = 3) -> int:
    # 输出相对路径，内部用 OUTPUT_PATH 写入绝对位置
    out_rel = f"courseware/test/video"
    inputs = build_inputs_from_server_assets()
    print("生成的inputs路径:", inputs)
    if not inputs or not _assets_exist(inputs):
        print("combine_video_assets_missing")
        return 1
    try:
        final_rel = Video().combine_many_and_concat(
            inputs=inputs,
            output_final_path=out_rel,
            overlay_position=pos,
            overlay_margin=(20, 120),
            normalize_sar=True,
            overwrite=True,
        )
    except Exception as e:
        print("combine_video_error=" + str(e))
        return 1

    # 验证最终文件：拼 OUTPUT_PATH 得到绝对路径再探测
    prefix = os.environ.get("OUTPUT_PATH", "").strip()
    final_abs = os.path.join(prefix, final_rel) if prefix else final_rel
    if not Path(final_abs).exists() or Path(final_abs).stat().st_size <= 0:
        print("combine_video_output_missing")
        return 1
    info = _probe(final_abs)
    if not info.get("streams"):
        print("combine_video_probe_failed")
        return 1
    print("combine_video=0k")
    return 0


def run_all(positions: list[int]) -> int:
    failed: list[int] = []
    for p in positions:
        code = run(p)
        if code != 0:
            failed.append(p)
    if failed:
        print("combine_video_failed=" + ",".join(str(x) for x in failed))
        return 1
    print("combine_video=0k")
    return 0


if __name__ == "__main__":
    import sys
    pos = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    code = run(pos)
    sys.exit(code)
