#!/usr/bin/env python3
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from marmot.mapp.avatar.model.compare_face import CompareFace

def process_avatar(root, cf, output_path):
    """处理单个 avatar 文件夹生成缓存"""
    cache_file = os.path.join(root, ".face_cache.npy")
    if os.path.exists(cache_file):
        try:
            data = np.load(cache_file, allow_pickle=True).item()
            if data:
                if os.environ.get("DEBUG", "0") == "1": 
                    print(f"DEBUG: 存在缓存文件 = {cache_file}")
                return  # 已有缓存，跳过
        except:
            pass  # 缓存损坏，重新生成


    # 相对于 OUTPUT_PATH 的路径传给 CompareFace，包含 tasks
    compare_dir = os.path.relpath(root, os.path.dirname(output_path))
    if os.environ.get("DEBUG", "0") == "1":
        print(f"⚡ 生成缓存: {compare_dir}")
    cf.generate_cache(compare_dir)

def build_avatar_cache_parallel(base_dir, max_workers=4):
    cf = CompareFace()
    avatar_dirs = []

    if os.environ.get("DEBUG", "0") == "1":
        print(f"DEBUG: 开始扫描 base_dir = {base_dir}")


    # 遍历所有子目录，收集 avatar 文件夹
    for root, dirs, files in os.walk(base_dir):
        if os.path.basename(root) == "avatar":
            avatar_dirs.append(root)

    # 多线程生成缓存
    output_path = base_dir  # base_dir 已经包含 /tasks
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for d in avatar_dirs:
            executor.submit(process_avatar, d, cf, output_path)

if __name__ == "__main__":
    # 获取 OUTPUT_PATH 环境变量，并拼接 tasks
    output_path = os.environ.get("OUTPUT_PATH", "/app/ComfyUI/output")
    base_dir = os.path.join(output_path, "tasks")  # 扫描 /tasks 目录
    build_avatar_cache_parallel(base_dir, max_workers=4)

