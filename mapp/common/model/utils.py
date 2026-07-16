import os
import glob
import logging

class Utils:
    def __init__(self):
        pass

    @staticmethod
    def get_latest_file_name_from_path(save_path: str, ext: str) -> str:
        """
        获取指定目录下最新生成的图片文件名。

        Args:
            save_path (str): 图片保存路径，格式为 base/1/avatar。

        Returns:
            str: 最新的图片文件名（例如：avatar_0001.png），如果没有找到图片，则返回 ""。
            ext: 个图片后缀
        """

        # 从环境变量中读取路径前缀
        path_prefix = os.environ.get('OUTPUT_PATH', '')  # 设置默认值

        # 将前缀与 save_path 合并
        full_path = os.path.join(path_prefix, save_path)

        # 提取文件夹路径和文件前缀
        folder_path = os.path.dirname(full_path)
        file_prefix = os.path.basename(full_path)

        # 构造动态的匹配模式（假设文件以数字结尾）
        pattern = f"{file_prefix}_*.{ext}"

        # 获取指定路径下的所有符合模式的文件
        search_pattern = os.path.join(folder_path, pattern)
        image_files = glob.glob(search_pattern)

        # 如果没有找到任何文件，返回提示
        if not image_files:
            print(f"No images found with the pattern: {pattern} in directory: {folder_path}")
            return ""

        # 按照文件修改时间排序（最新的在前）
        latest_file = max(image_files, key=os.path.getmtime)

        # 返回最新的图片文件名（不包括路径）
        return os.path.basename(latest_file)

    @staticmethod
    def get_latest_video_mp4_file(save_path: str) -> str:
        # 从环境变量中读取路径前缀
        path_prefix = os.environ.get('OUTPUT_PATH', '')

        # 构造完整文件夹路径
        full_path = os.path.join(path_prefix, save_path)
        folder_path = os.path.dirname(full_path)
        # logging.info(f"folder_path {folder_path}")

        # 构造通配符模式，匹配所有以 -audio.mp4 结尾的文件
        search_pattern = os.path.join(folder_path, "*-audio.mp4")
        # logging.info(f"search pattern {search_pattern}")
        # 搜索符合条件的文件
        matching_files = glob.glob(search_pattern)

        if not matching_files:
            print(f"No audio mp4 files found with pattern *-audio.mp4 in directory: {folder_path}")
            return ""

        # 获取最新的一个
        latest_file = max(matching_files, key=os.path.getmtime)
        logging.info(f"latest_file {latest_file}")
        return os.path.basename(latest_file)

    @staticmethod
    def get_latest_video_webm_file(save_path: str) -> str:
        # 从环境变量中读取路径前缀
        path_prefix = os.environ.get('OUTPUT_PATH', '')

        # 构造完整文件夹路径
        full_path = os.path.join(path_prefix, save_path)
        folder_path = os.path.dirname(full_path)
        # logging.info(f"folder_path {folder_path}")

        # 构造通配符模式，匹配所有以 -audio.mp4 结尾的文件
        search_pattern = os.path.join(folder_path, "*-audio.webm")
        # logging.info(f"search pattern {search_pattern}")
        # 搜索符合条件的文件
        matching_files = glob.glob(search_pattern)

        if not matching_files:
            print(f"No audio webm files found with pattern *-audio.mp4 in directory: {folder_path}")
            return ""

        # 获取最新的一个
        latest_file = max(matching_files, key=os.path.getmtime)
        logging.info(f"latest_file {latest_file}")
        
        return os.path.basename(latest_file)
