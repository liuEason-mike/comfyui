"""人脸对比模块：基于 InsightFace 提取向量。

支持目录级缓存以减少重复特征计算。"""
from sklearn.metrics.pairwise import cosine_similarity
import cv2
import os
import insightface
import numpy as np
import warnings
import hashlib

warnings.filterwarnings("ignore", category=FutureWarning, module="insightface.utils.transform")

class CompareFace:
    """封装人脸向量提取、缓存管理与相似度对比流程。"""
    def __init__(self):
        # 模型路径
        test_env = os.environ.get("TEST", "0") == "1"
        self.model_root = "/data/ComfyUI/models/insightface" if test_env else "/app/ComfyUI/models/insightface"
        self.app = insightface.app.FaceAnalysis(name='buffalo_l', root=self.model_root)
        self.app.prepare(ctx_id=-1)  # CPU

        self.memory_cache = {}  # {compare_dir: {file_hash: embedding}}
        self.debug = os.environ.get("DEBUG", "0") == "1"

    def get_file_hash(self, filepath):
        """计算文件 MD5 哈希作为缓存键。"""
        hasher = hashlib.md5()
        with open(filepath, 'rb') as f:
            hasher.update(f.read())
        return hasher.hexdigest()

    def get_face_embedding(self, img_path):
        """提取单张图片的首个人脸向量。无脸或读取失败返回 None。"""
        img = cv2.imread(img_path)
        if img is None:
            return None
        small_img = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)
        faces = self.app.get(small_img)
        if not faces:
            return None
        return faces[0].normed_embedding

    def load_cache(self, compare_dir):
        """从输出目录加载 `.face_cache.npy` 缓存；失败返回空字典。"""
        cache_file = os.path.join(os.environ.get('OUTPUT_PATH', ''), compare_dir, ".face_cache.npy")
        if os.path.exists(cache_file):
            try:
                data = np.load(cache_file, allow_pickle=True).item()
                if self.debug:
                    print(f"DEBUG: 加载缓存 {cache_file}, {len(data)} 条")
                return data
            except Exception as e:
                print(f"⚠️ 无法加载缓存 {cache_file}: {e}")
        return {}

    def save_cache(self, compare_dir):
        """将内存缓存持久化为 `.face_cache.npy`。"""
        cache_file = os.path.join(os.environ.get('OUTPUT_PATH', ''), compare_dir, ".face_cache.npy")
        cache_data = self.memory_cache.get(compare_dir, {})
        if not cache_data and self.debug:
            print(f"DEBUG: {compare_dir} 内存缓存为空，无需保存")
            return
        try:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            np.save(cache_file, cache_data)
            if self.debug:
                print(f"DEBUG: 保存缓存 {cache_file}, {len(cache_data)} 条")
        except Exception as e:
            print(f"⚠️ 无法保存缓存 {cache_file}: {e}")

    def generate_cache(self, compare_dir):
        """主动生成缓存，只处理图片文件"""
        path_prefix = os.environ.get('OUTPUT_PATH', '')
        local_compare_dir = os.path.join(path_prefix, compare_dir.lstrip("/"))
        if not os.path.isdir(local_compare_dir):
            print(f"❌ 目录不存在或不是有效目录: {local_compare_dir}")
            return

        if compare_dir not in self.memory_cache:
            self.memory_cache[compare_dir] = self.load_cache(compare_dir)

        cache_updated = False
        for filename in os.listdir(local_compare_dir):
            if not filename.lower().endswith((".jpeg", ".jpg", ".png")):
                continue
            local_file_path = os.path.join(local_compare_dir, filename)
            if not os.path.isfile(local_file_path):
                continue

            file_hash = self.get_file_hash(local_file_path)
            if file_hash not in self.memory_cache[compare_dir]:
                embedding = self.get_face_embedding(local_file_path)  # 可能为 None
                self.memory_cache[compare_dir][file_hash] = embedding
                cache_updated = True
                if self.debug:
                    print(f"DEBUG: {'生成 embedding' if embedding is not None else '无脸部记录'} {filename}")

        if cache_updated:
            self.save_cache(compare_dir)
        elif self.debug:
            print(f"DEBUG: 缓存未更新，无需保存 {compare_dir}")

    def compare_faces(self, target_img_path: str, compare_dir: str) -> list:
        """与目录内图片进行人脸相似度对比，返回 Top-5。

        参数:
            target_img_path (str): 目标图片路径。
            compare_dir (str): 待比对目录。

        返回:
            list[tuple[int, str, float]]: 按相似度降序的 Top-5 结果。

        说明:
            - 使用缓存的已计算向量，缺失时即时计算并更新缓存
            - 相似度基于余弦相似，结果中包含 `(序号, 文件相对路径, 相似度)`
        """
        path_prefix = os.environ.get('OUTPUT_PATH', '')
        local_target_img_path = os.path.join(path_prefix, target_img_path.lstrip("/"))
        local_compare_dir = os.path.join(path_prefix, compare_dir.lstrip("/"))

        if not os.path.isdir(local_compare_dir):
            print(f"❌ 对比目录不存在或不是有效目录: {local_compare_dir}")
            return []

        target_embedding = self.get_face_embedding(local_target_img_path)
        if target_embedding is None:
            print(f"❌ 无法提取目标图片人脸特征: {local_target_img_path}")
            return []

        if compare_dir not in self.memory_cache:
            self.memory_cache[compare_dir] = self.load_cache(compare_dir)

        new_embedding_added = False
        similarities = []

        for filename in os.listdir(local_compare_dir):
            if not filename.lower().endswith((".jpeg", ".jpg", ".png")):
                continue

            local_file_path = os.path.join(local_compare_dir, filename)
            if not os.path.isfile(local_file_path):
                continue

            file_hash = self.get_file_hash(local_file_path)
            embedding = self.memory_cache[compare_dir].get(file_hash)

            # 只有文件不在缓存中才生成向量
            if embedding is None and file_hash not in self.memory_cache[compare_dir]:
                embedding = self.get_face_embedding(local_file_path)
                self.memory_cache[compare_dir][file_hash] = embedding
                new_embedding_added = True
                if self.debug:
                    print(f"DEBUG: {'生成 embedding' if embedding is not None else '无脸部记录'} {filename}")

            if embedding is not None:
                similarities.append((filename, embedding, file_hash))

        if new_embedding_added:
            self.save_cache(compare_dir)

        # 只比对有向量的图片
        result = []
        for idx, (filename, embedding, _) in enumerate(similarities, 1):
            similarity = cosine_similarity([target_embedding], [embedding])[0][0]
            result.append((idx, os.path.join(compare_dir, filename), similarity))

        # top5
        top5 = sorted(result, key=lambda x: x[2], reverse=True)[:5]
        if self.debug:
            print(f"DEBUG: {len(result)} 张可比图片, top5: {top5}")
        return top5

