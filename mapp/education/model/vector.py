"""向量检索模块：基于 Milvus 与 SentenceTransformer 实现文本向量化与语义检索。"""
import os
import logging
from pymilvus import (
    connections, utility, Collection,
    FieldSchema, CollectionSchema, DataType
)
from sentence_transformers import SentenceTransformer

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Vector:
    """封装 Milvus 连接、集合准备、索引管理、插入与相似检索。"""
    def __init__(self, model_path="/data/models/text2vec-large-chinese"):
        self.host = os.getenv("MILVUS_HOST", "127.0.0.1")
        self.port = os.getenv("MILVUS_PORT", "19530")
        self.model_path = model_path
        self.collection_name = "jaq_document"
        self.dim = 1024

        # 初始化连接和集合
        self._connect_milvus()
        self._prepare_collection()

        # 加载 SentenceTransformer 模型
        self.model = SentenceTransformer(self.model_path, device="cpu")
        embedding = self.model.encode(["测试"], normalize_embeddings=True)
        logger.info(f"已加载模型: {self.model_path}, shape {embedding.shape}")

        #utility.drop_collection("jaq_document")
        #collections = utility.list_collections()
        #logger.info(f"当前集合: {collections}")

    def _connect_milvus(self):
        """建立到 Milvus 的连接。

        使用环境变量 `MILVUS_HOST` 与 `MILVUS_PORT` 指定目标。
        出现连接异常时记录错误并抛出。"""
        try:
            connections.connect(host=self.host, port=self.port)
            logger.info(f"成功连接 Milvus: {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"连接 Milvus 失败: {self.host}:{self.port}, {str(e)}")
            raise

    def _prepare_collection(self):
        """准备集合：如存在则加载，否则创建并建立索引后加载。"""
        if utility.has_collection(self.collection_name):
            logger.info(f"集合 {self.collection_name} 已存在，正在加载...")
            self.collection = Collection(self.collection_name)
        else:
            logger.warning(f"集合 {self.collection_name} 不存在，正在创建...")

            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="document_id", dtype=DataType.INT64),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2048),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.dim)
            ]
            schema = CollectionSchema(fields=fields, description="Chinese semantic search")

            self.collection = Collection(name=self.collection_name, schema=schema)
            logger.info(f"集合 {self.collection_name} 创建完成")

        # 创建索引，如果没有的话
        if not self._check_index_exists():
            self._create_index()

        try:
            self.collection.load()
            logger.info(f"集合 {self.collection_name} 加载成功")
        except Exception as e:
            logger.error(f"加载集合 {self.collection_name} 失败: {str(e)}")
            raise

    def _check_index_exists(self):
        """检查集合向量字段索引是否存在。

        返回:
            bool: 存在返回 True；异常或不存在返回 False。"""
        try:
            index_info = self.collection.index()
            return index_info is not None
        except Exception as e:
            logger.warning(f"检查索引时出现问题: {str(e)}")
            return False

    def _create_index(self):
        """在字段 `vector` 上创建 IVF_FLAT 余弦度量索引。"""
        logger.info("开始创建索引...")
        try:
            index_params = {
                "metric_type": "COSINE",  # 使用余弦距离
                "index_type": "IVF_FLAT",  # 可以选择其他类型的索引
                "params": {"nlist": 128}
            }
            self.collection.create_index(field_name="vector", index_params=index_params)
            logger.info("索引创建成功")
        except Exception as e:
            logger.error(f"创建索引失败: {str(e)}")
            raise

    def insert_data(self, texts, document_id):
        """插入文本与其向量表示到集合。

        参数:
            texts (list[str] | str): 待插入文本集合或单文本。
            document_id (int): 文档 ID（同一批次复用）。

        返回:
            list[int]: 插入后生成的主键 ID 列表。"""
        if not isinstance(texts, list):
            texts = [texts]
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        doc_ids = [document_id] * len(texts)

        data = [doc_ids, texts, embeddings.tolist()]  # 顺序要和 schema 一致（除去 id）
        insert_result = self.collection.insert(data)

        logger.info(f"已插入 {len(texts)} 条数据，主键 ID: {insert_result.primary_keys}")
        self.collection.flush()
        return insert_result.primary_keys

    def search_similar_texts(self, query_text, top_k=3, document_id=0, similarity_threshold=0.6):
        """按文本进行相似检索。

        参数:
            query_text (str): 查询文本。
            top_k (int): 返回数量。
            document_id (int): 可选过滤的文档 ID；>0 时启用过滤。
            similarity_threshold (float): 相似度阈值，低于阈值的结果被过滤。

        返回:
            list[dict]: 字段包含 `similarity`、`document_id`、`text`。"""
        query_vector = self.model.encode(query_text, normalize_embeddings=True)
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
        expr = f"document_id == {document_id}" if document_id > 0 else None

        results = self.collection.search(
            data=[query_vector],
            anns_field="vector",
            param=search_params,
            limit=top_k,
            output_fields=["text", "document_id"],
            expr=expr
        )

        output = []
        for hit in results[0]:
            similarity = 1 - hit.distance
            if similarity >= similarity_threshold:
                output.append({
                    "similarity": round(similarity, 4),
                    "document_id": hit.entity.get("document_id"),
                    "text": hit.entity.get("text")
                })

        return output

