# python/utils/word2vec_helper.py
import os
import numpy as np
from gensim.models import Word2Vec as GensimWord2Vec
from typing import List, Optional, Any

# (可以从你的 main.py 或 setting.py 导入 RANDOM_SEED，或者作为参数传入)
# from ..config import RANDOM_SEED # 假设你有这样一个配置文件

def train_w2v_model(
    corpus: List[List[str]],
    save_path: str,
    vector_size: int = 64,
    window: int = 5,
    min_count: int = 1,
    workers: int = 4,
    sg: int = 1, # 1 for Skip-gram, 0 for CBOW
    seed: int = 42 # 保持可复现性
) -> Optional[GensimWord2Vec]:
    """
    训练 Word2Vec 模型并保存。
    :param corpus: 句子的列表，每个句子是词元的列表。
    :param save_path: 模型保存路径。
    :param vector_size: 嵌入向量维度。
    :param window: 上下文窗口大小。
    :param min_count: 忽略词频低于此阈值的词。
    :param workers: 训练时使用的线程数。
    :param sg: 训练算法 (1 for skip-gram; 0 for CBOW)。
    :param seed: 随机种子。
    :return: 训练好的 Word2Vec 模型，如果失败则返回 None。
    """
    if not corpus:
        print("错误: Word2Vec 训练语料为空，无法训练模型。")
        return None
    print(f"\n开始训练 Word2Vec 模型 (vector_size={vector_size}, window={window}, min_count={min_count})...")
    try:
        model = GensimWord2Vec(
            sentences=corpus,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=workers,
            sg=sg,
            seed=seed
        )
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        model.save(save_path)
        print(f"Word2Vec模型训练完成并保存到 '{save_path}'。")
        print(f"  Word2Vec 词汇表大小: {len(model.wv.key_to_index)}")
        return model
    except Exception as e:
        print(f"训练或保存 Word2Vec 模型时出错: {e}")
        return None

def load_w2v_model(load_path: str) -> Optional[GensimWord2Vec]:
    """
    加载预训练的 Word2Vec 模型。
    :param load_path: 模型加载路径。
    :return: 加载的 Word2Vec 模型，如果失败则返回 None。
    """
    if os.path.exists(load_path):
        print(f"尝试从 '{load_path}' 加载 Word2Vec 模型...")
        try:
            model = GensimWord2Vec.load(load_path)
            print(f"Word2Vec模型从 '{load_path}' 加载成功。")
            print(f"  Word2Vec 词汇表大小: {len(model.wv.key_to_index)}, 向量维度: {model.vector_size}")
            return model
        except Exception as e:
            print(f"加载 Word2Vec 模型 '{load_path}' 失败: {e}")
            return None
    else:
        # print(f"Word2Vec 模型文件 '{load_path}' 未找到。")
        return None

def get_w2v_embedding_for_token(
    token: str,
    w2v_model: Optional[GensimWord2Vec], # 类型提示用 GensimWord2Vec
    embedding_dim: int
) -> np.ndarray:
    """
    辅助函数：从Word2Vec模型获取词元嵌入，处理OOV和空token。
    :param token: 要查询的词元。
    :param w2v_model: 预训练的 Word2Vec 模型。
    :param embedding_dim: 期望的嵌入维度 (应与模型训练时一致)。
    :return: 词元的嵌入向量 (NumPy array)。
    """
    if not token or w2v_model is None:
        return np.zeros(embedding_dim, dtype=np.float32)
    try:
        # 确保返回的是 NumPy 数组并指定类型
        return w2v_model.wv[token].astype(np.float32)
    except KeyError: # OOV (Out Of Vocabulary)
        # print(f"Word2Vec OOV: '{token}'") # 可选：打印OOV词
        return np.zeros(embedding_dim, dtype=np.float32) # OOV 返回零向量