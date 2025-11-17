import pandas as pd
import numpy as np
from typing import Dict, List, Any, Union,Optional # 添加 Union
# feature_extractor.py 只需要导入 Vocabulary 类本身，用于类型提示
# 它不需要导入构建词汇表的函数
from utils.vocabulary import Vocabulary 
from utils.word2vec_helper import get_w2v_embedding_for_token
from utils.tokenizer_utils import tokenize_processed_text

# 文本属性的列名 (与 nodes.csv 对应)
PROCESSED_TEXT_COL = "processed_text" # 确保这与你的 nodes.csv 列名一致
OPCODE_STR_COL = "opcode"
NODE_TYPE_STR_COL = "node_type_str"
# (如果将来有更多文本特征，在这里添加它们的列名)

# 数值特征的列名
CONSTANT_VALUE_COL = "value" # 用于 normalize_feature 的 key
INSTRUCTION_COUNT_COL = "instruction_count" # 用于 normalize_feature 的 key

# 数值特征在最终特征向量中的常量 (如果需要)
NUM_NUMERIC_FEATURES = 2


_W2V_DIM_PER_TOKEN_INTERNAL = 64 # 假设 Word2Vec 输出64维
NUM_ORIGINAL_NUMERIC_FEATURES = 2  # 你有多少个原始数值特征

NUM_CONCAT_W2V_PARTS = 3 # processed_text_agg, opcode, nodetype
NODE_FEATURE_DIM_TOTAL = (NUM_CONCAT_W2V_PARTS * _W2V_DIM_PER_TOKEN_INTERNAL) + NUM_ORIGINAL_NUMERIC_FEATURES

DEFAULT_NORMALIZATION_STATS = {
    'value': {'mean': 0.0, 'std': 1.0, 'min': 0.0, 'max': 1.0}, # 默认不进行有效归一化
    'instruction_count': {'mean': 0.0, 'std': 1.0, 'min': 0.0, 'max': 1.0}
}
# 实际使用时，应该加载真实的统计数据:
# norm_stats = load_normalization_stats(stats_file_path)


def normalize_feature(value: float, feature_key: str, stats: Dict = DEFAULT_NORMALIZATION_STATS, method: str = 'minmax') -> float:
    """
    对数值特征进行归一化。
    :param value: 原始浮点数值。
    :param feature_key: 特征的键名 (如 'value', 'instruction_count')，用于查找统计量。
    :param stats: 包含均值/标准差或最小/最大值的字典 (应从训练集计算)。
    :param method: 'minmax' 或 'zscore'。
    :return: 归一化后的浮点数。
    """
    if feature_key not in stats or not stats[feature_key]: # 检查键存在且值非空
        # print(f"Warning: Normalization stats not found or empty for feature '{feature_key}'. Returning 0.0.")
        return 0.0

    stat = stats[feature_key]

    if method == 'minmax':
        min_val = stat.get('min', 0.0)
        max_val = stat.get('max', 1.0)
        # 添加检查，确保 min 和 max 存在且有效
        if max_val is None or min_val is None: return 0.0
        if max_val == min_val:
            return 0.0 if max_val == 0.0 else 0.5 # Avoid division by zero
        
        # (Optional but recommended) Clamp value to the observed min/max range from training data
        # value = max(min_val, min(value, max_val))
        
        normalized = (value - min_val) / (max_val - min_val)
        # Clamp final result to [0, 1] or a slightly wider range if needed
        return max(0.0, min(1.0, normalized))
    elif method == 'zscore':
        mean = stat.get('mean', 0.0)
        std = stat.get('std', 1.0)
        if std is None or std == 0: # Check std is valid
            return 0.0 # Avoid division by zero or using default std=1 if mean is also 0
        return (value - mean) / std
    else:
        print(f"Warning: Unknown normalization method '{method}'. Returning original value.")
        return value


# --- 核心特征提取函数 ---
def extract_features_for_node(
    node_row: pd.Series,
    norm_stats: Dict,
    w2v_model: Optional[Any],    # 传入的 Word2Vec 模型 (gensim.models.Word2Vec)
    w2v_embedding_dim: int       # Word2Vec 的向量维度
    # vocabs: Optional[Dict[str, Vocabulary]] = None, # 如果需要混合ID特征和W2V特征
) -> List[float]:
    """
    提取节点特征：使用Word2Vec处理文本属性，并结合数值特征。
    """
    feature_parts: List[np.ndarray] = []

     # --- 部分1: processed_text 的平均池化 Word2Vec 嵌入 ---
    processed_text_val = str(node_row.get(PROCESSED_TEXT_COL, "")).strip()
    processed_text_tokens = tokenize_processed_text(processed_text_val) # 确保 tokenize_processed_text 已定义
    token_embeddings_for_node: List[np.ndarray] = []
    if processed_text_tokens:
        for token in processed_text_tokens:
            token_embeddings_for_node.append(
                get_w2v_embedding_for_token(token, w2v_model, w2v_embedding_dim)
            )
    if token_embeddings_for_node:
        aggregated_processed_text_emb = np.mean(np.array(token_embeddings_for_node), axis=0)
    else:
        aggregated_processed_text_emb = np.zeros(w2v_embedding_dim, dtype=np.float32)
    feature_parts.append(aggregated_processed_text_emb) # 维度: w2v_embedding_dim

    # ++++++++++++++++++++++++++++++ 新增的部分 ++++++++++++++++++++++++++++++
    # --- 部分2: opcode 的 Word2Vec 嵌入 ---
    opcode_str_val = str(node_row.get(OPCODE_STR_COL, "")).strip()
    # 假设 Word2Vec 语料中 opcode 是以 "OPCODE_" 开头的 (如果不是，则直接用 opcode_str_val)
    opcode_w2v_token = f"OPCODE_{opcode_str_val}" if opcode_str_val else ""
    feature_parts.append(get_w2v_embedding_for_token(opcode_w2v_token, w2v_model, w2v_embedding_dim)) # 维度: w2v_embedding_dim

    # --- 部分3: node_type_str 的 Word2Vec 嵌入 ---
    node_type_str_val = str(node_row.get(NODE_TYPE_STR_COL, "")).strip()
    # 假设 Word2Vec 语料中 node_type 是以 "NODETYPE_" 开头的
    nodetype_w2v_token = f"NODETYPE_{node_type_str_val}" if node_type_str_val else ""
    feature_parts.append(get_w2v_embedding_for_token(nodetype_w2v_token, w2v_model, w2v_embedding_dim)) # 维度: w2v_embedding_dim
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

    # --- 部分4: 数值特征 ---
    numeric_feature_values = []
    const_val_norm = 0.0
    if str(node_row.get(NODE_TYPE_STR_COL, "")) in ["ConstantInt", "ConstantFP"]: # 依赖 node_type_str
        const_val_str = node_row.get(CONSTANT_VALUE_COL, "")
        if pd.notna(const_val_str) and const_val_str:
            try: const_val_norm = normalize_feature(float(const_val_str), CONSTANT_VALUE_COL, stats=norm_stats)
            except : pass
    numeric_feature_values.append(const_val_norm)

    inst_count_norm = 0.0
    if str(node_row.get(NODE_TYPE_STR_COL, "")) == "BasicBlock": # 依赖 node_type_str
        inst_count_str = node_row.get(INSTRUCTION_COUNT_COL, "")
        if pd.notna(inst_count_str) and inst_count_str:
            try: inst_count_norm = normalize_feature(float(inst_count_str), INSTRUCTION_COUNT_COL, stats=norm_stats)
            except : pass
    numeric_feature_values.append(inst_count_norm)
    
    feature_parts.append(np.array(numeric_feature_values, dtype=np.float32)) # 维度: NUM_ORIGINAL_NUMERIC_FEATURES

    # --- 拼接 ---
    final_feature_vector_np = np.concatenate(feature_parts)
    final_feature_vector_np = np.concatenate(feature_parts)
     # 最终检查维度
    if final_feature_vector_np.shape[0] != NODE_FEATURE_DIM_TOTAL:
         print(f"FATAL in extract_features: Node {node_row.get('id','??')} feature vector final dim mismatch. "
               f"Expected {NODE_FEATURE_DIM_TOTAL}, got {final_feature_vector_np.shape[0]}")
         # 可能需要填充或截断，或者抛出错误，但最好是确保计算正确
         # 这里简单地返回，让 CPGDataset 中的检查来处理（如果它还在）
         # 或者： raise ValueError("Dimension mismatch in extract_features_for_node")

    return final_feature_vector_np.tolist()

