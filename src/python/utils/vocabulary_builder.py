# python/utils/vocabulary_builder.py

import os
import json
import glob
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional,Any
from .word2vec_helper import train_w2v_model, load_w2v_model
from .tokenizer_utils import tokenize_processed_text
# 导入我们之前定义的 Vocabulary 类
# 假设 vocabulary.py 和 vocabulary_builder.py 都在 utils 目录下
from .vocabulary import Vocabulary

# --- 内部核心函数：执行实际的构建和计算 ---

VALUE_CLIP_MIN = -1e6
VALUE_CLIP_MAX = 1e6
INST_COUNT_CLIP_MIN = 1
INST_COUNT_CLIP_MAX = 200

NODE_TYPE_STR_COL = "node_type_str"
OPCODE_STR_COL = "opcode"
LLVM_TYPE_STR_COL = "llvm_type"
CONSTANT_VALUE_COL = "value"
INSTRUCTION_COUNT_COL = "instruction_count"

def _build_vocabs_and_stats_and_w2v_corpus_from_paths(
    func_cpg_paths_to_process: List[str],
    vocabs_for_id_features: Dict[str, Vocabulary], # 用于旧ID特征的词汇表 (如果还用)
    min_vocab_freq_for_id: int = 1,
    stats_keys: List[str] = [CONSTANT_VALUE_COL, INSTRUCTION_COUNT_COL], # 使用列名
    value_clip_range: Optional[Tuple[float, float]] = None,
    inst_count_clip_range: Optional[Tuple[float, float]] = None
) -> Tuple[Dict[str, Dict[str, Optional[float]]], List[List[str]]]:
    if value_clip_range is None: value_clip_range = (VALUE_CLIP_MIN, VALUE_CLIP_MAX)
    if inst_count_clip_range is None: inst_count_clip_range = (INST_COUNT_CLIP_MIN, INST_COUNT_CLIP_MAX)

    print(f"开始从 {len(func_cpg_paths_to_process)} 个函数CPG目录构建ID词汇表、统计量和Word2Vec语料...")

    token_collectors_for_id_vocabs: Dict[str, List[str]] = {
        "node_type_str": [], "opcode": [], "llvm_type": []
    }
    numeric_values_to_stat: Dict[str, List[float]] = {key: [] for key in stats_keys}
    word2vec_corpus: List[List[str]] = []

    processed_files_count = 0
    for func_dir_path in func_cpg_paths_to_process:
        nodes_csv_path = os.path.join(func_dir_path, "nodes.csv")
        if os.path.exists(nodes_csv_path):
            try:
                node_df = pd.read_csv(nodes_csv_path, keep_default_na=False, na_values=[''])
                if node_df.empty: continue
                processed_files_count += 1
                current_function_tokens_for_w2v: List[str] = []

                for _, row in node_df.iterrows():
                    node_type_str_val = str(row.get(NODE_TYPE_STR_COL, "")).strip()
                    opcode_val = str(row.get(OPCODE_STR_COL, "")).strip()
                    llvm_type_val = str(row.get(LLVM_TYPE_STR_COL, "")).strip()

                    # 收集给ID词汇表 (如果还用这些ID词汇表)
                    if node_type_str_val: token_collectors_for_id_vocabs['node_type_str'].append(node_type_str_val)
                    if opcode_val: token_collectors_for_id_vocabs['opcode'].append(opcode_val)
                    if llvm_type_val: token_collectors_for_id_vocabs['llvm_type'].append(llvm_type_val)
                    
                    # --- 收集给Word2Vec语料 ---
                    # 1. 来自 processed_text 的词元
                    processed_text_val = str(row.get("processed_text", "")).strip() # 假设列名为 "processed_text"
                    processed_text_tokens = tokenize_processed_text(processed_text_val)
                    current_function_tokens_for_w2v.extend(processed_text_tokens)

                    # 数值特征收集 (与你之前的逻辑类似)
                    # ...
                    # (例如，针对CONSTANT_VALUE_COL 和 INSTRUCTION_COUNT_COL)
                    # 假设 normalize_feature 函数已定义
                    # from feature_extractor import normalize_feature (如果它在那里)
                    node_type = row.get("node_type_str", "")
                    node_id_for_log = row.get("id", "UNKNOWN_ID") # 用于日志
                    for key in stats_keys:
                        target_node_types = []
                        clip_range_for_key: Optional[Tuple[float, float]] = None

                        if key == 'value':
                            target_node_types = ["ConstantInt", "ConstantFP"]
                            clip_range_for_key = value_clip_range
                        elif key == 'instruction_count':
                            target_node_types = ["BasicBlock"]
                            clip_range_for_key = inst_count_clip_range
                        
                        if node_type in target_node_types and key in row:
                            val_str = row[key]
                            if pd.notna(val_str) and val_str != '':
                                try:
                                    original_value = float(val_str)
                                    clipped_value = original_value

                                    if clip_range_for_key:
                                        min_clip, max_clip = clip_range_for_key
                                        if original_value < min_clip:
                                            print(f"  标记并截断低位异常值: 节点 {node_id_for_log}, 特征 '{key}', "
                                                  f"原始值 {original_value} < 截断下限 {min_clip}. 将使用 {min_clip}.")
                                            clipped_value = min_clip
                                        elif original_value > max_clip:
                                            print(f"  标记并截断高位异常值: 节点 {node_id_for_log}, 特征 '{key}', "
                                                  f"原始值 {original_value} > 截断上限 {max_clip}. 将使用 {max_clip}.")
                                            clipped_value = max_clip
                                    
                                    numeric_values_to_stat[key].append(clipped_value) # <--- 添加截断后的值

                                except (ValueError, TypeError):
                                    # print(f"警告: 无法将值 '{val_str}' (来自列 '{key}') 转换为浮点数。")
                                    pass

                if current_function_tokens_for_w2v:
                    word2vec_corpus.append(current_function_tokens_for_w2v)
            except Exception as e:
                print(f"警告：处理文件 {nodes_csv_path} 时出错：{e}")
                continue
    
    print(f"  处理了 {processed_files_count} 个 nodes.csv 文件。")
    print(f"  为Word2Vec收集了 {len(word2vec_corpus)} 个函数的token序列。")

    # 填充ID类词汇表
    print("\n开始构建ID类特征的词汇表...")
    # ... (你的填充 vocabs_for_id_features 的逻辑) ...
    print("ID类词汇表构建流程结束。")
    for key, values_list in numeric_values_to_stat.items():
        print(f"DEBUG STATS: For key '{key}', collected {len(values_list)} values.")
    # 计算归一化统计量
    print("\n开始计算归一化统计量...")
    calculated_stats: Dict[str, Dict[str, Optional[float]]] = \
        {key: {'mean': None, 'std': None, 'min': None, 'max': None} for key in stats_keys} # <--- 这里的 stats_keys 是函数参数
    # ... (你的计算 norm_stats 的逻辑) ...
    for key_stat, values_stat in numeric_values_to_stat.items(): # 使用不同的变量名 values_stat
        if not values_stat:
            print(f"  警告：未收集到任何有效值用于计算 '{key_stat}' 的统计量 (列表为空)。")
            # calculated_stats[key_stat] 已经用None值初始化过了
            continue
        
        values_np = np.array(values_stat, dtype=np.float64)
        if np.isnan(values_np).any():
            print(f"  警告：在计算 '{key_stat}' 的统计量时发现 NaN 值，已忽略。")
            values_np = values_np[~np.isnan(values_np)]
            if values_np.size == 0:
                print(f"  警告：移除NaN后，'{key_stat}' 没有有效值。")
                continue # calculated_stats[key_stat] 保持为None的字典
        
        if values_np.size > 0:
            mean_val = float(np.mean(values_np))
            std_val = float(np.std(values_np))
            min_val = float(np.min(values_np))
            max_val = float(np.max(values_np))
            
            if std_val < 1e-6:
                print(f"  警告：数值特征 '{key_stat}' 的标准差 ({std_val}) 接近于0。")

            calculated_stats[key_stat] = {'mean': mean_val, 'std': std_val, 'min': min_val, 'max': max_val}
            print(f"  '{key_stat}' 的统计量: Mean={mean_val:.4f}, Std={std_val:.4f}, Min={min_val:.4f}, Max={max_val:.4f}")
        else:
            print(f"  警告：处理后，'{key_stat}' 没有有效值用于计算统计量。")
            # calculated_stats[key_stat] 已经用None值初始化过了
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    print("归一化统计量计算完成。")

    return calculated_stats, word2vec_corpus

# --- load_or_build_vocabs_and_stats 函数保持不变 ---
# 它会调用上面修改过的 _build_vocabs_and_stats_from_paths
def load_or_build_all_preprocessors(
    data_dir_for_saving_loading: str,
    func_cpg_paths_for_training_build: Optional[List[str]] = None,
    force_rebuild_vocabs_stats: bool = False, # 控制ID词汇表和统计量
    force_rebuild_w2v_model: bool = False,   # 控制W2V模型
    min_vocab_freq_for_id: int = 1,
    stats_keys: List[str] = [CONSTANT_VALUE_COL, INSTRUCTION_COUNT_COL], # 使用你已定义的常量
    w2v_vector_size: int = 64,
    w2v_window: int = 5,
    w2v_min_count: int = 1,
    w2v_workers: int = 4,
    w2v_sg: int = 1,
    w2v_seed: int = 42,
    value_clip_range_param: Optional[Tuple[float, float]] = None,
    inst_count_clip_range_param: Optional[Tuple[float, float]] = None
) -> Tuple[Dict[str, Vocabulary], Dict[str, Dict[str, Optional[float]]], Optional[Any]]:

    vocab_save_dir = os.path.join(data_dir_for_saving_loading, "vocabs")
    stats_save_path = os.path.join(data_dir_for_saving_loading, "normalization_stats.json")
    w2v_model_save_dir = os.path.join(data_dir_for_saving_loading, "embeddings_w2v")
    w2v_model_filename = f"word2vec_vs{w2v_vector_size}_win{w2v_window}_mc{w2v_min_count}_sg{w2v_sg}_seed{w2v_seed}.model"
    w2v_model_save_path = os.path.join(w2v_model_save_dir, w2v_model_filename)

    os.makedirs(vocab_save_dir, exist_ok=True)
    os.makedirs(w2v_model_save_dir, exist_ok=True)

    vocab_names_for_id = ["node_type_str_vocab", "opcode_vocab", "llvm_type_vocab"]
    id_vocabs: Dict[str, Vocabulary] = {}
    norm_stats: Optional[Dict[str, Dict[str, Optional[float]]]] = None
    w2v_model: Optional[Any] = None

    # --- 1. 尝试加载 ---
    # 加载 ID 词汇表
    if not force_rebuild_vocabs_stats:
        try:
            loaded_all_id_vocabs = True
            for name in vocab_names_for_id:
                vocab_path = os.path.join(vocab_save_dir, f"{name}.json")
                if os.path.exists(vocab_path):
                    id_vocabs[name] = Vocabulary.load(vocab_path)
                else:
                    loaded_all_id_vocabs = False; break
            if loaded_all_id_vocabs: print("所有ID词汇表加载成功。")
            else: id_vocabs = {} # 如果部分加载失败，则清空以强制重建
        except Exception as e:
            print(f"加载ID词汇表时出错: {e}。将尝试重建。")
            id_vocabs = {}

    # 加载数值统计量
    if not force_rebuild_vocabs_stats and os.path.exists(stats_save_path): # 只有当不强制重建且文件存在时才加载
        try:
            with open(stats_save_path, 'r', encoding='utf-8') as f:
                norm_stats = json.load(f)
            print(f"数值统计量从 '{stats_save_path}' 加载成功。")
        except Exception as e:
            print(f"加载数值统计量失败: {e}。将尝试重建。")
            norm_stats = None # 加载失败则清空

    # 加载 Word2Vec 模型
    if not force_rebuild_w2v_model:
        w2v_model = load_w2v_model(w2v_model_save_path) # load_w2v_model 内部会打印日志

    # --- 2. 判断是否需要遍历数据以进行构建 ---
    # 如果ID词汇表不完整 或 统计量未加载 或 W2V模型未加载，并且相应的force_rebuild标志为True，则需要数据遍历
    id_vocabs_need_build = force_rebuild_vocabs_stats or not id_vocabs or len(id_vocabs) != len(vocab_names_for_id)
    norm_stats_need_build = force_rebuild_vocabs_stats or norm_stats is None
    w2v_model_needs_build_or_rebuild = force_rebuild_w2v_model or w2v_model is None
    
    # 只要有一个需要构建，就需要原始数据
    needs_data_pass_for_building = id_vocabs_need_build or norm_stats_need_build or w2v_model_needs_build_or_rebuild

    if needs_data_pass_for_building:
        if func_cpg_paths_for_training_build is None or not func_cpg_paths_for_training_build:
            # 如果需要构建但没有提供数据路径，这是一个问题，除非所有组件都已成功加载
            # 但我们已经到了这一步，说明至少有一个组件需要构建且没有数据
            error_msg = "func_cpg_paths_for_training_build 是必需的，因为以下一个或多个组件需要构建且没有数据："
            if id_vocabs_need_build: error_msg += "\n  - ID Vocabularies"
            if norm_stats_need_build: error_msg += "\n  - Normalization Stats"
            if w2v_model_needs_build_or_rebuild: error_msg += "\n  - Word2Vec Model"
            raise ValueError(error_msg)

        print("\n需要遍历数据以构建缺失或强制重建的预处理器组件...")

        # 如果ID词汇表需要构建，确保它们被初始化
        if id_vocabs_need_build and not id_vocabs: # 只有当id_vocabs为空时才重新初始化
            print("初始化空的ID词汇表对象...")
            id_vocabs["node_type_str_vocab"] = Vocabulary(name="node_type_str_vocab", add_unk=True)
            id_vocabs["opcode_vocab"] = Vocabulary(name="opcode_vocab", add_unk=True, add_pad=True)
            id_vocabs["llvm_type_vocab"] = Vocabulary(name="llvm_type_vocab", add_unk=True, add_pad=True)

        # 执行数据遍历，获取所有原始数据
        # 注意：_build_... 函数会就地修改传入的 id_vocabs (如果它们被传入且需要构建)
        # 它返回的是新计算的统计量和W2V语料
        print("调用 _build_vocabs_and_stats_and_w2v_corpus_from_paths...")
        calculated_norm_stats, word2vec_corpus = _build_vocabs_and_stats_and_w2v_corpus_from_paths(
            func_cpg_paths_for_training_build,
            id_vocabs, # 传递当前（可能为空或部分加载的）id_vocabs
            min_vocab_freq_for_id,
            stats_keys, # 使用函数参数名
            value_clip_range=value_clip_range_param,
            inst_count_clip_range=inst_count_clip_range_param
        )

        # 如果ID词汇表或统计量需要构建，则保存它们
        if id_vocabs_need_build or norm_stats_need_build:
            norm_stats = calculated_norm_stats # 使用新计算的统计量

            print("\n保存新构建的ID词汇表和/或统计量...")
            for name, vocab_obj in id_vocabs.items():
                vocab_obj.save(os.path.join(vocab_save_dir, f"{name}.json"))
            if norm_stats:
                with open(stats_save_path, 'w', encoding='utf-8') as f: json.dump(norm_stats, f, indent=2)
                print(f"  归一化统计量已保存到 {stats_save_path}")
            else:
                print("  警告: 计算得到的 norm_stats 为空，未保存。")

        # 如果W2V模型需要构建
        if w2v_model_needs_build_or_rebuild:
            if word2vec_corpus:
                w2v_model = train_w2v_model(
                    corpus=word2vec_corpus, save_path=w2v_model_save_path,
                    vector_size=w2v_vector_size, window=w2v_window, min_count=w2v_min_count,
                    workers=w2v_workers, sg=w2v_sg, seed=w2v_seed
                )
            else:
                print("错误: Word2Vec语料为空，无法训练Word2Vec模型。w2v_model 将为 None。")
                w2v_model = None # 确保如果语料为空，模型也是None

    # --- 3. 最后的健全性检查和默认值 ---
    if norm_stats is None: # 如果在所有尝试后 norm_stats 仍然是 None
        print("警告: 最终 norm_stats 为 None。使用默认空统计量。")
        norm_stats = {key: {'mean': None, 'std': None, 'min': None, 'max': None} for key in stats_keys}
    if not id_vocabs: # 如果 id_vocabs 仍然是空的
        print("警告: 最终 id_vocabs 为空。使用默认空词汇表对象。")
        id_vocabs["node_type_str_vocab"] = Vocabulary(name="node_type_str_vocab", add_unk=True)
        id_vocabs["opcode_vocab"] = Vocabulary(name="opcode_vocab", add_unk=True, add_pad=True)
        id_vocabs["llvm_type_vocab"] = Vocabulary(name="llvm_type_vocab", add_unk=True, add_pad=True)
    if w2v_model is None:
        print("警告: 最终 w2v_model 为 None。")


    print("\nID词汇表、归一化统计量和Word2Vec模型准备流程结束。")
    return id_vocabs, norm_stats, w2v_model