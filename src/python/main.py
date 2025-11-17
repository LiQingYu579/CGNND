# python/main.py

import os
import json
import sys
import random
import time
import torch
import shutil # 用于 FORCE_REPROCESS_CPGDATASET
import torch.optim as optim
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader as TorchDataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import Optional, Dict, List, Tuple, Union
#from feature_extractor import W2V_DIM_CONFIG
from feature_extractor import NODE_FEATURE_DIM_TOTAL
TOTAL_NODE_FEATURE_DIM = NODE_FEATURE_DIM_TOTAL
#TOTAL_NODE_FEATURE_DIM = 3 * W2V_DIM_CONFIG + 2
# --- 路径设置 ---
current_script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_script_dir, '..'))
DATA_DIR = os.path.join(project_root, "data")
MAPPINGS_DIR = os.path.join(DATA_DIR, "mappings")
PAIRS_DIR = os.path.join(DATA_DIR, "pairs")
MODEL_SAVE_DIR = os.path.join(DATA_DIR, "saved_models") # 用于保存训练好的模型
LOGS_DIR = os.path.join(DATA_DIR, "logs_tensorboard") # TensorBoard日志

if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- 导入自定义模块 ---
try:
    from python.utils.vocabulary import Vocabulary
    from python.utils.vocabulary_builder import load_or_build_all_preprocessors
    from python.utils.data_splitter import split_dataset_by_problem_folders
    from python.utils.pair_generator import generate_file_pairs_for_set
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # VVVVVVVVVVVVVVVVVVVV   导入 FCG 加载器   VVVVVVVVVVVVVVVVVVVVVVVVVVVV
    #from python.utils.fcg_utils import *
    # ^^^^^^^^^^^^^^^^^^^^   导入 FCG 加载器   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    from python.data_loader import CPGDataset
    from python.models.cpg_gnn import CPGNN_FuncLevel
    from python.models.file_aggregator import FileAggregator # 不再使用
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # VVVVVVVVVVVVVVVVVVVV   导入新的文件级GNN   VVVVVVVVVVVVVVVVVVVVVVVVVVVV
    from python.models.file_level_gnn import FileLevelGNN
    # ^^^^^^^^^^^^^^^^^^^^   导入新的文件级GNN   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    #from python.feature_extractor import NUM_ID_FEATURES, NUM_NUMERIC_FEATURES
    from python.models.clone_detector import CloneDetectionHead
    from python.pair_data_loader import FileClonePairDataset, clone_pair_collate_fn, create_fully_defined_empty_batch
except ImportError as e:
    print(f"导入错误: {e}\n"
          f"请确保所有必要的模块都在正确的路径下，并且 PYTHONPATH 设置正确（如果需要）。\n"
          f"特别是检查 python.utils.fcg_utils 是否存在且包含 load_fcg_for_ll_dir。\n"
          f"以及 python.models.file_level_gnn 是否存在。")
    exit()


# === train_one_epoch 和 evaluate 函数 (已根据 FCG 修改) ===
def train_one_epoch(cpg_model, aggregator_component_in_use, detection_head,
                    loader, optimizer, criterion, device,is_fcg_aggregation: bool):
    cpg_model.train()
    aggregator_component_in_use.train()
    detection_head.train()
    
    total_loss = 0.0; processed_pairs = 0; correct_predictions = 0; total_predictions = 0

    for batch_idx, batch_items_list in enumerate(loader):
        # # +++++++++++++++++++++ DEBUGGING +++++++++++++++++++++
        # print(f"DEBUG (train_one_epoch): batch_idx={batch_idx}, type(batch_items_list)={type(batch_items_list)}")
        # if isinstance(batch_items_list, list) or isinstance(batch_items_list, tuple): # 先检查是不是序列
        #      print(f"DEBUG (train_one_epoch): len(batch_items_list)={len(batch_items_list)}")
        #      # for i, item in enumerate(batch_items_list):
        #      # print(f"DEBUG: item {i} type: {type(item)}") # 打印每个元素的类型，如果需要
        # else:
        #      print(f"DEBUG (train_one_epoch): batch_items_list is not a list or tuple. Value: {batch_items_list}")
        # # +++++++++++++++++++++++++++++++++++++++++++++++++++++
        if not ((isinstance(batch_items_list, list) or isinstance(batch_items_list, tuple)) and \
                len(batch_items_list) == 9):
            print(f"警告 (训练): collate_fn 返回的元素数量不正确 (期望9, 得到{len(batch_items_list)})，跳过此批次。")
            continue
        
        mega_batch_A, file_indicator_A, fcg_indices_A_list, fcg_attrs_A_list, \
        mega_batch_B, file_indicator_B, fcg_indices_B_list, fcg_attrs_B_list, \
        labels_batch_original = batch_items_list
        
        batch_A_graphs = mega_batch_A.to(device) if mega_batch_A is not None and hasattr(mega_batch_A, 'num_graphs') else create_fully_defined_empty_batch().to(device)
        file_indicator_A = file_indicator_A.to(device) if file_indicator_A is not None else torch.empty(0, dtype=torch.long).to(device)
        batch_B_graphs = mega_batch_B.to(device) if mega_batch_B is not None and hasattr(mega_batch_B, 'num_graphs') else create_fully_defined_empty_batch().to(device)
        file_indicator_B = file_indicator_B.to(device) if file_indicator_B is not None else torch.empty(0, dtype=torch.long).to(device)
        labels_batch = labels_batch_original.to(device) if labels_batch_original is not None else torch.empty(0,1, dtype=torch.float).to(device)
        
        if labels_batch.numel() == 0: continue
        num_pairs_in_dl_batch = labels_batch.size(0)
        if num_pairs_in_dl_batch == 0: continue
        
        optimizer.zero_grad()
        func_embeds_A = cpg_model(batch_A_graphs)
        func_embeds_B = cpg_model(batch_B_graphs)
        # ++++++++++++++++++++++ 根据标志调用聚合器 ++++++++++++++++++++++
        if is_fcg_aggregation:
            # FileLevelGNN 需要 FCG 数据
            file_embed_A = aggregator_component_in_use(func_embeds_A, file_indicator_A,
                                                       fcg_indices_A_list, fcg_attrs_A_list,
                                                       num_files_in_batch_expected=num_pairs_in_dl_batch)
            file_embed_B = aggregator_component_in_use(func_embeds_B, file_indicator_B,
                                                       fcg_indices_B_list, fcg_attrs_B_list,
                                                       num_files_in_batch_expected=num_pairs_in_dl_batch)
        else:
            # FileAggregator 不需要 FCG 数据
            file_embed_A = aggregator_component_in_use(func_embeds_A, file_indicator_A,
                                                       num_files_in_batch_expected=num_pairs_in_dl_batch)
            file_embed_B = aggregator_component_in_use(func_embeds_B, file_indicator_B,
                                                       num_files_in_batch_expected=num_pairs_in_dl_batch)
        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        
        logits = detection_head(file_embed_A, file_embed_B)
        loss = criterion(logits, labels_batch)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * num_pairs_in_dl_batch
        processed_pairs += num_pairs_in_dl_batch
        preds = (torch.sigmoid(logits) > 0.5).float()
        correct_predictions += (preds == labels_batch).sum().item()
        total_predictions += labels_batch.numel()

        if (batch_idx + 1) % 20 == 0: # 调整打印频率
            print(f"    Train Batch [{batch_idx+1}/{len(loader)}], Avg Loss so far: {(total_loss / processed_pairs):.4f}")
    
    avg_loss = total_loss / processed_pairs if processed_pairs > 0 else 0.0
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
    # print(f"  --- 训练周期结束 --- 平均损失: {avg_loss:.4f}, 准确率: {accuracy:.4f}")
    return avg_loss, accuracy

def evaluate(cpg_model, aggregator_component_in_use, detection_head,
             loader, criterion, device,is_fcg_aggregation: bool) -> Dict[str, float]:
    cpg_model.eval()
    aggregator_component_in_use.eval()
    detection_head.eval()
    
    total_loss = 0.0; processed_pairs = 0
    all_true_labels = []; all_predicted_labels = []

    with torch.no_grad():
        for batch_idx, batch_items_list in enumerate(loader):
            if not ((isinstance(batch_items_list, list) or isinstance(batch_items_list, tuple)) and \
                len(batch_items_list) == 9):
                print(f"警告 (评估): collate_fn 返回的元素数量不正确 (期望9, 得到{len(batch_items_list)})，跳过此批次。")
                continue
            
            mega_batch_A, file_indicator_A, fcg_indices_A_list, fcg_attrs_A_list, \
            mega_batch_B, file_indicator_B, fcg_indices_B_list, fcg_attrs_B_list, \
            labels_batch_original = batch_items_list

            batch_A_graphs = mega_batch_A.to(device) if mega_batch_A is not None and hasattr(mega_batch_A, 'num_graphs') else create_fully_defined_empty_batch().to(device)
            file_indicator_A = file_indicator_A.to(device) if file_indicator_A is not None else torch.empty(0, dtype=torch.long).to(device)
            batch_B_graphs = mega_batch_B.to(device) if mega_batch_B is not None and hasattr(mega_batch_B, 'num_graphs') else create_fully_defined_empty_batch().to(device)
            file_indicator_B = file_indicator_B.to(device) if file_indicator_B is not None else torch.empty(0, dtype=torch.long).to(device)
            labels_batch = labels_batch_original.to(device) if labels_batch_original is not None else torch.empty(0,1, dtype=torch.float).to(device)

            if labels_batch.numel() == 0: continue
            num_pairs_in_dl_batch = labels_batch.size(0)
            if num_pairs_in_dl_batch == 0: continue

            func_embeds_A = cpg_model(batch_A_graphs)
            func_embeds_B = cpg_model(batch_B_graphs)
            
            
            if is_fcg_aggregation:
                file_embed_A = aggregator_component_in_use(func_embeds_A, file_indicator_A, fcg_indices_A_list, fcg_attrs_A_list, num_files_in_batch_expected=num_pairs_in_dl_batch)
                file_embed_B = aggregator_component_in_use(func_embeds_B, file_indicator_B, fcg_indices_B_list, fcg_attrs_B_list, num_files_in_batch_expected=num_pairs_in_dl_batch)
            else:
                file_embed_A = aggregator_component_in_use(func_embeds_A, file_indicator_A, num_files_in_batch_expected=num_pairs_in_dl_batch)
                file_embed_B = aggregator_component_in_use(func_embeds_B, file_indicator_B, num_files_in_batch_expected=num_pairs_in_dl_batch)
            logits = detection_head(file_embed_A, file_embed_B)
            loss = criterion(logits, labels_batch)
            
            total_loss += loss.item() * num_pairs_in_dl_batch
            processed_pairs += num_pairs_in_dl_batch
            probs = torch.sigmoid(logits)
            predicted_batch_labels = (probs > 0.5).float()
            all_predicted_labels.extend(predicted_batch_labels.cpu().numpy().flatten())
            all_true_labels.extend(labels_batch.cpu().numpy().flatten())
    
    avg_loss = total_loss / processed_pairs if processed_pairs > 0 else float('inf')
    metrics = {"loss": avg_loss, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    if len(all_true_labels) > 0 and len(all_predicted_labels) == len(all_true_labels):
        try:
            metrics["accuracy"] = accuracy_score(all_true_labels, all_predicted_labels)
            metrics["precision"] = precision_score(all_true_labels, all_predicted_labels, pos_label=1, zero_division=0)
            metrics["recall"] = recall_score(all_true_labels, all_predicted_labels, pos_label=1, zero_division=0)
            metrics["f1"] = f1_score(all_true_labels, all_predicted_labels, pos_label=1, zero_division=0)
        except ValueError as e: print(f"计算评估指标时出错: {e} (可能是由于标签全为同一类别或预测全为同一类别导致)")
    else:
        print("评估指标计算跳过：真实标签或预测标签为空或长度不匹配。")
    return metrics

# === 辅助函数：加载或构建 LLVM IR 文件目录到函数 .pt 文件名的映射 ===
# (_build_ll_dir_to_func_pt_map_internal 和 load_or_build_ll_dir_map 保持不变，如之前版本)
def _build_ll_dir_to_func_pt_map_internal(
    cpg_datasets_for_map: Dict[str, Optional[CPGDataset]],
    data_dir_root: str
) -> Dict[str, List[str]]:
    mapping: Dict[str, List[str]] = {}
    for dataset_name, dataset_instance in cpg_datasets_for_map.items():
        if dataset_instance is None: continue
        if not (hasattr(dataset_instance, 'func_cpg_dirs') and \
                hasattr(dataset_instance, 'processed_file_names') and \
                dataset_instance.func_cpg_dirs is not None and \
                dataset_instance.processed_file_names is not None):
            print(f"警告 (_build_map): Dataset '{dataset_name}' 缺少 func_cpg_dirs 或 processed_file_names。")
            continue
        if len(dataset_instance.func_cpg_dirs) != len(dataset_instance.processed_file_names):
            print(f"警告 (_build_map): Dataset '{dataset_name}' 路径 ({len(dataset_instance.func_cpg_dirs)}) 和文件名 ({len(dataset_instance.processed_file_names)}) 列表长度不匹配。")
            continue

        print(f"  为数据集 '{dataset_name}' 构建映射，包含 {len(dataset_instance.func_cpg_dirs)} 个函数CPG...")
        for func_cpg_original_path, pt_basename in zip(dataset_instance.func_cpg_dirs, dataset_instance.processed_file_names):
            try:
                ll_file_dir_abs_path = os.path.dirname(func_cpg_original_path)
                ll_dir_relative_path = os.path.relpath(ll_file_dir_abs_path, data_dir_root).replace('\\', '/')
                if ll_dir_relative_path not in mapping: mapping[ll_dir_relative_path] = []
                mapping[ll_dir_relative_path].append(pt_basename)
            except ValueError as ve: pass # print(f"  创建相对路径时出错: {ve}...")
            except Exception as e: pass # print(f"  处理路径 {func_cpg_original_path} 时未知错误: {e}")
    return mapping

def load_or_build_ll_dir_map(
    map_save_path: str,
    cpg_datasets_for_this_map: Dict[str, Optional[CPGDataset]],
    data_dir_root: str,
    force_rebuild: bool = False
) -> Dict[str, List[str]]:
    os.makedirs(os.path.dirname(map_save_path), exist_ok=True)
    if not force_rebuild and os.path.exists(map_save_path):
        try:
            with open(map_save_path, 'r', encoding='utf-8') as f: mapping = json.load(f)
            print(f"  成功从 '{map_save_path}' 加载 LL_Dir 到 Func_PT 的映射。")
            return mapping
        except Exception as e: print(f"  从 '{map_save_path}' 加载映射失败: {e}。将重新构建。")

    mapping = _build_ll_dir_to_func_pt_map_internal(cpg_datasets_for_this_map, data_dir_root)
    try:
        with open(map_save_path, 'w', encoding='utf-8') as f: json.dump(mapping, f, indent=2)
        print(f"  LL_Dir 到 Func_PT 的映射已保存到 '{map_save_path}'。")
    except Exception as e: print(f"  保存映射到 '{map_save_path}' 失败: {e}。")
    return mapping

# === 辅助函数：加载或生成文件对 ===
# (load_or_generate_file_pairs 保持不变，它调用 utils.pair_generator.generate_file_pairs_for_set)
def load_or_generate_file_pairs(
    pairs_save_path: str,
    set_problem_folder_names: List[str],
    data_dir: str,
    max_pos_pairs_per_problem: Optional[int],
    neg_pair_ratio_or_count: Optional[Union[int, float]],
    seed: int,
    force_rebuild: bool = False
) -> List[Tuple[str, str, int]]:
    os.makedirs(os.path.dirname(pairs_save_path), exist_ok=True)
    if not force_rebuild and os.path.exists(pairs_save_path):
        try:
            with open(pairs_save_path, 'r', encoding='utf-8') as f: pairs_as_lists = json.load(f)
            pairs = [tuple(p) for p in pairs_as_lists]
            print(f"  成功从 '{pairs_save_path}' 加载文件对 (共 {len(pairs)} 对)。")
            return pairs
        except Exception as e: print(f"  从 '{pairs_save_path}' 加载文件对失败: {e}。将重新生成。")

    pairs = generate_file_pairs_for_set(
        set_problem_folder_names=set_problem_folder_names,
        data_dir=data_dir,
        max_pos_pairs_per_problem=max_pos_pairs_per_problem,
        num_neg_pairs_target=neg_pair_ratio_or_count,
        seed=seed
    )
    try:
        with open(pairs_save_path, 'w', encoding='utf-8') as f: json.dump(pairs, f, indent=2)
        print(f"  文件对已保存到 '{pairs_save_path}' (共 {len(pairs)} 对)。")
    except Exception as e: print(f"  保存文件对到 '{pairs_save_path}' 失败: {e}。")
    return pairs


if __name__ == "__main__":
     # --- 选择运行设备 ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # --- 配置参数 ---

    # --- 1. 重建标志 (Booleans) ---
    # 如果为True，则强制重新执行相应的数据预处理步骤，即使已存在缓存文件。
    # 首次运行或修改了相关逻辑/数据时，应设为True。
    FORCE_REBUILD_VOCAB_STATS = False  # 是否强制重建词汇表和归一化统计数据
    FORCE_REBUILD_LL_DIR_MAP = False   # 是否强制重建 LL文件目录 到 函数.pt文件 的映射
    FORCE_REBUILD_PAIRS = True        # 是否强制重新生成训练/验证/测试文件对
    FORCE_REPROCESS_CPGDATASET = False # 是否强制重新处理原始CSV文件到PyG的Data对象(.pt文件)
    FORCE_REBUILD_W2V_MODEL = False
    # --- 2. 数据集和预处理参数 ---
    MIN_VOCAB_FREQ = 2              # 构建词汇表时词元的最小频率，低于此频率的词将被忽略 (除了UNK/PAD)
    STATS_KEYS = ['value', 'instruction_count'] # 需要计算归一化统计量的数值特征的列名
    TRAIN_RATIO = 0.7               # 训练集在问题文件夹划分中所占的比例
    VAL_RATIO = 0.15                # 验证集在问题文件夹划分中所占的比例 (测试集为 1-TRAIN_RATIO-VAL_RATIO)
    RANDOM_SEED = 42                # 用于所有随机过程 (如数据划分、采样) 的种子，确保结果可复现
    # 指定使用哪些问题文件夹进行训练/测试。如果为None，则使用data_dir下所有可识别的问题文件夹。
    # 例如: ["1", "2", "10"] 只使用问题1, 2, 10。用于快速测试或特定任务。
    PROBLEMS_TO_USE_SUBSET = None
    # 从每个问题文件夹中采样多少个.ll文件（解决方案）。如果为None，则使用该问题下的所有.ll文件。
    # 用于在数据量过大时进行缩减，或进行快速实验。
    FILES_TO_SAMPLE_PER_PROBLEM = None

    # --- 3. CPGNN_FuncLevel (函数级GNN) 模型配置 ---
    EMBEDDING_DIM = 128             # 类别特征 (如节点类型, opcode) 嵌入后的向量维度
    CPG_GNN_HIDDEN_DIM = 256        # 函数级GNN中间层的隐藏单元数量
    CPG_GNN_LAYERS = 2              # 函数级GNN的层数
    NUM_CPG_EDGE_TYPES = 3          # 函数内部CPG边的类型数量 (例如 AST, CFG, PDG)。用于RGCN。
                                    # 需要与 data_loader.py 中 edge_attr 的编码方式匹配。
    FUNC_EMBEDDING_DIM = 256        # CPGNN_FuncLevel 输出的函数嵌入向量的最终维度



    # ++++++++++++++++++++++ 新增控制标志 ++++++++++++++++++++++
    # USE_FCG_AGGREGATION = True  # 设置为 True 使用 FileLevelGNN (基于FCG)
    USE_FCG_AGGREGATION = False # 设置为 False 使用 FileAggregator (简单均值/最大/求和池化)
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # 如果使用简单聚合，定义其方法
    FILE_AGGREGATION_METHOD = "mean" # 仅当 USE_FCG_AGGREGATION = False 时有效

    # FileLevelGNN 的配置 (仅当 USE_FCG_AGGREGATION = True 时有效)
    # FileLevelGNN (文件级GNN, 处理FCG) 模型配置 ---
    FILE_GNN_HIDDEN_DIM = 128       # 文件级GNN中间层的隐藏单元数量
    FILE_GNN_LAYERS = 1             # 文件级GNN的层数 (通常1-2层)
    # 文件级GNN的类型。可选: "gcn", "gat"。
    FILE_GNN_TYPE = "gcn"
    # NUM_FCG_RELATIONS = 1         # (仅当FILE_GNN_TYPE="rgcn"时需要) FCG边的类型数量。
    GAT_HEADS_FILE_GNN = 4          # (仅当FILE_GNN_TYPE="gat"时需要) GAT层中的注意力头数量。

    # --- 5. CloneDetectionHead (最终MLP分类头) 配置 ---
    MLP_HIDDEN_DIM_CLONE_HEAD = 128 # MLP分类头的隐藏层维度


    # --- Word2Vec 参数 (之前可能分散定义，现在集中) ---
    W2V_VECTOR_SIZE = 64
    W2V_WINDOW = 5
    W2V_MIN_COUNT = 1
    W2V_WORKERS = 4
    W2V_SG = 1 # 1 for Skip-gram



    # --- 6. 训练超参数 ---
    DROPOUT_RATE = 0.4              # 模型中使用的Dropout比率 (用于GNN层和MLP层)
    USE_BATCH_NORM_CPG_GNN = True   # 是否在CPGNN_FuncLevel中使用BatchNorm层
    NUM_EPOCHS = 30                 # 训练的总轮数
    # 每个批次包含的文件对数量。实际送入GNN的图数量会更大 (BATCH_SIZE * 平均每个文件的函数数)。
    # 需要根据GPU显存大小调整。
    BATCH_SIZE = 32 # 之前是512，对于有FCG的模型，64或128可能更合适开始
    LEARNING_RATE = 0.001             # 优化器的初始学习率
    EARLY_STOPPING_PATIENCE = 15     # 验证集指标连续多少轮没有提升后提前停止训练
    # 是否在DataLoader中使用pin_memory。如果数据在CPU上，GPU训练时设为True可加速数据传输。
    PIN_MEMORY_DATALOADER = False
    # DataLoader中使用的工作进程数量。大于0时启用多进程加载。
    # Windows下设为0可能更稳定。Linux下可设为CPU核心数。
    NUM_WORKERS_DATALOADER = 4


    # --- 7. 文件对生成参数 ---
    # 训练集中，每个问题文件夹最多生成多少个正样本对 (相似文件对)。None表示不限制。
    MAX_POS_PAIRS_PER_PROBLEM_TRAIN = 15000
    # 训练集中，负样本对数量相对于正样本对数量的比例。例如3.0表示负样本是正样本的3倍。
    # 也可以是一个整数，表示负样本的绝对数量目标。
    TARGET_NEG_PAIRS_TRAIN_RATIO = 2.0
    # 验证集中，每个问题文件夹最多生成多少个正样本对。
    MAX_POS_PAIRS_PER_PROBLEM_VAL = 1000
    # 验证集中，负样本对数量相对于正样本对数量的比例。
    TARGET_NEG_PAIRS_VAL_RATIO = 2.0


    # --- 初始化 TensorBoard ---
    os.makedirs(LOGS_DIR, exist_ok=True)
    current_time_str = time.strftime("%Y%m%d-%H%M%S")
    # 构造一个有意义的运行名称，包含关键参数，便于在TensorBoard中区分不同实验
    run_name_parts = [
        "clone",
        current_time_str,
        f"LR{LEARNING_RATE:.0e}", # 学习率的科学计数法
        f"BS{BATCH_SIZE}",
        f"CPGNN{CPG_GNN_LAYERS}L{CPG_GNN_HIDDEN_DIM}H",
        f"FCGNN{FILE_GNN_LAYERS}L{FILE_GNN_HIDDEN_DIM}H-{FILE_GNN_TYPE}",
        f"NEG{TARGET_NEG_PAIRS_TRAIN_RATIO}"
    ]
    run_name = "_".join(run_name_parts)
    writer = SummaryWriter(log_dir=os.path.join(LOGS_DIR, run_name))
    print(f"TensorBoard 日志将保存到: {os.path.join(LOGS_DIR, run_name)}")

    # --- 主流程开始 ---
    start_time_total = time.time() # 记录整个流程开始时间
    os.makedirs(MAPPINGS_DIR, exist_ok=True)
    os.makedirs(PAIRS_DIR, exist_ok=True)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    print(f"\n--- 开始模型训练 (FCG Aggregation: {USE_FCG_AGGREGATION}) ---")
    print(f"\n[步骤 1] 数据集划分...")
    train_func_paths, val_func_paths, test_func_paths, split_details = split_dataset_by_problem_folders(
        DATA_DIR, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED,
        PROBLEMS_TO_USE_SUBSET, FILES_TO_SAMPLE_PER_PROBLEM
    )
    
    # ++++++++++++++++++++++ 确保路径列表顺序稳定 ++++++++++++++++++++++
    if train_func_paths: train_func_paths.sort()
    if val_func_paths: val_func_paths.sort()
    if test_func_paths: test_func_paths.sort()
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    if not train_func_paths: exit("错误：训练集函数路径列表为空！")
    print(f"  函数CPG目录: Train={len(train_func_paths)}, Val={len(val_func_paths)}, Test={len(test_func_paths)}")

    print(f"\n[步骤 2] 加载/构建词汇表和归一化统计量...")
    vocabs, norm_stats, w2v_model = load_or_build_all_preprocessors(
        DATA_DIR,
        train_func_paths, # 仅用训练集构建所有预处理器
        force_rebuild_vocabs_stats=FORCE_REBUILD_VOCAB_STATS, # 总开关也影响这个
        force_rebuild_w2v_model=FORCE_REBUILD_W2V_MODEL or FORCE_REBUILD_VOCAB_STATS, # 如果总开关开了，W2V也重建
        min_vocab_freq_for_id=MIN_VOCAB_FREQ,
        stats_keys=STATS_KEYS,
        w2v_vector_size=W2V_VECTOR_SIZE,
        w2v_window=W2V_WINDOW,
        w2v_min_count=W2V_MIN_COUNT,
        w2v_workers=W2V_WORKERS,
        w2v_sg=W2V_SG,
        w2v_seed=RANDOM_SEED # 确保传递或导入RANDOM_SEED
    )
    if w2v_model is None and not (FORCE_REBUILD_W2V_MODEL or FORCE_REBUILD_VOCAB_STATS) :
        print("严重警告: Word2Vec模型未能加载，且未强制重建。特征提取将使用零向量。")
    elif w2v_model is None and (FORCE_REBUILD_W2V_MODEL or FORCE_REBUILD_VOCAB_STATS):
        print("严重警告: Word2Vec模型构建失败。特征提取将使用零向量。")


    print(f"\n[步骤 3] 创建基础 CPGDataset (处理 .csv 到 .pt)...")
    train_processed_root = os.path.join(DATA_DIR, f"processed_train_seed{RANDOM_SEED}")
    val_processed_root = os.path.join(DATA_DIR, f"processed_val_seed{RANDOM_SEED}")
    # test_processed_root = os.path.join(DATA_DIR, f"processed_test_seed{RANDOM_SEED}")

    if FORCE_REPROCESS_CPGDATASET:
        print(f"INFO: FORCE_REPROCESS_CPGDATASET is True. Removing old processed directories...")
        if os.path.exists(train_processed_root): shutil.rmtree(train_processed_root)
        if val_func_paths and os.path.exists(val_processed_root): shutil.rmtree(val_processed_root)

    base_cpg_datasets: Dict[str, Optional[CPGDataset]] = {"train": None, "val": None, "test": None}
    if train_func_paths:
        os.makedirs(train_processed_root, exist_ok=True)
        print(f"  为训练集创建CPGDataset...")
        base_cpg_datasets["train"] = CPGDataset(
            train_processed_root, train_func_paths,
            # vocabs, # 如果不再使用
            norm_stats,
            w2v_model=w2v_model,
            w2v_embedding_dim=W2V_VECTOR_SIZE # 使用配置中的W2V维度
            )
    if val_func_paths:
        os.makedirs(val_processed_root, exist_ok=True)
        base_cpg_datasets["val"] = CPGDataset(
            val_processed_root, val_func_paths,
            # vocabs, # 如果不再使用
            norm_stats,
            w2v_model=w2v_model,
            w2v_embedding_dim=W2V_VECTOR_SIZE # 使用配置中的W2V维度
            )

    # if test_func_paths: ...

    print(f"\n[步骤 3b] 加载/构建 LL_Dir 到 Func_PT 的映射...")
    ll_dir_to_func_map_train, ll_dir_to_func_map_val = {}, {}
    if base_cpg_datasets.get("train"):
        ll_dir_to_func_map_train = load_or_build_ll_dir_map(
            os.path.join(MAPPINGS_DIR, f"train_ll_map_seed{RANDOM_SEED}.json"),
            {"train": base_cpg_datasets["train"]}, DATA_DIR, FORCE_REBUILD_LL_DIR_MAP
        )
    if base_cpg_datasets.get("val"):
        ll_dir_to_func_map_val = load_or_build_ll_dir_map(
            os.path.join(MAPPINGS_DIR, f"val_ll_map_seed{RANDOM_SEED}.json"),
            {"val": base_cpg_datasets["val"]}, DATA_DIR, FORCE_REBUILD_LL_DIR_MAP
        )

    print(f"\n[步骤 4] 加载/生成文件对...")
    train_file_pairs, val_file_pairs = [], []
    if split_details.get('train_problem_names'):
        train_file_pairs = load_or_generate_file_pairs(
            os.path.join(PAIRS_DIR, f"train_pairs_r{TARGET_NEG_PAIRS_TRAIN_RATIO}_seed{RANDOM_SEED}.json"),
            split_details['train_problem_names'], DATA_DIR,
            MAX_POS_PAIRS_PER_PROBLEM_TRAIN, TARGET_NEG_PAIRS_TRAIN_RATIO,
            RANDOM_SEED, FORCE_REBUILD_PAIRS
        )
    if split_details.get('val_problem_names') and val_func_paths:
        val_file_pairs = load_or_generate_file_pairs(
            os.path.join(PAIRS_DIR, f"val_pairs_r{TARGET_NEG_PAIRS_VAL_RATIO}_seed{RANDOM_SEED}.json"),
            split_details['val_problem_names'], DATA_DIR,
            MAX_POS_PAIRS_PER_PROBLEM_VAL, TARGET_NEG_PAIRS_VAL_RATIO,
            RANDOM_SEED + 1, FORCE_REBUILD_PAIRS # 使用不同seed for val pairs
        )
    print(f"  文件对数量: Train={len(train_file_pairs)}, Val={len(val_file_pairs)}")
    if not train_file_pairs: exit("错误: 训练文件对为空！检查pair生成或数据集划分。")


    print(f"\n[步骤 5] 创建 FileClonePairDataset 和 DataLoader...")
    train_loader: Optional[TorchDataLoader] = None
    val_loader: Optional[TorchDataLoader] = None
    processed_train_data_dir = os.path.join(train_processed_root, "processed") if train_processed_root else None
    processed_val_data_dir = os.path.join(val_processed_root, "processed") if val_processed_root else None

    if train_file_pairs and base_cpg_datasets["train"] and ll_dir_to_func_map_train and processed_train_data_dir:
        if not os.path.isdir(processed_train_data_dir) and len(train_func_paths) > 0:
            print(f"错误: 训练集 .pt 文件目录 '{processed_train_data_dir}' 未找到。")
        else:
            train_clone_dataset = FileClonePairDataset( # <--- 修改：移除 fcg_loader_func, data_dir_root
                train_file_pairs, processed_train_data_dir, ll_dir_to_func_map_train
            )
            if len(train_clone_dataset) > 0:
                train_loader = TorchDataLoader(
                    train_clone_dataset, batch_size=BATCH_SIZE, shuffle=True,
                    collate_fn=clone_pair_collate_fn, num_workers=NUM_WORKERS_DATALOADER,
                    pin_memory=PIN_MEMORY_DATALOADER, persistent_workers=(NUM_WORKERS_DATALOADER > 0)
                )
                print(f"  训练 DataLoader 创建: {len(train_clone_dataset)} 样本, {len(train_loader)} 批次.")
            else: print("  警告: 训练集 FileClonePairDataset 为空。")

    if val_file_pairs and base_cpg_datasets.get("val") and ll_dir_to_func_map_val and processed_val_data_dir:
        if not os.path.isdir(processed_val_data_dir) and len(val_func_paths) > 0 :
            print(f"错误: 验证集 .pt 文件目录 '{processed_val_data_dir}' 未找到。")
        else:
            val_clone_dataset = FileClonePairDataset( # <--- 修改：移除 fcg_loader_func, data_dir_root
                val_file_pairs, processed_val_data_dir, ll_dir_to_func_map_val
            )
            if len(val_clone_dataset) > 0:
                val_loader = TorchDataLoader(
                    val_clone_dataset, batch_size=BATCH_SIZE, shuffle=False,
                    collate_fn=clone_pair_collate_fn, num_workers=NUM_WORKERS_DATALOADER,
                    pin_memory=PIN_MEMORY_DATALOADER, persistent_workers=(NUM_WORKERS_DATALOADER > 0)
                )
                print(f"  验证 DataLoader 创建: {len(val_clone_dataset)} 样本, {len(val_loader)} 批次.")
            else: print("  警告: 验证集 FileClonePairDataset 为空。")

    if not train_loader:
        print("错误: 训练 DataLoader 未能创建。程序终止。")
        exit()


    print(f"\n[步骤 6] 实例化模型...")
    vocab_sizes_dict = {k: len(v) for k, v in vocabs.items()}
    padding_indices_dict = {} # 根据你的词汇表定义填充
    if "opcode_vocab" in vocabs and vocabs["opcode_vocab"].pad_idx is not None:
        padding_indices_dict["opcode_vocab_pad_idx"] = vocabs["opcode_vocab"].pad_idx
    if "llvm_type_vocab" in vocabs and vocabs["llvm_type_vocab"].pad_idx is not None:
        padding_indices_dict["llvm_type_vocab_pad_idx"] = vocabs["llvm_type_vocab"].pad_idx

    cpg_gnn_model = CPGNN_FuncLevel(
        input_node_feature_dim=TOTAL_NODE_FEATURE_DIM, # <--- 使用新的总维度常量
        output_embedding_dim=FUNC_EMBEDDING_DIM,
        gnn_hidden_dim=CPG_GNN_HIDDEN_DIM,
        gnn_num_layers=CPG_GNN_LAYERS,
        gnn_type="rgcn", # 假设CPG内部边类型仍用RGCN
        num_relations=NUM_CPG_EDGE_TYPES,
        dropout_rate=DROPOUT_RATE,
        use_batch_norm=USE_BATCH_NORM_CPG_GNN
    ).to(device)

    # ++++++++++++++++++++++ 根据标志选择聚合模型 ++++++++++++++++++++++
    aggregator_component = None # 用于存储选择的聚合模型实例
    parameters_to_optimize = list(cpg_gnn_model.parameters()) # 先加入CPG GNN的参数
    if USE_FCG_AGGREGATION:
        print(f"使用 FCG 聚合策略 (FileLevelGNN, type: {FILE_GNN_TYPE})")
        file_level_gnn_model = FileLevelGNN(
            func_embedding_dim=FUNC_EMBEDDING_DIM,
            file_gnn_hidden_dim=FILE_GNN_HIDDEN_DIM,
            file_gnn_output_dim=FUNC_EMBEDDING_DIM, # 输出文件嵌入维度
            file_gnn_num_layers=FILE_GNN_LAYERS,
            gnn_type=FILE_GNN_TYPE,
            gat_heads=GAT_HEADS_FILE_GNN if FILE_GNN_TYPE == "gat" else 4,
            dropout_rate=DROPOUT_RATE
            # num_fcg_relations=NUM_FCG_RELATIONS, # 如果 FILE_GNN_TYPE == "rgcn"
        ).to(device)
        aggregator_component = file_level_gnn_model
        parameters_to_optimize += list(file_level_gnn_model.parameters())
    else:
        print(f"使用简单聚合策略 (FileAggregator, method: {FILE_AGGREGATION_METHOD})")
        simple_aggregator_model = FileAggregator(
            aggregation_method=FILE_AGGREGATION_METHOD
        ).to(device)
        aggregator_component = simple_aggregator_model
        # 简单的 FileAggregator 通常没有可学习参数，但如果你的版本有，则添加
        if hasattr(simple_aggregator_model, 'parameters'):
             # 检查是否有参数，避免对空列表调用 list() 然后尝试解包（虽然这里是extend）
             model_params = list(simple_aggregator_model.parameters())
             if model_params:
                 parameters_to_optimize += model_params
    clone_detection_head = CloneDetectionHead(
        file_embedding_dim=FUNC_EMBEDDING_DIM, # FileLevelGNN 的输出维度
        hidden_dim=MLP_HIDDEN_DIM_CLONE_HEAD,
        dropout_rate=DROPOUT_RATE
    ).to(device)
    print("模型实例化完成。")

    criterion = nn.BCEWithLogitsLoss().to(device)
    parameters_to_optimize += list(clone_detection_head.parameters()) # 添加检测头的参数
    optimizer = optim.Adam(parameters_to_optimize, lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max', 
        factor=0.1, 
        patience=3, 
        #verbose=True, 
        min_lr=1e-7
    )
    print(f"损失函数: BCEWithLogitsLoss, 优化器: Adam (LR={LEARNING_RATE})")


    print("\n--- 开始模型训练 ---")
    best_val_f1 = 0.0
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n--- Epoch {epoch}/{NUM_EPOCHS} ---")
        epoch_start_time = time.time()

        train_loss, train_accuracy = train_one_epoch(
            cpg_gnn_model, aggregator_component, clone_detection_head,
            train_loader, optimizer, criterion, device,is_fcg_aggregation=USE_FCG_AGGREGATION
        )
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Accuracy/train', train_accuracy, epoch)
        print(f"Epoch {epoch} 训练: Loss={train_loss:.4f}, Acc={train_accuracy:.4f}")

        if val_loader and len(val_loader) > 0:
            val_metrics = evaluate(
                cpg_gnn_model, aggregator_component, clone_detection_head,
                val_loader, criterion, device,is_fcg_aggregation=USE_FCG_AGGREGATION
            )
            val_loss = val_metrics.get("loss", float('inf'))
            val_f1 = val_metrics.get("f1", 0.0) # 监控 F1
            val_precision = val_metrics.get("precision", 0.0)
            val_recall = val_metrics.get("recall", 0.0)
            val_accuracy = val_metrics.get("accuracy", 0.0)

            writer.add_scalar('Loss/validation', val_loss, epoch)
            writer.add_scalar('Accuracy/validation', val_accuracy, epoch)
            writer.add_scalar('Precision/validation', val_precision, epoch)
            writer.add_scalar('Recall/validation', val_recall, epoch)
            writer.add_scalar('F1/validation', val_f1, epoch)
            print(f"Epoch {epoch} 验证: Loss={val_loss:.4f}, Acc={val_accuracy:.4f}, P={val_precision:.4f}, R={val_recall:.4f}, F1={val_f1:.4f}")

            scheduler.step(val_f1) # 基于验证F1调整学习率

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                epochs_no_improve = 0
                # 确保 run_name 在此作用域内可用，通常它是在 main 开始时定义的
                model_save_path = os.path.join(MODEL_SAVE_DIR, f"{run_name}_best_model.pth")
                
                # 构建要保存的状态字典
                save_dict = {
                    'epoch': epoch,
                    'cpg_gnn_model_state_dict': cpg_gnn_model.state_dict(),
                    'detection_head_state_dict': clone_detection_head.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_f1': best_val_f1,
                    'val_metrics_at_best': val_metrics, # 保存当时的完整验证指标
                    'USE_FCG_AGGREGATION': USE_FCG_AGGREGATION, # 同时保存当时的配置，方便加载
                    'config_params': { # (可选) 保存一些关键配置参数
                        'LEARNING_RATE': LEARNING_RATE,
                        'BATCH_SIZE': BATCH_SIZE,
                        'NODE_FEATURE_DIM_TOTAL': TOTAL_NODE_FEATURE_DIM,
                        'FUNC_EMBEDDING_DIM': FUNC_EMBEDDING_DIM,
                        'CPG_GNN_LAYERS': CPG_GNN_LAYERS,
                        # ...
                    }
                }
                
                # ++++++++++++++++++++++ 根据标志保存不同的聚合器状态 ++++++++++++++++++++++
                # aggregator_component 是我们在模型实例化时创建的，指向 FileLevelGNN 或 FileAggregator
                if USE_FCG_AGGREGATION:
                    # 假设 aggregator_component 就是 file_level_gnn_model 实例
                    save_dict['file_level_gnn_model_state_dict'] = aggregator_component.state_dict()
                else:
                    # 假设 aggregator_component 就是 simple_aggregator_model 实例
                    # 只有当 simple_aggregator_model 有可学习参数时才需要保存其 state_dict
                    if hasattr(aggregator_component, 'state_dict') and list(aggregator_component.parameters()):
                        save_dict['simple_aggregator_model_state_dict'] = aggregator_component.state_dict()
                    # 如果 FileAggregator 没有参数，则不需要保存它的状态，加载时重新创建即可
                # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

                torch.save(save_dict, model_save_path)
                print(f"在 Epoch {epoch} 保存了新的最佳模型到 {model_save_path} (Val F1: {best_val_f1:.4f})")
            else:
                epochs_no_improve += 1
                print(f"验证集 F1 未提升 ({val_f1:.4f} vs best {best_val_f1:.4f}). 已连续 {epochs_no_improve} epoch 未提升.")

            if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                print(f"验证集指标连续 {EARLY_STOPPING_PATIENCE} epochs 未提升. 触发早停.")
                break
        else:
            print("验证 DataLoader 为空，跳过验证。如果这不是预期行为，请检查数据和配置。")

        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        print(f"Epoch {epoch} 耗时: {(time.time() - epoch_start_time):.2f}s, 当前学习率: {current_lr:.1e}")
        print("-" * 60)

    writer.close()
    print("\n--- 训练结束 ---")
    if best_epoch > 0:
        print(f"最佳模型在 Epoch {best_epoch} 获得，验证集 F1 分数为: {best_val_f1:.4f}")
    else:
        print("未能找到最佳模型（可能训练轮数太少或验证集有问题）。")

    total_duration_min = (time.time() - start_time_total) / 60
    print(f"\n--- 主流程执行完毕 --- 总耗时: {total_duration_min:.2f} 分钟 ---")