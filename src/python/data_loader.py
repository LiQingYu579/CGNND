# python/data_loader.py

import os
import pandas as pd
import torch
import glob
import numpy as np
from torch_geometric.data import Data, Dataset # Dataset用于创建自定义数据集类
from torch_geometric.data.data import DataEdgeAttr
from typing import List, Dict, Any, Optional,Hashable
import hashlib
from utils.vocabulary import Vocabulary # 确保导入
# 导入特征提取函数和常量
from feature_extractor import extract_features_for_node, NODE_FEATURE_DIM_TOTAL, NUM_NUMERIC_FEATURES
from python.utils.fcg_utils import load_and_parse_fcg_for_ll_file

class CPGDataset(Dataset):
    # *** 修改 __init__ 方法签名 ***
    def __init__(self,
                 root: str,
                 func_cpg_paths_to_process: List[str],
                 # vocabs: Dict[str, Vocabulary], # 如果不用ID词汇表
                 norm_stats: Dict,
                 w2v_model: Optional[Any],         # <--- Word2Vec模型
                 w2v_embedding_dim: int,           # <--- Word2Vec维度
                 transform=None, pre_transform=None, pre_filter=None):
        print(f"DEBUG CPGDataset __init__: root = {root}")
        # self.vocabs = vocabs
        self.norm_stats = norm_stats
        self.w2v_model = w2v_model
        self.w2v_embedding_dim = w2v_embedding_dim
        self.func_cpg_dirs = func_cpg_paths_to_process
        super().__init__(root, transform, pre_transform, pre_filter)

        _ = self.processed_file_names # 调用一次以触发可能的缓存计算和调试打印
        print(f"  self.processed_dir = {self.processed_dir}")
         # --- 手动检查逻辑 ---
        print(f"\n--- MANUAL CHECK for root '{self.root}' ---")
        expected_fnames_in_prop = self.processed_file_names # 调用 property，获取期望的文件名列表
        
        if not expected_fnames_in_prop:
            print(f"  MANUAL CHECK: self.processed_file_names returned an empty list. Process() will likely run if this is unexpected.")
        else:
            print(f"  MANUAL CHECK: Expecting {len(expected_fnames_in_prop)} processed files.")
            print(f"    Example expected filename from property: '{expected_fnames_in_prop[0]}'")
            
            # 检查 processed_dir 是否实际存在
            if not os.path.isdir(self.processed_dir):
                print(f"  MANUAL CHECK WARNING: Processed directory '{self.processed_dir}' DOES NOT EXIST.")
                print(f"    This will cause process() to run.")
            else:
                print(f"  MANUAL CHECK: Processed directory '{self.processed_dir}' exists.")
                
                # 列出磁盘上实际存在的文件 (只看 .pt)
                try:
                    actual_files_on_disk = {f for f in os.listdir(self.processed_dir) if f.endswith('.pt')}
                    print(f"  MANUAL CHECK: Found {len(actual_files_on_disk)} .pt files in processed_dir.")
                    if actual_files_on_disk:
                        print(f"    Example actual file on disk: '{list(actual_files_on_disk)[0]}'")
                except FileNotFoundError:
                    actual_files_on_disk = set()
                    print(f"  MANUAL CHECK ERROR: Could not listdir on '{self.processed_dir}'. It might have been deleted.")


                # 逐个对比
                missing_count = 0
                for i, expected_fname in enumerate(expected_fnames_in_prop):
                    # expected_fpath = os.path.join(self.processed_dir, expected_fname) # PyG内部会这样做
                    # if not os.path.exists(expected_fpath):
                    if expected_fname not in actual_files_on_disk: # 更直接的比较
                        missing_count += 1
                        if missing_count == 1: # 只打印第一个缺失的，避免刷屏
                            print(f"    MANUAL CHECK - FIRST MISSING FILE:")
                            print(f"      Expected filename (from property): '{expected_fname}' (index {i})")
                            # 尝试重新生成这个缺失的文件名，看看是否与预期一致
                            # 这需要 func_cpg_dirs[i] (如果顺序一致)
                            if i < len(self.func_cpg_dirs):
                                regenerated_for_missing = self._generate_processed_filename(self.func_cpg_dirs[i])
                                print(f"      Regenerated name for func_cpg_dirs[{i}]: '{regenerated_for_missing}'")
                                if expected_fname != regenerated_for_missing:
                                    print(f"      POTENTIAL MISMATCH: Property gave '{expected_fname}', regeneration gave '{regenerated_for_missing}' for the same source dir.")
                            else:
                                print(f"      Cannot regenerate name for index {i}, func_cpg_dirs too short.")


                if missing_count > 0:
                    print(f"  MANUAL CHECK RESULT: Found {missing_count} missing files (expected by property but not on disk, or name mismatch). Process() will be called by PyG.")
                elif len(expected_fnames_in_prop) != len(actual_files_on_disk) and actual_files_on_disk: # 数量不匹配，但磁盘上有文件
                    print(f"  MANUAL CHECK WARNING: File count mismatch! Expected {len(expected_fnames_in_prop)}, found on disk {len(actual_files_on_disk)}. Process() might run.")
                    # 找出哪些是多余的或哪些是缺失的
                    extra_on_disk = actual_files_on_disk - set(expected_fnames_in_prop)
                    missing_from_disk = set(expected_fnames_in_prop) - actual_files_on_disk
                    if extra_on_disk: print(f"    Extra files on disk (first 3): {list(extra_on_disk)[:3]}")
                    if missing_from_disk: print(f"    Files expected by property but missing on disk (first 3): {list(missing_from_disk)[:3]}")

                else:
                    print(f"  MANUAL CHECK RESULT: All {len(expected_fnames_in_prop)} expected files appear to exist and match. Process() should NOT be called if FORCE_REPROCESS is False.")
        print(f"--- END OF MANUAL CHECK for root '{self.root}' ---\n")


    def _generate_processed_filename(self, func_dir_path: str) -> str:
        print(f"DEBUG _generate_processed_filename: Input func_dir_path = '{func_dir_path}'")
        path_parts = func_dir_path.replace('\\', '/').split('/')
        
        problem_id_part, ll_file_id_part, func_name_part = "unknown_problem", "unknown_llfile", "unknown_func" # 默认值
        safe_problem_id, safe_ll_file_id, safe_func_name = problem_id_part, ll_file_id_part, func_name_part # 默认安全名
        
        if len(path_parts) < 3:
            print(f"  WARNING (_generate_processed_filename): Path '{func_dir_path}' is too short. Using hash.")
            safe_func_name = hashlib.md5(func_dir_path.encode()).hexdigest()
        else:
            func_name_part = path_parts[-1]
            ll_file_id_part = path_parts[-2]
            problem_id_part = path_parts[-3]
            print(f"  Parts extracted: problem='{problem_id_part}', llfile='{ll_file_id_part}', func='{func_name_part}'")
            safe_problem_id = "".join(c if c.isalnum() or c in ['_'] else '_' for c in problem_id_part)
            safe_ll_file_id = "".join(c if c.isalnum() or c in ['.', '_', '-'] else '_' for c in ll_file_id_part)
            safe_func_name = "".join(c if c.isalnum() or c in ['_'] else '_' for c in func_name_part)
        
        print(f"  Safe parts: problem='{safe_problem_id}', llfile='{safe_ll_file_id}', func='{safe_func_name}'")
        
        MAX_FILENAME_LEN = 60
        base = f"{safe_problem_id}_{safe_ll_file_id}_{safe_func_name}"
        if len(base) > MAX_FILENAME_LEN - 3: base = base[:MAX_FILENAME_LEN - 3]
        final_name = f"{base}.pt"
        print(f"  DEBUG _generate_processed_filename: Output final_name = '{final_name}'")
        return final_name


    @property
    def raw_file_names(self) -> List[str]:
        if not hasattr(self, 'func_cpg_dirs') or not self.func_cpg_dirs:
             return []
        # PyG 只需要这个列表的长度与 processed_file_names 匹配，内容不重要
        return [f'raw_{i}' for i in range(len(self.func_cpg_dirs))]


    @property
    def processed_file_names(self) -> List[str]:
        # (保持不变)
        # 这个属性会被 PyG Dataset 基类使用来检查 self.processed_dir 下的文件
        if not hasattr(self, '_processed_file_names_cache_actual') or not self._processed_file_names_cache_actual:
            print(f"DEBUG CPGDataset.processed_file_names: Cache miss or empty. Recomputing...")
            if not hasattr(self, 'func_cpg_dirs') or not self.func_cpg_dirs:
                print(f"DEBUG CPGDataset.processed_file_names: self.func_cpg_dirs is not set or empty. Returning empty list.")
                self._processed_file_names_cache_actual = []
                return []
            
            self._processed_file_names_cache_actual = [
                self._generate_processed_filename(func_dir)
                for func_dir in self.func_cpg_dirs
            ]
            if self._processed_file_names_cache_actual:
                print(f"DEBUG CPGDataset.processed_file_names: CACHE COMPUTED. Len={len(self._processed_file_names_cache_actual)}")
                print(f"  First 3: {self._processed_file_names_cache_actual[:3]}")
                print(f"  Last 3: {self._processed_file_names_cache_actual[-3:]}")
            else:
                print(f"DEBUG CPGDataset.processed_file_names: CACHE COMPUTED BUT EMPTY.")
        return self._processed_file_names_cache_actual

    def process(self):
        print(f"--- 开始 CPGDataset.process() ---")
        #print(f"  (FORCE_REPROCESS_CPGDATASET in main.py was {FORCE_REPROCESS_CPGDATASET if 'FORCE_REPROCESS_CPGDATASET' in globals() else 'Unknown'})") # 尝试访问全局变量
        print(f"  Processed files will be saved to: {self.processed_dir}")
         # +++++++++++++++++++++++ 关键调试打印 +++++++++++++++++++++++
        #print(f"DEBUG (CPGDataset.process entry): Value of NUM_ID_FEATURES in this scope = {NUM_ID_FEATURES}")
        #print(f"DEBUG (CPGDataset.process entry): Value of NUM_NUMERIC_FEATURES in this scope = {NUM_NUMERIC_FEATURES}")
        # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir, exist_ok=True)
        ll_file_to_func_dirs: Dict[str, List[str]] = {}
        for func_dir_path in self.func_cpg_dirs:
            # func_dir_path: "D:/.../data/problem_id/solution_file.ll/func_name"
            ll_file_dir = os.path.dirname(func_dir_path) # "D:/.../data/problem_id/solution_file.ll"
            if ll_file_dir not in ll_file_to_func_dirs:
                ll_file_to_func_dirs[ll_file_dir] = []
            ll_file_to_func_dirs[ll_file_dir].append(func_dir_path)
        
        print(f"  将处理 {len(ll_file_to_func_dirs)} 个 .ll 文件目录...")

        # 用于在 self.processed_file_names 中查找正确的索引
        # 构建一个从 func_dir_path 到其在 self.func_cpg_dirs 中原始索引的映射
        func_dir_to_original_idx_map = {path: i for i, path in enumerate(self.func_cpg_dirs)}

        file_idx_counter = 0
        for ll_file_dir_abs_path, func_dirs_in_this_ll_file in ll_file_to_func_dirs.items():
            if file_idx_counter % 50 == 0 or file_idx_counter == len(ll_file_to_func_dirs) -1 :
                print(f"  Processing .ll file ({file_idx_counter+1}/{len(ll_file_to_func_dirs)}): {os.path.basename(ll_file_dir_abs_path)}")
            file_idx_counter += 1

            # 1. 为当前 .ll 文件加载一次 FCG (原始调用对列表)
            # 我们不再需要 fcg_edge_list_tensor 和 fcg_edge_attr_tensor 从这个函数
            _, _, raw_fcg_pairs_for_ll = load_and_parse_fcg_for_ll_file(ll_file_dir_abs_path)
            # raw_fcg_pairs_for_ll 是 List[Tuple[str, str]] or empty list

            # 2. 遍历这个 .ll 文件下的所有函数CPG目录
            for func_dir_path in func_dirs_in_this_ll_file:
                # --- 原有的单个函数CPG处理逻辑 ---
                nodes_csv_path = os.path.join(func_dir_path, "nodes.csv")
                edges_csv_path = os.path.join(func_dir_path, "edges.csv")
                if not (os.path.exists(nodes_csv_path) and os.path.exists(edges_csv_path)):
                    # print(f"    警告: CSV 文件未在 '{func_dir_path}' 中找到，跳过。")
                    continue
                try:
                    node_df = pd.read_csv(nodes_csv_path, keep_default_na=False, na_values=[''])
                    edge_df = pd.read_csv(edges_csv_path)
                    if node_df.empty: continue
                except Exception: continue # 简化错误处理

                unique_node_ids = node_df['id'].tolist()
                node_id_to_int_map = {node_id: i for i, node_id in enumerate(unique_node_ids)}
                num_nodes = len(unique_node_ids)
                
                node_raw_features_list = []
                # ... (特征提取 data_x_ids, data_x_numeric 不变)
                for _, row in node_df.iterrows():
                    feature_vector = extract_features_for_node(row, self.norm_stats, self.w2v_model, self.w2v_embedding_dim)
                     # +++++++++++++++++++++++ 核心调试打印 +++++++++++++++++++++++
                    #print(f"DEBUG (CPGDataset.process): Node {row.get('id','??')}, len(feature_vec_single_node) from extract_features: {len(feature_vector)}")
                # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
                    node_raw_features_list.append(feature_vector)
                data_x: torch.Tensor # 类型提示
                if num_nodes > 0:
                    features_array_np = np.array(node_raw_features_list, dtype=np.float32)
                    
                    # +++++++++++++++++++++ 关键检查 +++++++++++++++++++++
                    # NODE_FEATURE_DIM_TOTAL 应该从 feature_extractor.py 导入
                    if features_array_np.shape[1] != NODE_FEATURE_DIM_TOTAL:
                        print(f"FATAL ERROR for {func_dir_path}: Node feature dimension mismatch in CPGDataset.process.")
                        print(f"  Expected total features: {NODE_FEATURE_DIM_TOTAL}")
                        print(f"  Got from extract_features_for_node (via np.array): {features_array_np.shape[1]}")
                        print(f"  This means extract_features_for_node is returning lists of length {features_array_np.shape[1]} "
                              f"instead of {NODE_FEATURE_DIM_TOTAL}.")
                        print(f"  Please check feature_extractor.py: extract_features_for_node and NODE_FEATURE_DIM_TOTAL constant.")
                        # 你可以选择在这里抛出异常或跳过这个有问题的函数
                        # raise ValueError("Node feature dimension mismatch.")
                        continue # 跳过这个函数
                    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                    data_x = torch.from_numpy(features_array_np)
                else:
                    # 使用导入的或在 __init__ 中计算好的总特征维度
                    data_x = torch.empty((0, NODE_FEATURE_DIM_TOTAL), dtype=torch.float)

                if not edge_df.empty:
                    # ... (CPG edge_index, edge_attr 构建不变)
                    valid_mask = edge_df['src_id'].isin(node_id_to_int_map) & edge_df['dst_id'].isin(node_id_to_int_map)
                    valid_edge_df = edge_df[valid_mask]
                    src = valid_edge_df['src_id'].map(node_id_to_int_map).values
                    dst = valid_edge_df['dst_id'].map(node_id_to_int_map).values
                    edge_index = torch.tensor([src, dst], dtype=torch.long)
                    edge_attr = torch.tensor(valid_edge_df['edge_type'].values, dtype=torch.long)
                else:
                    edge_index = torch.empty((2,0), dtype=torch.long)
                    edge_attr = torch.empty((0), dtype=torch.long)
                # --- 结束原有逻辑 ---

                original_func_name = os.path.basename(func_dir_path)
                
                # 获取用于保存此图的正确预处理文件名
                original_idx = func_dir_to_original_idx_map.get(func_dir_path)
                if original_idx is None:
                    print(f"错误: 无法找到 {func_dir_path} 的原始索引。跳过保存。")
                    continue
                processed_fname_for_this_graph = self.processed_file_names[original_idx]

                data_to_save = Data(
                    x=data_x,
                    edge_index=edge_index, edge_attr=edge_attr,
                    name=processed_fname_for_this_graph.replace(".pt",""),
                    num_nodes=num_nodes,
                    original_func_name=original_func_name,
                    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
                    # VVVVVVVVVVVVVVVVVVVVV   新属性：保存原始FCG调用对   VVVVVVVVVVVVVVVVVVVVVVV
                    # 每个函数的 Data 对象都携带其所属 .ll 文件的完整 FCG（原始调用对列表）
                    # 注意：这会导致数据冗余，每个函数都存一份。但简化了 __getitem__
                    # 或者，可以考虑将FCG信息与 .ll 文件关联，而不是每个函数。
                    # 目前为了逐步修改，先采用冗余方式。
                    # FCG 的边是 (caller_name, callee_name) 字符串元组的列表
                    # 在 __getitem__ 中，我们将根据一个文件内的所有函数的 original_func_name
                    # 和这个 raw_fcg_pairs_for_ll 来构建实际的 fcg_edge_index
                    raw_fcg_pairs = raw_fcg_pairs_for_ll # List[Tuple[str, str]]
                    # ^^^^^^^^^^^^^^^^^^^^^^   新属性：保存原始FCG调用对   ^^^^^^^^^^^^^^^^^^^^^^^^
                    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
                )
                if self.pre_filter is not None and not self.pre_filter(data_to_save):
                    # print(f"    图 {processed_fname_for_this_graph} 被 pre_filter 跳过。")
                    continue
                if self.pre_transform is not None:
                    try:
                        data_to_save = self.pre_transform(data_to_save)
                    except Exception as e:
                        print(f"    警告: pre_transform 应用到图 {processed_fname_for_this_graph} 时出错: {e}")
                        continue # 或者使用转换前的 data_to_save

                # *** 在这里定义 save_path ***
                save_path = os.path.join(self.processed_dir, processed_fname_for_this_graph)
                
                try:
                    torch.save(data_to_save, save_path)
                except Exception as e:
                    print(f"    错误: 保存图到 '{save_path}' 时失败: {e}")
            
        print(f"--- CPGDataset.process() 完成 ---")

    def len(self) -> int:
        return len(self.processed_file_names)

    def get(self, idx: int) -> Data:
        if not (0 <= idx < len(self.processed_file_names)):
            raise IndexError(f"Index {idx} out of bounds for dataset with length {len(self.processed_file_names)}")

        processed_fname = self.processed_file_names[idx]
        file_path = os.path.join(self.processed_dir, processed_fname)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Processed file not found for idx {idx}: {file_path}")

        # print(f"--- DEBUG: Entering get(idx={idx}) for file: {file_path} ---")
        try:
            # *** 修改：直接使用 weights_only=False ***
            # print(f"--- DEBUG: Attempting torch.load with weights_only=False for {processed_fname} ---")
            # 警告：这会降低安全性，但鉴于 safe_globals 方案仍然遇到 Ellipsis 的问题，
            # 且数据来源是您自己，这是目前最可行的方案。
            # 如果您的 PyTorch 版本低于 2.6，可能不需要显式设置 weights_only=False，
            # 因为它可能是默认行为，但明确设置可以确保跨版本的一致性。
            # 对于 PyTorch 2.6+，必须显式设置。
            data = torch.load(file_path, weights_only=False) # <--- 核心修改
            # print(f"--- DEBUG: Load with weights_only=False succeeded for {processed_fname} ---")
            return data
        except ImportError as e:
             # torch.load 有时会因为找不到类定义而抛出 ImportError (如果保存了自定义类实例)
             print(f"  ERROR: Failed to load {processed_fname} due to ImportError: {e}")
             print("  This might happen if a class definition (e.g., torch_geometric.data.Data or its components) changed or is unavailable.")
             raise e
        except Exception as e:
            # 捕获其他可能的加载错误
            print(f"--- DEBUG: Load FAILED for {processed_fname} (idx {idx}): {e} ---")
            raise RuntimeError(f"Failed to load data for idx {idx} from {file_path}") from e