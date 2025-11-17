# python/pair_data_loader.py
import os
import json
import torch
from torch.utils.data import Dataset as TorchDataset
from torch_geometric.data import Data, Batch # Batch 是核心
from typing import List, Tuple, Dict, Any, Optional,Callable
import glob
import random

try:
    from feature_extractor import NODE_FEATURE_DIM_TOTAL
except ImportError:
    print("警告: 无法从 feature_extractor 导入 NODE_FEATURE_DIM_TOTAL。使用占位符值。")
    NODE_FEATURE_DIM_TOTAL = 194 # (3*64 + 2) # 设置一个基于你配置的后备值

# create_fully_defined_empty_batch 和 _ensure_data_attributes 保持不变 (来自 v9_torchdl 的正确版本)
def create_fully_defined_empty_batch() -> Batch:
    """Creates a Batch object representing zero graphs, with all expected attributes."""
    b = Batch()
    b._num_graphs = 0 
    b.num_graphs = 0   
    b.num_nodes = 0
    b.batch = torch.empty(0, dtype=torch.long)
    b.ptr = torch.tensor([0], dtype=torch.long)
    b.x = torch.empty((0, NODE_FEATURE_DIM_TOTAL), dtype=torch.float) # 使用 x
    b.edge_index = torch.empty((2, 0), dtype=torch.long)
    b.edge_attr = torch.empty((0), dtype=torch.long)
    b.name = [] 
    if hasattr(Data(), 'original_func_name'): b.original_func_name = []
    if hasattr(Data(), 'raw_fcg_pairs'): b.raw_fcg_pairs = []
    return b

class FileClonePairDataset(TorchDataset):
    def __init__(self,
                 file_pairs_with_labels: List[Tuple[str, str, int]],
                 processed_func_pt_dir: str,
                 ll_dir_to_func_pt_basenames_map: Dict[str, List[str]],
                 #fcg_loader_func: Callable[[str, List[str]], Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
                 #data_dir_root: str  # 用于构建FCG CSV文件的绝对路径
                 ):
        self.file_pairs = file_pairs_with_labels
        self.processed_func_pt_dir = processed_func_pt_dir
        self.map_ll_to_funcs = ll_dir_to_func_pt_basenames_map
        #self.fcg_loader_func = fcg_loader_func
       # self.data_dir_root = data_dir_root

    def __len__(self) -> int: return len(self.file_pairs)

    def _ensure_data_attributes(self, data_obj: Data) -> Data:
        if not hasattr(data_obj, 'num_nodes') or data_obj.num_nodes is None:
            data_obj.num_nodes = data_obj.x.size(0) if hasattr(data_obj, 'x') and data_obj.x is not None else 0
        if not hasattr(data_obj, 'x'):
            data_obj.x = torch.empty((data_obj.num_nodes, NODE_FEATURE_DIM_TOTAL), dtype=torch.float)
        if not hasattr(data_obj, 'edge_index'): data_obj.edge_index = torch.empty((2, 0), dtype=torch.long)
        if not hasattr(data_obj, 'edge_attr'): data_obj.edge_attr = torch.empty((0), dtype=torch.long)
        if not hasattr(data_obj, 'name'): data_obj.name = getattr(data_obj, 'name', "") 
        return data_obj

    def _build_fcg_from_raw_pairs(
        self,
        func_names_in_current_file_order: List[str], # 当前文件实际加载的函数，按其在batch中的顺序
        raw_fcg_pairs: List[Tuple[str, str]]         # 从第一个函数Data对象中获取的FCG原始调用对
    ) -> Optional[torch.Tensor]: # 返回 fcg_edge_index (fcg_edge_attr 暂时为 None)
        if not func_names_in_current_file_order or not raw_fcg_pairs:
            return torch.empty((2, 0), dtype=torch.long) # 返回空的edge_index

        func_name_to_local_id = {name: i for i, name in enumerate(func_names_in_current_file_order)}
        
        src_nodes, dst_nodes = [], []
        for caller_name, callee_name in raw_fcg_pairs:
            if caller_name in func_name_to_local_id and callee_name in func_name_to_local_id:
                src_nodes.append(func_name_to_local_id[caller_name])
                dst_nodes.append(func_name_to_local_id[callee_name])
        
        if not src_nodes:
            return torch.empty((2, 0), dtype=torch.long)
            
        return torch.tensor([src_nodes, dst_nodes], dtype=torch.long)

    def _load_and_batch_functions_for_ll_dir(self, ll_dir_relative_path: str) \
            -> Tuple[Batch, Optional[torch.Tensor], Optional[torch.Tensor]]:
        func_pt_basenames = self.map_ll_to_funcs.get(ll_dir_relative_path, [])
        list_of_data_objects = []
        func_names_in_order_for_fcg = []
        
        # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # VVVVVVVVVVVVVVVVVVVVV   获取 FCG 原始数据   VVVVVVVVVVVVVVVVVVVVVVVVV
        raw_fcg_pairs_for_this_ll: List[Tuple[str,str]] = [] # 初始化为空列表
        # ^^^^^^^^^^^^^^^^^^^^^^^   获取 FCG 原始数据   ^^^^^^^^^^^^^^^^^^^^^^^^^
        # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

        for i, pt_basename in enumerate(func_pt_basenames):
            full_pt_path = os.path.join(self.processed_func_pt_dir, pt_basename)
            try:
                data_obj: Data = torch.load(full_pt_path, weights_only=False)
                if isinstance(data_obj, Data):
                    data_obj = self._ensure_data_attributes(data_obj)
                    list_of_data_objects.append(data_obj)
                    
                    if hasattr(data_obj, 'original_func_name') and data_obj.original_func_name:
                        func_names_in_order_for_fcg.append(data_obj.original_func_name)
                    else: # Fallback,不推荐
                        func_names_in_order_for_fcg.append(pt_basename.split('_')[-1].replace(".pt",""))
                    
                    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
                    # VVVVVVVVVVVVVVVVVVVVV   获取 FCG 原始数据   VVVVVVVVVVVVVVVVVVVVVVVVV
                    # 假设 raw_fcg_pairs 存储在每个 Data 对象中，并且对于同一 .ll 文件的所有函数，它们是相同的。
                    # 我们只需要从第一个成功加载的函数 Data 对象中获取一次。
                    if i == 0 and hasattr(data_obj, 'raw_fcg_pairs'):
                        if isinstance(data_obj.raw_fcg_pairs, list): # 做个简单类型检查
                             raw_fcg_pairs_for_this_ll = data_obj.raw_fcg_pairs
                        # else: print(f"Warning: 'raw_fcg_pairs' in {pt_basename} is not a list.")
                    # ^^^^^^^^^^^^^^^^^^^^^^^   获取 FCG 原始数据   ^^^^^^^^^^^^^^^^^^^^^^^^^
                    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

            except FileNotFoundError: pass
            except Exception as e: print(f"警告 (PairDataset): 加载 '{full_pt_path}' 出错: {e}")

        func_cpg_batch = create_fully_defined_empty_batch()
        if list_of_data_objects:
            func_cpg_batch = Batch.from_data_list(list_of_data_objects)

        # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # VVVVVVVVVVVVVVVVVVVVV   构建 FCG edge_index   VVVVVVVVVVVVVVVVVVVVVVVVVV
        fcg_edge_index = self._build_fcg_from_raw_pairs(func_names_in_order_for_fcg, raw_fcg_pairs_for_this_ll)
        fcg_edge_attr = None # 我们假设不使用 FCG 边属性
        # ^^^^^^^^^^^^^^^^^^^^^^^   构建 FCG edge_index   ^^^^^^^^^^^^^^^^^^^^^^^^^
        # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        
        return func_cpg_batch, fcg_edge_index, fcg_edge_attr

    def __getitem__(self, idx: int) \
            -> Tuple[Batch, Optional[torch.Tensor], Optional[torch.Tensor], # For File A
                     Batch, Optional[torch.Tensor], Optional[torch.Tensor], # For File B
                     torch.Tensor]: # Label
        ll_dir_A_rel, ll_dir_B_rel, label_val = self.file_pairs[idx]

        batch_data_A, fcg_edge_index_A, fcg_edge_attr_A = \
            self._load_and_batch_functions_for_ll_dir(ll_dir_A_rel)

        batch_data_B, fcg_edge_index_B, fcg_edge_attr_B = \
            self._load_and_batch_functions_for_ll_dir(ll_dir_B_rel)

        label_tensor = torch.tensor([[label_val]], dtype=torch.float)

        return (batch_data_A, fcg_edge_index_A, fcg_edge_attr_A,
                batch_data_B, fcg_edge_index_B, fcg_edge_attr_B,
                label_tensor)

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# VVVVVVVVVVVVVVVVVVVV   主要修改点   VVVVVVVVVVVVVVVVVVVVVVVVVVVV
def clone_pair_collate_fn(batch_list: List[Tuple[Batch, Optional[torch.Tensor], Optional[torch.Tensor],
                                                 Batch, Optional[torch.Tensor], Optional[torch.Tensor],
                                                 torch.Tensor]]) -> \
        Tuple[Batch, torch.Tensor, List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], # Mega A, Indicator A, FCG_A_idx_list, FCG_A_attr_list
              Batch, torch.Tensor, List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], # Mega B, Indicator B, FCG_B_idx_list, FCG_B_attr_list
              torch.Tensor]: # Labels
# ^^^^^^^^^^^^^^^^^^^^   主要修改点   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    list_of_batch_A_single_file = [item[0] for item in batch_list]
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # VVVVVVVVVVVVVVVVVVVV   主要修改点   VVVVVVVVVVVVVVVVVVVVVVVVVVVV
    list_of_fcg_edge_index_A = [item[1] for item in batch_list] # 这已经是列表了
    list_of_fcg_edge_attr_A  = [item[2] for item in batch_list]  # 这已经是列表了
    # ^^^^^^^^^^^^^^^^^^^^   主要修改点   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

    list_of_batch_B_single_file = [item[3] for item in batch_list]
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # VVVVVVVVVVVVVVVVVVVV   主要修改点   VVVVVVVVVVVVVVVVVVVVVVVVVVVV
    list_of_fcg_edge_index_B = [item[4] for item in batch_list]
    list_of_fcg_edge_attr_B  = [item[5] for item in batch_list]
    # ^^^^^^^^^^^^^^^^^^^^   主要修改点   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    list_of_labels = [item[6] for item in batch_list]

    # --- 处理文件 A ---
    all_data_A_funcs: List[Data] = []
    func_to_file_A_map_list: List[int] = [] # 映射每个函数到其在 collate batch 中的文件索引

    for file_idx_in_collate_batch, functions_in_one_file_A_batch in enumerate(list_of_batch_A_single_file):
        # functions_in_one_file_A_batch 是一个 Batch 对象，包含一个文件的所有函数CPG
        if functions_in_one_file_A_batch.num_graphs > 0: # num_graphs 是这个文件中的函数数量
            all_data_A_funcs.extend(functions_in_one_file_A_batch.to_data_list())
            func_to_file_A_map_list.extend([file_idx_in_collate_batch] * functions_in_one_file_A_batch.num_graphs)

    mega_batch_A = create_fully_defined_empty_batch()
    if all_data_A_funcs:
        mega_batch_A = Batch.from_data_list(all_data_A_funcs)
    file_indicator_A = torch.tensor(func_to_file_A_map_list, dtype=torch.long)

    # --- 处理文件 B (类似) ---
    all_data_B_funcs: List[Data] = []
    func_to_file_B_map_list: List[int] = []
    for file_idx_in_collate_batch, functions_in_one_file_B_batch in enumerate(list_of_batch_B_single_file):
        if functions_in_one_file_B_batch.num_graphs > 0:
            all_data_B_funcs.extend(functions_in_one_file_B_batch.to_data_list())
            func_to_file_B_map_list.extend([file_idx_in_collate_batch] * functions_in_one_file_B_batch.num_graphs)

    mega_batch_B = create_fully_defined_empty_batch()
    if all_data_B_funcs:
        mega_batch_B = Batch.from_data_list(all_data_B_funcs)
    file_indicator_B = torch.tensor(func_to_file_B_map_list, dtype=torch.long)

    batched_labels = torch.cat(list_of_labels, dim=0) if list_of_labels and all(l is not None for l in list_of_labels) else torch.empty((0,1), dtype=torch.float)
    
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # VVVVVVVVVVVVVVVVVVVV   主要修改点   VVVVVVVVVVVVVVVVVVVVVVVVVVVV
    # list_of_fcg_edge_index_A 等已经是我们需要的格式 (每个元素对应一个文件)
    return (mega_batch_A, file_indicator_A, list_of_fcg_edge_index_A, list_of_fcg_edge_attr_A,
            mega_batch_B, file_indicator_B, list_of_fcg_edge_index_B, list_of_fcg_edge_attr_B,
            batched_labels)
    # ^^^^^^^^^^^^^^^^^^^^   主要修改点   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

if __name__ == '__main__':
    print("--- 测试 pair_data_loader.py (修复标签形状并使用 torch.utils.data.DataLoader) ---")
    MOCK_PROCESSED_PT_DIR = "temp_mock_processed_pts_for_pair_loader_v10_label_fix" 
    os.makedirs(MOCK_PROCESSED_PT_DIR, exist_ok=True)

    mock_map = {
        "p1/fA.ll": ["p1_fA_main.pt", "p1_fA_f1.pt"], 
        "p1/fB.ll": ["p1_fB_main.pt"],              
        "p2/fC.ll": ["p2_fC_main.pt", "p2_fC_f1.pt", "p2_fC_f2.pt"], 
        "p2/fD.ll": []                             
    }
    for ll_dir, pt_basenames in mock_map.items():
        for pt_basename in pt_basenames:
            num_nodes_for_func = random.randint(1, 2)
            data = Data(
                
                edge_index=torch.empty((2, 0), dtype=torch.long), 
                edge_attr=torch.empty((0), dtype=torch.long),      
                name=pt_basename.replace(".pt", ""),
                num_nodes=num_nodes_for_func 
            )
            torch.save(data, os.path.join(MOCK_PROCESSED_PT_DIR, pt_basename))
    print(f"已创建模拟的 .pt 文件于: {MOCK_PROCESSED_PT_DIR}")

    mock_file_pairs = [
        ("p1/fA.ll", "p1/fB.ll", 1), 
        ("p2/fC.ll", "p2/fD.ll", 0)  
    ]
    
    try:
        print("\n实例化 FileClonePairDataset...")
        pair_dataset = FileClonePairDataset(mock_file_pairs, MOCK_PROCESSED_PT_DIR, mock_map)
        print(f"FileClonePDS 创建成功，大小: {len(pair_dataset)}")

        item0_A, item0_B, item0_label = pair_dataset[0] 
        print(f"\nDS[0] - File A: num_graphs={item0_A.num_graphs}, num_nodes={item0_A.num_nodes}, batch_is_empty_tensor={item0_A.batch.numel()==0}, ptr={item0_A.ptr}")
        assert item0_A.num_graphs == 2
        print(f"DS[0] - File B: num_graphs={item0_B.num_graphs}, num_nodes={item0_B.num_nodes}, batch_is_empty_tensor={item0_B.batch.numel()==0}, ptr={item0_B.ptr}")
        assert item0_B.num_graphs == 1
        print(f"DS[0] - Label: {item0_label}, shape: {item0_label.shape}") # 打印形状
        assert item0_label.shape == (1,1) # 检查形状
        assert item0_label.item() == 1


        item1_A, item1_B, item1_label = pair_dataset[1] 
        print(f"\nDS[1] - File A: num_graphs={item1_A.num_graphs}, num_nodes={item1_A.num_nodes}, batch_is_empty_tensor={item1_A.batch.numel()==0}, ptr={item1_A.ptr}")
        assert item1_A.num_graphs == 3
        print(f"DS[1] - File B (empty): num_graphs={item1_B.num_graphs}, num_nodes={item1_B.num_nodes}, batch_is_empty_tensor={item1_B.batch.numel()==0}, ptr={item1_B.ptr}")
        assert item1_B.num_graphs == 0
        assert item1_B.num_nodes == 0
        assert item1_B.batch.numel() == 0
        assert item1_B.ptr.tolist() == [0]
        assert item1_B.name == []
        print(f"DS[1] - Label: {item1_label}, shape: {item1_label.shape}") # 打印形状
        assert item1_label.shape == (1,1) # 检查形状
        assert item1_label.item() == 0


        print("\n创建 torch.utils.data.DataLoader with clone_pair_collate_fn...")
        from torch.utils.data import DataLoader as TorchDataLoader 
        
        pair_loader = TorchDataLoader( 
            pair_dataset,
            batch_size=2, 
            shuffle=False,
            collate_fn=clone_pair_collate_fn 
        )

        if len(pair_loader) > 0:
            print(f"DataLoader 创建成功，将产生 {len(pair_loader)} 个批次。")
            batch_output_tuple = next(iter(pair_loader))

            print(f"\n--- DataLoader Batch Output (Tuple of 5 items from clone_pair_collate_fn) ---")
            assert isinstance(batch_output_tuple, tuple) and len(batch_output_tuple) == 5

            mega_batch_A, file_indicator_A, mega_batch_B, file_indicator_B, labels_batch = batch_output_tuple

            print(f"\n  Mega Batch A (2+3=5 funcs): num_graphs={mega_batch_A.num_graphs}, num_nodes={mega_batch_A.num_nodes}, ptr={mega_batch_A.ptr}")
            assert mega_batch_A.num_graphs == 5
            
            print(f"  File Indicator A: {file_indicator_A}") 
            assert file_indicator_A.tolist() == [0,0, 1,1,1]

            print(f"\n  Mega Batch B (1+0=1 func): num_graphs={mega_batch_B.num_graphs}, num_nodes={mega_batch_B.num_nodes}, ptr={mega_batch_B.ptr}")
            assert mega_batch_B.num_graphs == 1 
            
            print(f"  File Indicator B: {file_indicator_B}") 
            assert file_indicator_B.tolist() == [0]

            print(f"  Labels Batch: {labels_batch}, shape: {labels_batch.shape}") # 打印形状
            assert labels_batch.shape == (2,1) # 现在这里应该通过了
            assert labels_batch[0,0].item() == 1 and labels_batch[1,0].item() == 0 # 访问二维张量

            print("\n  批次数据结构和内容符合预期。")
        else:
            print("DataLoader 为空。")

    except Exception as e:
        print(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        import shutil
        if os.path.exists(MOCK_PROCESSED_PT_DIR):
            shutil.rmtree(MOCK_PROCESSED_PT_DIR)
        print("\n--- pair_data_loader.py 测试结束 (模拟文件已清理) ---")