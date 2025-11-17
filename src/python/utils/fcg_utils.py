# main.py 或 utils/fcg_utils.py
import pandas as pd
import torch
import os
from typing import List, Tuple, Optional, Dict

# FCG_EDGE_LABEL_TO_INT: Dict[str, int] = {"call": 0} # 如果要用RGCN for FCG
# 由于我们假设 FileLevelGNN 使用 GCN/GAT，这个映射和 fcg_edge_attr 不是必需的

def load_and_parse_fcg_for_ll_file(
    ll_file_dir_abs_path: str, # path to the directory like "data/problem_id/solution_file.ll/"
    # 我们不再需要 func_names_in_order 参数，因为我们现在是为整个.ll文件解析一次FCG
    # 函数名到ID的映射将在使用时（FileLevelGNN）根据实际的函数嵌入顺序动态创建
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[List[Tuple[str, str]]]]:# 返回 (edge_index, None)
    """
    为给定的 .ll 文件目录加载其函数调用图 (FCG)。
    func_names_in_order 中的函数名应与 FCG CSV 中的名称匹配。
    """
    fcg_csv_path = os.path.join(ll_file_dir_abs_path, "function_call_edges.csv")
    default_raw_pairs = [] # 返回空列表代替None，简化后续处理
    default_edge_attr = None # 如果有边类型，也应该返回相应类型的空Tensor


    if not os.path.exists(fcg_csv_path):
        # print(f"FCG CSV not found for {ll_file_dir_abs_path}")
        return None, None, default_raw_pairs # 修改返回值

    try:
        fcg_df = pd.read_csv(fcg_csv_path)
        if fcg_df.empty:
            return None, None, default_raw_pairs # 修改返回值
    except Exception as e:
        print(f"读取FCG CSV '{fcg_csv_path}' 时出错: {e}")
        return None, None, default_raw_pairs # 修改返回值

    raw_fcg_pairs_list: List[Tuple[str, str]] = []
    # fcg_edge_attrs_list = [] # 如果要处理 edge_label

    for _, row in fcg_df.iterrows():
        caller_name = str(row.get("caller_func_name", "")).strip()
        callee_name = str(row.get("callee_func_name", "")).strip()

        if caller_name and callee_name: # 确保两者都非空
            raw_fcg_pairs_list.append((caller_name, callee_name))
            # if 'edge_label' in row:
            #     # Process edge_label and add to fcg_edge_attrs_list
            #     pass

    # fcg_edge_attr_tensor: Optional[torch.Tensor] = None
    # if fcg_edge_attrs_list:
    #    fcg_edge_attr_tensor = torch.tensor(fcg_edge_attrs_list, dtype=torch.long)

    # 我们不再在此函数中将函数名映射到整数ID并创建edge_index
    # 因为在CPGDataset.process阶段，我们可能不知道一个.ll文件最终会有哪些函数被成功处理并保留
    # 这个映射将在模型训练时，在FileLevelGNN中根据实际传入的函数嵌入及其顺序动态完成
    # 所以这里我们只返回原始的 (caller_name, callee_name) 对列表
    return None, None, raw_fcg_pairs_list # fcg_edge_list_tensor 和 fcg_edge_attr_tensor 暂时为None
                                          # 主要返回 raw_fcg_pairs_list