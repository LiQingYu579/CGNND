# python/utils/data_splitter.py
import os
import random
import glob
from typing import List, Dict, Tuple, Optional

# get_func_cpg_paths_from_problem_ll_file_dirs 函数保持不变 (如之前版本)
def get_func_cpg_paths_from_problem_ll_file_dirs(
    problem_ll_file_dirs: List[str]
) -> List[str]:
    func_paths = []
    for ll_file_dir_path in problem_ll_file_dirs:
        if not os.path.isdir(ll_file_dir_path):
            # print(f"警告 (get_func_cpg_paths): '{ll_file_dir_path}' 不是一个有效目录，已跳过。")
            continue
        func_dirs_in_file = [
            d for d in glob.glob(os.path.join(ll_file_dir_path, '*'))
            if os.path.isdir(d)
        ]
        func_dirs_in_file = [
            d for d in func_dirs_in_file
            if os.path.basename(d) != "function_call_edges.csv"
        ]
        func_paths.extend(func_dirs_in_file)
    return func_paths


def split_dataset_by_problem_folders(
        data_dir: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15, # test_ratio is 1.0 - train_ratio - val_ratio
        seed: int = 42,
        problem_folder_names_to_use: Optional[List[str]] = None,
        sample_ll_files_per_problem: Optional[int] = None
    ) -> Tuple[List[str], List[str], List[str], Dict[str, List[str]]]: # 返回划分后的问题文件夹名称字典
    """
    根据 data/ 下的问题文件夹 (例如 "1", "2", ..., "15") 将数据集划分为训练、验证和测试集。
    返回每个集合的 *函数CPG目录路径* 列表，以及一个包含各集合问题文件夹名称的字典。
    """
    print(f"步骤 1.1: 开始数据集划分 (基于 '{data_dir}' 下的问题文件夹)...")

    excluded_dir_patterns = ["vocabs*","embeddings*","runs","logs*","saved_*","mappings","pairs","vocabs", "processed", "processed_*", "*.json","test_processed_set_output","train_processed_set_output","val_processed_set_output"]
    potential_problem_folder_paths = []
    for entry_path_str in glob.glob(os.path.join(data_dir, '*')):
        entry_basename = os.path.basename(entry_path_str)
        is_excluded = any(glob.fnmatch.fnmatch(entry_basename, pattern) for pattern in excluded_dir_patterns)
        if os.path.isdir(entry_path_str) and not is_excluded:
            potential_problem_folder_paths.append(entry_path_str)

    if not potential_problem_folder_paths:
        raise ValueError(f"在 '{data_dir}' 中未找到任何有效的问题子目录。")

    if problem_folder_names_to_use:
        target_problem_folder_paths = [
            p for p in potential_problem_folder_paths
            if os.path.basename(p) in problem_folder_names_to_use
        ]
        if not target_problem_folder_paths:
             raise ValueError(f"指定的问题文件夹 {problem_folder_names_to_use} 未在有效的问题文件夹中找到。")
        print(f"将使用指定的问题文件夹子集进行划分: {[os.path.basename(p) for p in target_problem_folder_paths]}")
    else:
        target_problem_folder_paths = potential_problem_folder_paths

    if not target_problem_folder_paths:
        raise ValueError("目标问题文件夹列表为空，无法进行划分。")

    print(f"用于划分的问题文件夹 ({len(target_problem_folder_paths)}个): "
          f"{sorted([os.path.basename(p) for p in target_problem_folder_paths])[:15]}" # 排序后打印示例
          f"{'...' if len(target_problem_folder_paths) > 15 else ''}")

    random.seed(seed)
    random.shuffle(target_problem_folder_paths) # 打乱的是路径列表

    # --- 划分问题文件夹路径列表 ---
    num_total_problems = len(target_problem_folder_paths)
    num_train = int(num_total_problems * train_ratio)
    num_val = int(num_total_problems * val_ratio)

    # 确保 val 和 test 集合至少有一个元素（如果总数允许）
    if num_total_problems > num_train and val_ratio > 0 and num_val == 0:
        num_val = 1 if num_total_problems - num_train >= 1 else 0

    # 计算测试集的目标数量
    test_ratio_calc = 1.0 - train_ratio - val_ratio
    if test_ratio_calc < 0: test_ratio_calc = 0 # 防止负数

    # 实际分配给测试集的问题数
    num_test_actual = num_total_problems - num_train - num_val
    
    # 如果期望有测试集 (test_ratio_calc > 0) 但实际分配为0或负数，尝试调整
    if test_ratio_calc > 0 and num_test_actual <= 0:
        if num_val > 1 and (num_total_problems - num_train - (num_val - 1)) >=1 : # 从验证集匀一个
            num_val -= 1
        elif num_train > 1 and (num_total_problems - (num_train - 1) - num_val) >=1 : # 从训练集匀一个
            num_train -= 1
        num_test_actual = num_total_problems - num_train - num_val


    # 再次检查，确保训练集、验证集、测试集总数不超过总问题数
    # 并确保训练集不会因为调整而变成负数
    if num_train + num_val + max(0, num_test_actual) > num_total_problems:
        num_train = num_total_problems - num_val - max(0, num_test_actual)
    if num_train < 0: num_train = 0


    train_p_folder_paths = target_problem_folder_paths[:num_train]
    val_p_folder_paths = target_problem_folder_paths[num_train : num_train + num_val]
    test_p_folder_paths = target_problem_folder_paths[num_train + num_val:] # 剩余的都给测试集

    # 记录每个集合实际包含的问题文件夹名称（用于调试和确认）
    split_info = {
        "train_problem_names": sorted([os.path.basename(p) for p in train_p_folder_paths]),
        "val_problem_names": sorted([os.path.basename(p) for p in val_p_folder_paths]),
        "test_problem_names": sorted([os.path.basename(p) for p in test_p_folder_paths])
    }
    print(f"划分后的问题文件夹数量: Train={len(train_p_folder_paths)}, Val={len(val_p_folder_paths)}, Test={len(test_p_folder_paths)}")
    print(f"  Train Problem Folders: {split_info['train_problem_names']}")
    print(f"  Val Problem Folders: {split_info['val_problem_names']}")
    print(f"  Test Problem Folders: {split_info['test_problem_names']}")


    # --- 从划分好的问题文件夹中收集 .ll 文件目录并提取函数CPG路径 ---
    def collect_ll_and_then_func_paths(list_of_problem_folder_paths: List[str],
                                       sampling_per_problem: Optional[int]) -> List[str]:
        all_selected_ll_file_dirs_for_set = []
        for problem_folder_path in list_of_problem_folder_paths:
            # 查找该问题文件夹下的所有子目录（假设这些是 .ll 文件处理后的目录）
            ll_dirs_in_this_problem = [
                d for d in glob.glob(os.path.join(problem_folder_path, '*'))
                if os.path.isdir(d) # 确保是目录
            ]
            # (可选) 如果您的 .ll 文件目录名有特定模式，例如以 ".ll" 结尾的目录名
            # ll_dirs_in_this_problem = [d for d in ll_dirs_in_this_problem if os.path.basename(d).endswith(".ll")]

            if sampling_per_problem is not None and len(ll_dirs_in_this_problem) > sampling_per_problem:
                ll_dirs_in_this_problem = random.sample(ll_dirs_in_this_problem, sampling_per_problem)
            all_selected_ll_file_dirs_for_set.extend(ll_dirs_in_this_problem)
        
        return get_func_cpg_paths_from_problem_ll_file_dirs(all_selected_ll_file_dirs_for_set)

    train_func_paths = collect_ll_and_then_func_paths(train_p_folder_paths, sample_ll_files_per_problem)
    val_func_paths = collect_ll_and_then_func_paths(val_p_folder_paths, sample_ll_files_per_problem)
    test_func_paths = collect_ll_and_then_func_paths(test_p_folder_paths, sample_ll_files_per_problem)
    
    print("数据集划分（基于 data/ 下的问题文件夹）完成。")
    # 返回划分后的函数路径列表和划分信息字典
    return train_func_paths, val_func_paths, test_func_paths, split_info

if __name__ == '__main__':
    # ... (之前的测试代码，可以保持或修改以适应新的返回值) ...
    # 例如：
    try:
        TEST_DATA_DIR = "temp_splitter_test_data" # ... (创建模拟目录结构的代码) ...
        os.makedirs(os.path.join(TEST_DATA_DIR, "1", "1.ll", "main"), exist_ok=True)
        os.makedirs(os.path.join(TEST_DATA_DIR, "1", "2.ll", "main"), exist_ok=True)
        os.makedirs(os.path.join(TEST_DATA_DIR, "2", "101.ll", "main"), exist_ok=True)
        os.makedirs(os.path.join(TEST_DATA_DIR, "3", "201.ll", "main"), exist_ok=True)
        os.makedirs(os.path.join(TEST_DATA_DIR, "4", "301.ll", "main"), exist_ok=True)
        os.makedirs(os.path.join(TEST_DATA_DIR, "5", "401.ll", "main"), exist_ok=True)
        # 创建一些空文件让glob能找到目录下的 "函数"
        open(os.path.join(TEST_DATA_DIR, "1", "1.ll", "main", "nodes.csv"), "w").close()
        open(os.path.join(TEST_DATA_DIR, "1", "2.ll", "main", "nodes.csv"), "w").close()
        open(os.path.join(TEST_DATA_DIR, "2", "101.ll", "main", "nodes.csv"), "w").close()
        open(os.path.join(TEST_DATA_DIR, "3", "201.ll", "main", "nodes.csv"), "w").close()
        open(os.path.join(TEST_DATA_DIR, "4", "301.ll", "main", "nodes.csv"), "w").close()
        open(os.path.join(TEST_DATA_DIR, "5", "401.ll", "main", "nodes.csv"), "w").close()


        tr_fp, v_fp, te_fp, s_info = split_dataset_by_problem_folders(
            data_dir=TEST_DATA_DIR,
            train_ratio=0.6, # 5个问题 -> 3个训练
            val_ratio=0.2,   # 5个问题 -> 1个验证
                             # 剩余 1个测试
            problem_folder_names_to_use=None,
            sample_ll_files_per_problem=None
        )
        print("\n--- Test Split Info ---")
        print(f"Train Problem Names: {s_info['train_problem_names']}")
        print(f"Val Problem Names: {s_info['val_problem_names']}")
        print(f"Test Problem Names: {s_info['test_problem_names']}")

        print(f"\nTrain function paths ({len(tr_fp)}):")
        # ... (打印路径) ...
    except ValueError as e:
        print(f"测试中发生错误: {e}")
    finally:
        import shutil
        if os.path.exists(TEST_DATA_DIR):
            shutil.rmtree(TEST_DATA_DIR)