# python/utils/pair_generator.py
import os
import random
import glob
import itertools
from typing import List, Tuple, Dict, Set,Optional,Union

def get_ll_file_dirs_for_problem(data_dir: str, problem_folder_name: str) -> List[str]:
    """
    获取指定问题文件夹下的所有 .ll 文件处理后的目录的相对路径列表。
    例如，对于 problem_folder_name="1", data_dir="data",
    它会查找 "data/1/" 下的 "1.ll", "2.ll" 等目录，
    并返回 ["1/1.ll", "1/2.ll", ...]。
    """
    problem_path = os.path.join(data_dir, problem_folder_name)
    if not os.path.isdir(problem_path):
        print(f"警告 (get_ll_file_dirs): 问题目录 '{problem_path}' 不存在。")
        return []

    ll_file_dirs = []
    # 查找问题目录下的所有子目录 (这些应该是 .ll 文件对应的目录)
    potential_ll_dirs = [d for d in glob.glob(os.path.join(problem_path, '*')) if os.path.isdir(d)]
    for d_path in potential_ll_dirs:
        # 将绝对路径转换为相对于 data_dir 的路径
        relative_path = os.path.relpath(d_path, data_dir)
        # 替换 Windows 路径分隔符为 POSIX 风格，以保持一致性
        ll_file_dirs.append(relative_path.replace('\\', '/'))
    return ll_file_dirs


def generate_file_pairs_for_set(
    set_problem_folder_names: List[str],
    data_dir: str,
    max_pos_pairs_per_problem: Optional[int] = None,
    num_neg_pairs_target: Optional[Union[int, float]] = None, # 接收 int 或 float
    seed: int = 42
) -> List[Tuple[str, str, int]]:
    if not set_problem_folder_names: return []
    random.seed(seed)
    all_pairs: List[Tuple[str, str, int]] = []
    problem_to_ll_dirs: Dict[str, List[str]] = {}
    # ... (收集 problem_to_ll_dirs 的逻辑) ...
    for p_name in set_problem_folder_names:
        ll_dirs = get_ll_file_dirs_for_problem(data_dir, p_name)
        if ll_dirs: 
            problem_to_ll_dirs[p_name] = ll_dirs
    if not problem_to_ll_dirs: 
        print("  [pair_generator] problem_to_ll_dirs 为空，不生成任何 pair。")
        return []


    # --- 2. 生成正样本对 ---
    positive_pairs_count = 0
    print(f"  [pair_generator] 开始生成正样本对 for problems: {set_problem_folder_names[:3]}...")
    for p_name, ll_dirs in problem_to_ll_dirs.items():
        if len(ll_dirs) < 2: 
            continue
        all_possible_unique_pairs_for_problem = list(itertools.combinations(ll_dirs, 2))
        selected_pairs_for_this_problem = []
        if max_pos_pairs_per_problem is not None and len(all_possible_unique_pairs_for_problem) > max_pos_pairs_per_problem:
            selected_pairs_for_this_problem = random.sample(all_possible_unique_pairs_for_problem, max_pos_pairs_per_problem)
        else:
            selected_pairs_for_this_problem = all_possible_unique_pairs_for_problem
        for file_a_rel_path, file_b_rel_path in selected_pairs_for_this_problem:
            all_pairs.append((file_a_rel_path, file_b_rel_path, 1))
            positive_pairs_count += 1
    print(f"  [pair_generator] 总共生成了 {positive_pairs_count} 个正样本对。")

    # --- 3. 生成负样本对 ---
    actual_num_neg_target = 0
    # vvv 关键的逻辑判断 vvv
    print(f"  [pair_generator] 接收到的 num_neg_pairs_target: {num_neg_pairs_target} (类型: {type(num_neg_pairs_target)})")
    print(f"  [pair_generator] 当前 positive_pairs_count: {positive_pairs_count}")

    if isinstance(num_neg_pairs_target, int) and num_neg_pairs_target >= 0:
        actual_num_neg_target = num_neg_pairs_target
        print(f"  [pair_generator] 分支1: 目标负样本数 (绝对值): {actual_num_neg_target}")
    elif isinstance(num_neg_pairs_target, float) and num_neg_pairs_target >= 0:
        actual_num_neg_target = int(positive_pairs_count * num_neg_pairs_target)
        print(f"  [pair_generator] 分支2: 目标负样本数 (基于比例 {num_neg_pairs_target}): {actual_num_neg_target}")
    elif num_neg_pairs_target is None:
        actual_num_neg_target = positive_pairs_count
        print(f"  [pair_generator] 分支3: 目标负样本数 (与正样本等量): {actual_num_neg_target}")
    else:
        print(f"  [pair_generator] 警告: 无效的 num_neg_pairs_target ({num_neg_pairs_target})，将生成与正样本等量的负样本。")
        actual_num_neg_target = positive_pairs_count
            
    # 这个打印就是你日志中看到的 "目标生成 X 个负样本对"
    print(f"  目标生成 {actual_num_neg_target} 个负样本对。") 

    # ... (后续生成负样本的循环，使用 actual_num_neg_target 作为上限) ...
    # (保持与上一版本相同的负样本生成循环逻辑)
    if actual_num_neg_target == 0:
        # ... (处理目标为0的情况)
        if positive_pairs_count == 0 and len(problem_to_ll_dirs.keys()) < 2:
                print("警告：无法生成负样本对，问题文件夹少于2个或没有正样本。")
        elif positive_pairs_count > 0 : 
                print("目标负样本数为0，不生成负样本。")
        random.shuffle(all_pairs)
        return all_pairs

    if len(problem_to_ll_dirs.keys()) < 2:
        print("警告：问题文件夹少于2个，无法生成跨问题的负样本对。")
    else:
        generated_negative_count = 0
        seen_negative_pairs: Set[Tuple[str,str]] = set()
        problem_names_list = list(problem_to_ll_dirs.keys())
        max_neg_attempts = actual_num_neg_target * 10 if actual_num_neg_target > 100 else actual_num_neg_target * 20 
        if actual_num_neg_target == 0 : max_neg_attempts = 0

        for i in range(max_neg_attempts):
            if generated_negative_count >= actual_num_neg_target: break
            if len(problem_names_list) < 2 : break
            
            p_name_a, p_name_b = "", ""
            attempts_find_problems = 0
            while attempts_find_problems < 10: 
                p_name_a_cand, p_name_b_cand = random.sample(problem_names_list, 2)
                if problem_to_ll_dirs.get(p_name_a_cand) and problem_to_ll_dirs.get(p_name_b_cand):
                    p_name_a, p_name_b = p_name_a_cand, p_name_b_cand
                    break
                attempts_find_problems +=1
            if not p_name_a or not p_name_b: break 
            
            file_a_rel_path = random.choice(problem_to_ll_dirs[p_name_a])
            file_b_rel_path = random.choice(problem_to_ll_dirs[p_name_b])
            pair_key = tuple(sorted((file_a_rel_path, file_b_rel_path)))
            
            if pair_key not in seen_negative_pairs:
                all_pairs.append((file_a_rel_path, file_b_rel_path, 0))
                seen_negative_pairs.add(pair_key)
                generated_negative_count += 1
        # 这个打印是你日志中看到的 "实际生成了 X 个负样本对"
        print(f"  实际生成了 {generated_negative_count} 个负样本对 (目标: {actual_num_neg_target})。")

    random.shuffle(all_pairs)
    return all_pairs


if __name__ == '__main__':
    print("--- 测试 pair_generator.py ---")

    # 1. 创建一个模拟的 data 目录结构用于测试
    TEST_BASE_DATA_DIR = "temp_pair_generator_test_data"
    os.makedirs(os.path.join(TEST_BASE_DATA_DIR, "1", "1.ll", "main"), exist_ok=True)
    os.makedirs(os.path.join(TEST_BASE_DATA_DIR, "1", "2.ll", "main"), exist_ok=True)
    os.makedirs(os.path.join(TEST_BASE_DATA_DIR, "1", "3.ll", "main"), exist_ok=True) # 问题1有3个文件
    os.makedirs(os.path.join(TEST_BASE_DATA_DIR, "2", "101.ll", "main"), exist_ok=True)
    os.makedirs(os.path.join(TEST_BASE_DATA_DIR, "2", "102.ll", "main"), exist_ok=True) # 问题2有2个文件
    os.makedirs(os.path.join(TEST_BASE_DATA_DIR, "3", "201.ll", "main"), exist_ok=True) # 问题3有1个文件 (不能生成内部正样本)

    # 2. 定义测试用的问题文件夹名称列表
    test_problem_folders = ["1", "2", "3"]
    
    print(f"\n为问题 {test_problem_folders} 生成文件对：")
    generated_pairs = generate_file_pairs_for_set(
        set_problem_folder_names=test_problem_folders,
        data_dir=TEST_BASE_DATA_DIR,
        max_pos_pairs_per_problem=2, # 每个问题最多2个正样本对
        num_neg_pairs_total=5,       # 总共期望5个负样本对
        seed=123
    )

    print(f"\n总共生成了 {len(generated_pairs)} 个文件对。")
    pos_count = sum(1 for _, _, label in generated_pairs if label == 1)
    neg_count = sum(1 for _, _, label in generated_pairs if label == 0)
    print(f"其中正样本: {pos_count}, 负样本: {neg_count}")

    print("\n前10个生成的样本对：")
    for i, pair in enumerate(generated_pairs[:10]):
        print(f"  {i+1}: {pair}")

    # 检查正样本是否来自同一问题，负样本是否来自不同问题
    print("\n开始检查样本对来源...")
    passed_check = True
    for p_a, p_b, label in generated_pairs:
        # *** 修改：始终使用 '/' 作为分隔符来解析问题ID ***
        problem_a_of_pair = p_a.split('/')[0]
        problem_b_of_pair = p_b.split('/')[0]

        if label == 1: # 如果是正样本
            if problem_a_of_pair != problem_b_of_pair:
                print(f"错误: 正样本对 ({p_a}, {p_b}) 被错误地认为来自不同问题 ({problem_a_of_pair} vs {problem_b_of_pair})!")
                passed_check = False
        else: # label == 0 (负样本)
            if problem_a_of_pair == problem_b_of_pair:
                print(f"错误: 负样本对 ({p_a}, {p_b}) 被错误地认为来自相同问题 ({problem_a_of_pair})!")
                passed_check = False
    
    if passed_check:
        print("样本对的来源问题检查通过。")
    else:
        print("样本对的来源问题检查未通过！")

    # 3. 清理模拟数据
    import shutil
    if os.path.exists(TEST_BASE_DATA_DIR):
        shutil.rmtree(TEST_BASE_DATA_DIR)
    print("\n--- pair_generator.py 测试结束 ---")