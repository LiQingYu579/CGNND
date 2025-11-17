# python/models/file_aggregator.py
import torch
import torch.nn as nn
# 从 torch_geometric.utils 导入 scatter 函数，它包含了多种 reduce 操作
from torch_geometric.utils import scatter
from typing import Optional
class FileAggregator(nn.Module):
    def __init__(self, aggregation_method: str = "mean"):
        super().__init__()
        if aggregation_method not in ["mean", "max", "sum", "add"]: # "add" is alias for "sum"
            raise ValueError(f"Unsupported aggregation method: '{aggregation_method}'. "
                             f"Choose from 'mean', 'max', 'sum' (or 'add').")
        self.aggregation_method = aggregation_method
        self.reduce_op = aggregation_method

    def forward(self,
                func_embeddings: torch.Tensor,
                file_batch_indicator: torch.Tensor,
                num_files_in_batch_expected: Optional[int] = None # <--- 这个参数必须存在！
               ) -> torch.Tensor:
        """
        将一批函数嵌入（可能来自多个文件）聚合成一批文件嵌入。

        :param func_embeddings: 所有函数嵌入的张量。
                                形状: [total_num_functions_in_batch, func_embedding_dim]
        :param file_batch_indicator: 一个长整型张量，指示每个函数嵌入属于原始批次中的哪个文件。
                                      形状: [total_num_functions_in_batch]
                                      值从 0 到 num_files_in_batch - 1。
        :param num_files_in_batch_expected: 期望输出的文件嵌入数量 (批次中的文件对数量)。
                                            如果提供，scatter将确保输出此数量的行，
                                            用0填充没有对应函数嵌入的文件。
                                            如果为 None，则输出维度由 max(index)+1 推断。
        :return: 文件嵌入的张量。
                 形状: [num_files_in_batch_expected or inferred_num_files, func_embedding_dim]
        """
        if func_embeddings.ndim != 2:
            raise ValueError(f"func_embeddings 期望是2维张量 (num_total_funcs, emb_dim), "
                             f"但得到维度: {func_embeddings.ndim}")
        if file_batch_indicator.ndim != 1:
            raise ValueError(f"file_batch_indicator 期望是1维张量 (num_total_funcs), "
                             f"但得到维度: {file_batch_indicator.ndim}")
        
        if not (func_embeddings.shape[0] == 0 and file_batch_indicator.shape[0] == 0):
            if func_embeddings.shape[0] != file_batch_indicator.shape[0]:
                raise ValueError(f"func_embeddings 的第一个维度 ({func_embeddings.shape[0]}) "
                                 f"必须与 file_batch_indicator 的长度 ({file_batch_indicator.shape[0]}) 相等。")

        # 使用 torch_geometric.utils.scatter 函数进行聚合
        file_embeddings = scatter(src=func_embeddings,
                                  index=file_batch_indicator,
                                  dim=0,
                                  dim_size=num_files_in_batch_expected, # <--- 使用这个参数
                                  reduce=self.reduce_op)
        
        return file_embeddings

if __name__ == '__main__':
    print("--- 测试 FileAggregator ---")
    
    # --- 模拟输入数据 ---
    # 假设批次中有3个文件
    # 文件0: 2个函数
    # 文件1: 3个函数
    # 文件2: 1个函数
    # 总共 2 + 3 + 1 = 6 个函数
    # 函数嵌入维度为 4

    num_files_in_batch = 3
    func_embedding_dim = 4
    
    # 模拟函数嵌入 (6个函数，每个4维)
    mock_func_embeddings = torch.tensor([
        [0.1, 0.2, 0.3, 0.4], # 文件0, 函数0
        [0.5, 0.6, 0.7, 0.8], # 文件0, 函数1
        [1.1, 1.2, 1.3, 1.4], # 文件1, 函数0
        [1.5, 1.6, 1.7, 1.8], # 文件1, 函数1
        [1.9, 2.0, 2.1, 2.2], # 文件1, 函数2
        [2.5, 2.6, 2.7, 2.8]  # 文件2, 函数0
    ], dtype=torch.float)

    # 模拟文件批次指示器
    # tensor([0, 0, 1, 1, 1, 2]) 表示前2个函数属于文件0, 接下来3个属于文件1, 最后1个属于文件2
    mock_file_batch_indicator = torch.tensor([0, 0, 1, 1, 1, 2], dtype=torch.long)

    print("模拟输入:")
    print("  函数嵌入 (func_embeddings) shape:", mock_func_embeddings.shape)
    print(mock_func_embeddings)
    print("  文件批次指示器 (file_batch_indicator):", mock_file_batch_indicator)

    # --- 测试不同的聚合方法 ---
    aggregation_methods_to_test = ["mean", "max", "sum"]

    for method in aggregation_methods_to_test:
        print(f"\n--- 测试聚合方法: {method} ---")
        try:
            aggregator = FileAggregator(aggregation_method=method)
            file_embeddings_output = aggregator(mock_func_embeddings, mock_file_batch_indicator)
            
            print(f"  输出文件嵌入 (file_embeddings_output) shape: {file_embeddings_output.shape}")
            print(file_embeddings_output)

            # 验证输出形状是否正确: [num_files_in_batch, func_embedding_dim]
            expected_shape = (num_files_in_batch, func_embedding_dim)
            assert file_embeddings_output.shape == expected_shape, \
                   f"输出形状不匹配! 期望: {expected_shape}, 得到: {file_embeddings_output.shape}"

            # (可选) 手动计算期望结果并进行比较 (对于简单情况)
            if method == "mean":
                expected_file0 = torch.mean(mock_func_embeddings[0:2], dim=0)
                expected_file1 = torch.mean(mock_func_embeddings[2:5], dim=0)
                expected_file2 = mock_func_embeddings[5] # 只有一个函数，均值是其本身
                assert torch.allclose(file_embeddings_output[0], expected_file0)
                assert torch.allclose(file_embeddings_output[1], expected_file1)
                assert torch.allclose(file_embeddings_output[2], expected_file2)
                print("  均值聚合结果与手动计算相符。")
            elif method == "max":
                expected_file0, _ = torch.max(mock_func_embeddings[0:2], dim=0)
                expected_file1, _ = torch.max(mock_func_embeddings[2:5], dim=0)
                expected_file2 = mock_func_embeddings[5]
                assert torch.allclose(file_embeddings_output[0], expected_file0)
                assert torch.allclose(file_embeddings_output[1], expected_file1)
                assert torch.allclose(file_embeddings_output[2], expected_file2)
                print("  最大值聚合结果与手动计算相符。")
            elif method == "sum":
                expected_file0 = torch.sum(mock_func_embeddings[0:2], dim=0)
                expected_file1 = torch.sum(mock_func_embeddings[2:5], dim=0)
                expected_file2 = mock_func_embeddings[5]
                assert torch.allclose(file_embeddings_output[0], expected_file0)
                assert torch.allclose(file_embeddings_output[1], expected_file1)
                assert torch.allclose(file_embeddings_output[2], expected_file2)
                print("  求和聚合结果与手动计算相符。")

        except Exception as e:
            print(f"  测试聚合方法 '{method}' 时出错: {e}")
            import traceback
            traceback.print_exc()
            
    print("\n--- FileAggregator 测试结束 ---")