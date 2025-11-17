# python/models/file_level_gnn.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv # 或者 SAGEConv 等
from typing import List, Optional

class FileLevelGNN(nn.Module):
    def __init__(self,
                 func_embedding_dim: int,
                 file_gnn_hidden_dim: int,
                 file_gnn_output_dim: int,
                 file_gnn_num_layers: int = 1,
                 gnn_type: str = "gcn", # "gcn", "gat"
                 dropout_rate: float = 0.5,
                 # 如果是 GAT，可以添加 heads 等参数
                 gat_heads: int = 4
                ):
        super().__init__()
        self.func_embedding_dim = func_embedding_dim
        self.file_gnn_output_dim = file_gnn_output_dim
        self.gnn_type = gnn_type.lower()

        self.gnn_layers = nn.ModuleList()
        current_dim = func_embedding_dim
        for i in range(file_gnn_num_layers):
            # 最后一层的输出维度是 file_gnn_output_dim
            out_dim = file_gnn_hidden_dim if i < file_gnn_num_layers - 1 else file_gnn_output_dim
            if self.gnn_type == "gcn":
                self.gnn_layers.append(GCNConv(current_dim, out_dim))
            elif self.gnn_type == "gat":
                # GATConv: 如果 concat=True, 输出是 out_dim * heads. 如果 False, 输出是 out_dim.
                # 为简单起见，这里用 concat=False，或确保 hidden_dim 能被 heads 整除
                self.gnn_layers.append(GATConv(current_dim, out_dim, heads=gat_heads, concat=False, dropout=dropout_rate))
            else:
                raise ValueError(f"Unsupported GNN type for FileLevelGNN: {self.gnn_type}")
            current_dim = out_dim # 下一层的输入是上一层的输出

        self.dropout_rate = dropout_rate

    def forward(self,
                all_func_embeddings_in_batch: torch.Tensor,
                file_indicator: torch.Tensor,
                list_of_fcg_edge_indices: List[Optional[torch.Tensor]], # 长度 = 批次中的文件数
                list_of_fcg_edge_attrs: List[Optional[torch.Tensor]],   # 我们暂时不用这个
                num_files_in_batch_expected: int
               ) -> torch.Tensor:
        
        device = all_func_embeddings_in_batch.device
        # 初始化输出文件嵌入为零
        output_file_embeddings = torch.zeros((num_files_in_batch_expected, self.file_gnn_output_dim), device=device)

        for file_idx in range(num_files_in_batch_expected):
            # 1. 提取当前文件的所有函数嵌入
            mask_current_file_funcs = (file_indicator == file_idx)
            current_file_func_embeddings = all_func_embeddings_in_batch[mask_current_file_funcs]

            # 如果这个文件没有任何函数嵌入 (例如，文件是空的或者所有函数CPG都处理失败)
            if current_file_func_embeddings.shape[0] == 0:
                # output_file_embeddings[file_idx] 已经是零，可以跳过
                continue

            # 2. 获取当前文件的 FCG edge_index
            current_fcg_edge_index = list_of_fcg_edge_indices[file_idx]
            # current_fcg_edge_attr = list_of_fcg_edge_attrs[file_idx] # 如果使用RGCN会用到

            h_funcs = current_file_func_embeddings # GNN的初始节点特征

            # 如果没有GNN层，直接池化初始函数嵌入
            if not self.gnn_layers:
                if h_funcs.shape[0] > 0 : # 确保有函数节点
                    file_embedding = torch.mean(h_funcs, dim=0) # 平均池化
                    # 如果输出维度不匹配，可能需要一个线性层
                    if file_embedding.shape[0] != self.file_gnn_output_dim:
                        # print("Warning: No GNN layers and func_emb_dim != file_out_dim. Outputting mean of func_emb.")
                        # 简单截断或填充，或者添加一个线性层来处理这种情况
                        # 这里假设如果无GNN层，则 func_embedding_dim == file_gnn_output_dim
                        if file_embedding.shape[0] > self.file_gnn_output_dim:
                             file_embedding = file_embedding[:self.file_gnn_output_dim]
                        elif file_embedding.shape[0] < self.file_gnn_output_dim:
                             padding = torch.zeros(self.file_gnn_output_dim - file_embedding.shape[0], device=device)
                             file_embedding = torch.cat([file_embedding, padding])

                else: # 没有函数节点，嵌入为0 (已由 output_file_embeddings 初始化保证)
                    file_embedding = torch.zeros(self.file_gnn_output_dim, device=device)

                output_file_embeddings[file_idx] = file_embedding
                continue


            # 3. 在当前文件的 FCG 上运行 GNN
            # 检查是否有FCG边，或者函数数量是否少于GNN处理的最低要求 (例如GAT的某些实现)
            if current_fcg_edge_index is None or current_fcg_edge_index.shape[1] == 0 or h_funcs.shape[0] == 0:
                # 如果没有FCG边，或者没有函数节点
                # GNN无法进行消息传递。文件嵌入可以是函数嵌入的简单池化。
                # 或者，GNN层可以将节点特征独立变换。
                # 为了保持一致性，我们让GNN层处理这种情况，即使没有边，它们通常也会应用权重。
                _edge_index_to_use = torch.empty((2,0), dtype=torch.long, device=device) # 空边
            else:
                _edge_index_to_use = current_fcg_edge_index.to(device)


            for i, layer in enumerate(self.gnn_layers):
                if self.gnn_type == "gcn" or self.gnn_type == "gat":
                    # GCNConv 和 GATConv 都可以处理没有边的情况（只对节点特征做变换）
                    h_funcs = layer(h_funcs, _edge_index_to_use)
                # 如果将来要用 RGCN for FCG:
                # elif self.gnn_type == "rgcn":
                #    _edge_attr_to_use = current_fcg_edge_attr.to(device) if current_fcg_edge_attr is not None else \
                #                        torch.zeros(_edge_index_to_use.shape[1], dtype=torch.long, device=device) # 默认类型0
                #    h_funcs = layer(h_funcs, _edge_index_to_use, edge_type=_edge_attr_to_use)

                if i < len(self.gnn_layers) - 1: # 最后一层GNN输出前不加激活和dropout
                    h_funcs = F.relu(h_funcs)
                    if self.dropout_rate > 0 and len(self.gnn_layers) > 1: # 仅当有多层且非最后一层时
                        h_funcs = F.dropout(h_funcs, p=self.dropout_rate, training=self.training)
            
            # 4. 图池化得到文件嵌入 (对当前文件的所有（可能更新过的）函数嵌入进行池化)
            if h_funcs.shape[0] > 0:
                file_embedding = torch.mean(h_funcs, dim=0)
            else: # 以防万一 h_funcs 变为空
                file_embedding = torch.zeros(self.file_gnn_output_dim, device=device)
                
            output_file_embeddings[file_idx] = file_embedding
            
        return output_file_embeddings