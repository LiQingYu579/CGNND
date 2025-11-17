# python/models/cpg_gnn.py
import torch
import torch.nn as nn
import torch.nn.functional as F
# 从 torch_geometric.nn 中导入你选择的 GNN 层和全局池化函数
from torch_geometric.nn import MessagePassing, global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv # 常见 GNN 层
from torch_geometric.nn import RGCNConv # 如果要显式处理多种边关系
from typing import Dict,Optional
from torch_geometric.data import Batch

# 从你的项目中导入特征相关的常量
# 假设它们定义在 feature_extractor.py 中
# from feature_extractor import NUM_ID_FEATURES, NUM_NUMERIC_FEATURES
# 为了模块解耦，更好的方式是在模型初始化时传入这些数量

class CPGNN_FuncLevel(nn.Module):
    def __init__(self,
                 # --- 移除 vocabs, padding_indices ---
                 # --- 特征维度 ---
                 # embedding_dim, # 不再需要这个，W2V维度由其他参数控制
                 input_node_feature_dim: int, # <--- 新增：总的输入节点特征维度
                 # num_numeric_features, # 这个信息已经包含在 input_node_feature_dim 中
                 # --- 输出配置 ---
                 output_embedding_dim: int,
                 # --- GNN 配置 ---
                 gnn_hidden_dim: int,
                 gnn_num_layers: int,
                 gnn_type: str = "gcn",
                 num_relations: Optional[int] = None,
                 # --- 其他配置 ---
                 dropout_rate: float = 0.5,
                 use_batch_norm: bool = True
                ):
        super().__init__()
        
        self.gnn_hidden_dim = gnn_hidden_dim
        self.output_embedding_dim = output_embedding_dim
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        self.gnn_type=gnn_type

        self.input_projection = nn.Linear(input_node_feature_dim, gnn_hidden_dim)

        # --- 2. 创建 GNN 层 ---
        self.gnn_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList() # 如果使用 BatchNorm

        current_dim = gnn_hidden_dim # 经过 input_projection 后的维度
        for i in range(gnn_num_layers):
            if gnn_type == "gcn":
                self.gnn_layers.append(GCNConv(current_dim, gnn_hidden_dim))
            elif gnn_type == "gat":
                # GATConv 参数示例 (heads=4, hidden_dim 需能被 heads 整除, concat=True 则输出维度为 hidden_dim*heads)
                # 为简单起见，可以先用 concat=False，输出维度保持为 gnn_hidden_dim
                self.gnn_layers.append(GATConv(current_dim, gnn_hidden_dim, heads=4, concat=False, dropout=dropout_rate))
            elif gnn_type == "sage":
                self.gnn_layers.append(SAGEConv(current_dim, gnn_hidden_dim))
            elif gnn_type == "gin":
                # GINConv 通常需要一个 MLP 作为其内部变换
                gin_mlp = nn.Sequential(nn.Linear(current_dim, gnn_hidden_dim), nn.ReLU(), nn.Linear(gnn_hidden_dim, gnn_hidden_dim))
                self.gnn_layers.append(GINConv(gin_mlp))
            elif gnn_type == "rgcn":
                if num_relations is None:
                    raise ValueError("num_relations must be provided for RGCN gnn_type.")
                self.gnn_layers.append(RGCNConv(current_dim, gnn_hidden_dim, num_relations=num_relations))
            else:
                raise ValueError(f"Unsupported GNN type: {gnn_type}")
            
            if self.use_batch_norm and i < gnn_num_layers -1: # 通常不在最后一层GNN后加BN
                self.batch_norms.append(nn.BatchNorm1d(gnn_hidden_dim))
            
            current_dim = gnn_hidden_dim # 后续GNN层的输入维度都是 gnn_hidden_dim

        # --- 3. 图池化层和最终输出投影 ---
        # 选择一种图池化方法
        self.graph_pooling = global_mean_pool # 或者 global_add_pool, global_max_pool
        
        # 将池化后的图表示投影到最终的函数嵌入维度
        self.output_projection = nn.Linear(gnn_hidden_dim, output_embedding_dim)


    def forward(self, data: Batch): # 明确类型提示 data 是一个 Batch 对象
        # --- 0. 检查输入有效性 ---
        # (与您上一个版本中正确的检查逻辑相同，用于处理空批次或无效批次)
        if not isinstance(data, Batch) or \
           not hasattr(data, 'num_graphs') or data.num_graphs == 0 or \
           not hasattr(data, 'num_nodes') or data.num_nodes == 0:
            
            num_expected_graphs = 0
            # 尝试从 data.num_graphs 或 data.ptr 推断期望的图数量
            if hasattr(data, 'num_graphs') and data.num_graphs > 0:
                num_expected_graphs = data.num_graphs
            elif hasattr(data, 'ptr') and data.ptr is not None and data.ptr.numel() > 1:
                num_expected_graphs = data.ptr.numel() - 1
            
            # 获取一个可以确定 device 的张量 (如果有的话)
            # 否则，如果模型已在某设备，用模型的参数获取 device
            ref_device = self.input_projection.weight.device # 默认使用模型参数的 device
            if hasattr(data, 'x_ids') and data.x_ids is not None and data.x_ids.numel() > 0:
                ref_device = data.x_ids.device
            elif hasattr(data, 'x_numeric') and data.x_numeric is not None and data.x_numeric.numel() > 0:
                ref_device = data.x_numeric.device
            elif hasattr(data, 'edge_index') and data.edge_index is not None and data.edge_index.numel() > 0:
                ref_device = data.edge_index.device


            if num_expected_graphs > 0:
                # print(f"警告 (CPGNN): 输入的 Batch 对象可能包含空图。返回零嵌入。")
                return torch.zeros((num_expected_graphs, self.output_embedding_dim), device=ref_device)
            else:
                # print(f"警告 (CPGNN): 输入的 Batch 对象为空或无效。返回空嵌入。")
                return torch.empty((0, self.output_embedding_dim), device=ref_device)

        # --- 解包 Data 对象 ---
        node_features = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        batch = data.batch # 这个 batch 是节点到其所属图（函数）的映射

        
        
        initial_node_repr = node_features
       

        # --- (可选) 输入特征投影 ---
        h = F.relu(self.input_projection(initial_node_repr))        # 或者 h = initial_node_repr (如果第一层 GNN 可以处理其维度)

        # --- 2. 通过 GNN 层 --- (这部分在您之前的片段中被省略了)
        for i, layer in enumerate(self.gnn_layers):
            if self.gnn_type == "rgcn":
                h = layer(h, edge_index, edge_type=edge_attr)
            else: # 对于 GCN, GAT, SAGE, GIN (标准版本)
                h = layer(h, edge_index) # GATConv 可能需要 edge_attr

            if i < len(self.gnn_layers) - 1: # 通常不在最后一层GNN后加 BN 和 ReLU
                if self.use_batch_norm:
                    if i < len(self.batch_norms): # 确保索引有效
                         h = self.batch_norms[i](h)
                    # else: print(f"警告: BN层索引 {i} 超出范围")
                h = F.relu(h)
                if self.dropout_rate > 0:
                    h = F.dropout(h, p=self.dropout_rate, training=self.training)
            # 最后一层 GNN 的输出通常不加非线性激活，除非下游任务明确需要
        # --- GNN 层处理结束，h 现在是最终的节点嵌入 ---
        
        # --- 3. 图池化 ---
        # h 的形状现在是 [num_nodes_in_batch, gnn_hidden_dim]
        # batch 的形状是 [num_nodes_in_batch]
        graph_repr = self.graph_pooling(h, batch) # 输出形状 [data.num_graphs, gnn_hidden_dim]
        # data.num_graphs 是这个批次中独立图（函数）的数量

        # --- 4. 最终输出投影 ---
        func_embedding = self.output_projection(graph_repr) # 输出形状 [data.num_graphs, output_embedding_dim]
        # (可选) 可以在这里加一个最终的激活函数，例如 Tanh
        # func_embedding = torch.tanh(func_embedding)

        return func_embedding