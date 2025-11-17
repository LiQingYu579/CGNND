import torch
import torch.nn as nn
import torch.nn.functional as F

class CloneDetectionHead(nn.Module):
    def __init__(self, file_embedding_dim: int, hidden_dim: int, dropout_rate: float = 0.5):
        super().__init__()
        # 示例：拼接两个文件嵌入，然后通过MLP
        # 两个文件嵌入拼接后的维度是 file_embedding_dim * 2
        # 或者你可以使用其他组合方式，如元素差的绝对值 torch.abs(file_embed_A - file_embed_B)
        # 或元素积 file_embed_A * file_embed_B
        # 这里以拼接为例
        input_dim_to_mlp = file_embedding_dim * 2 
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim_to_mlp, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1) # 输出一个logit值
        )

    def forward(self, file_embed_A: torch.Tensor, file_embed_B: torch.Tensor) -> torch.Tensor:
        # 确保 file_embed_A 和 file_embed_B 的形状是 [batch_size, file_embedding_dim]
        combined_embed = torch.cat((file_embed_A, file_embed_B), dim=1)
        logits = self.mlp(combined_embed)
        return logits