import re
import pandas as pd
from typing import List
def tokenize_processed_text(text: str) -> List[str]:
    """
    对 processed_text (LLVM IR 指令的抽象表示)进行分词。
    示例: "<ID> = load i32 ptr <ID> align <NUM>"
          -> ["<ID>", "=", "load", "i32", "ptr", "<ID>", "align", "<NUM>"]
    """
    if not text or pd.isna(text): # 处理空或NaN
        return []
    
    # 简单的按空格分割，并去除可能的空字符串
    # 你可能需要更复杂的逻辑来处理标点符号，但对于 processed_text，空格分割可能已经足够好
    # 例如，如果想把 "i32," 分成 "i32" 和 ","，需要更复杂的正则
    # 但对于 "<ID> = load i32 ptr <ID>" 这样的，空格分割效果不错
    tokens = text.strip().split()
    
    # （可选）进一步处理：例如，分离末尾的逗号
    # cleaned_tokens = []
    # for token in tokens:
    #     if token.endswith(',') and len(token) > 1:
    #         cleaned_tokens.append(token[:-1])
    #         cleaned_tokens.append(',')
    #     else:
    #         cleaned_tokens.append(token)
    # return [t for t in cleaned_tokens if t] # 再次去除空字符串

    return [t for t in tokens if t] # 去除因多个空格产生的空字符串