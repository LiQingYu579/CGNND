import json
from collections import Counter # 用于统计词频
from typing import List, Dict, Union, Optional # 类型提示

class Vocabulary:
    def __init__(self, name: str, add_unk: bool = True, add_pad: bool = False):
        """
        构造函数
        :param name: 词汇表的名称 (用于识别或保存文件名)
        :param add_unk: 是否自动添加一个特殊的 "<UNK>" (unknown) 词元。
                        如果为 True，任何不在词汇表中的词在查询时都会被映射到 <UNK> 的 ID。
        :param add_pad: 是否自动添加一个特殊的 "<PAD>" (padding) 词元。
                        通常用于序列数据，当序列长度不一时，用 <PAD> 填充到相同长度。
        """
        self.name = name
        self.word2idx: Dict[str, int] = {}  # 词到整数ID的映射字典
        self.idx2word: List[str] = []       # 整数ID到词的映射列表 (列表的索引即为ID)
        self.word_counts = Counter()        # 用于统计每个词出现的频率
        self.add_unk = add_unk
        self.add_pad = add_pad

        # 初始化时，如果需要，添加 <PAD> 和 <UNK>
        # <PAD> 通常是第一个 (ID=0)，然后是 <UNK> (ID=1)，但这取决于添加顺序
        if self.add_pad:
            self._add_word("<PAD>") # 通常 ID 为 0
        if self.add_unk:
            self._add_word("<UNK>") # 如果有 PAD，ID 为 1，否则为 0

    def _add_word(self, word: str) -> int:
        """
        内部辅助方法：将一个词添加到词汇表中（如果它尚不存在）。
        不直接更新词频，词频由 add_sequence 更新。
        返回该词的整数 ID。
        """
        if word not in self.word2idx:
            self.idx2word.append(word)
            self.word2idx[word] = len(self.idx2word) - 1 # ID 就是它在 idx2word 中的索引
        return self.word2idx[word]

    def add_sequence(self, sequence: List[str]):
        """
        添加一个词的序列（例如一个句子或一组标记）到词汇表中。
        会更新词频，并添加序列中所有新的词。
        """
        self.word_counts.update(sequence) # 更新词频统计
        for word in sequence:
            self._add_word(word)          # 将每个词加入词汇表

    def add_word_if_known(self, word: str):
        """
        (这个方法在之前的版本中有，但可能需要调整以配合 build_from_min_freq)
        仅当一个词已经在词频统计中（意味着它至少出现过一次，
        并且如果调用了 build_from_min_freq，它满足了最小频率要求）
        且尚未被正式加入 word2idx/idx2word 时，才添加它。
        这主要用于在 build_from_min_freq 之后，如果有些词被过滤掉了，
        但你又想基于某些条件重新添加它们（不常用）。
        在当前版本中，build_from_min_freq 会重建词汇表，所以这个方法的作用可能有限，
        除非你想在 build_from_min_freq 之后动态添加满足条件的词。
        """
        if word in self.word_counts and self.word_counts[word] > 0 and word not in self.word2idx:
             self._add_word(word)


    def build_from_min_freq(self, min_freq: int = 1):
        """
        根据最小词频重建词汇表。
        只有在原始词频统计中出现次数 >= min_freq 的词才会被保留。
        <PAD> 和 <UNK> （如果初始设置要添加）总是会被保留（并放在最前面）。
        """
        # 复制当前的词频，因为我们要重建 word2idx 和 idx2word
        current_word_counts = self.word_counts.copy()

        # 清空当前的映射
        self.word2idx.clear()
        self.idx2word.clear()
        # 注意：word_counts 应该保留原始的完整计数，以便多次调用 build_from_min_freq
        # 或者，如果 build_from_min_freq 只应调用一次，可以在这里也更新 word_counts
        # 当前实现是保留原始 word_counts。

        # 重新添加 <PAD> 和 <UNK> (如果它们应该存在)
        # 确保它们的顺序是固定的
        if self.add_pad:
            self._add_word("<PAD>")
        if self.add_unk:
            self._add_word("<UNK>")

        # 遍历所有统计过的词（按出现频率排序，高频优先，有助于ID分配的一致性，可选）
        # sorted_words = sorted(current_word_counts.keys(), key=lambda k: current_word_counts[k], reverse=True)
        # 为了简单和保持原始添加顺序（除了PAD/UNK），我们直接遍历 current_word_counts
        for word, count in current_word_counts.items():
            if count >= min_freq:
                if word not in self.word2idx: # 确保不重复添加 PAD/UNK
                    self._add_word(word)


    def __getitem__(self, word_or_idx: Union[str, int]) -> Union[int, str]:
        """
        使得 Vocabulary 对象可以用 [] 操作符进行索引。
        - 如果输入是字符串 (词)，返回其整数 ID。
        - 如果输入是整数 (ID)，返回其对应的词。
        - 处理未知词 (UNK) 的情况。
        """
        if isinstance(word_or_idx, str): # 词 -> ID
            if word_or_idx in self.word2idx:
                return self.word2idx[word_or_idx]
            elif self.add_unk: # 如果词不存在，且允许 UNK
                return self.word2idx["<UNK>"]
            else: # 词不存在，且不允许 UNK
                raise KeyError(f"Word '{word_or_idx}' not in vocabulary '{self.name}' and UNK is disabled.")
        elif isinstance(word_or_idx, int): # ID -> 词
            if 0 <= word_or_idx < len(self.idx2word):
                return self.idx2word[word_or_idx]
            else:
                raise IndexError(f"Index {word_or_idx} out of bounds for vocabulary '{self.name}'. Max index is {len(self.idx2word)-1}.")
        else:
            raise TypeError("Vocabulary key must be str or int.")

    def get_idx(self, word: str, default_to_unk_if_missing: bool = True) -> int:
        """
        获取一个词的整数 ID。
        :param word: 要查询的词。
        :param default_to_unk_if_missing: 如果词不在词汇表中，是否默认返回 <UNK> 的 ID。
                                       如果为 False 且词不存在（且没有 <UNK>），则抛出 KeyError。
        :return: 词的整数 ID。
        """
        if word in self.word2idx:
            return self.word2idx[word]
        if default_to_unk_if_missing and self.add_unk:
            return self.word2idx["<UNK>"]
        raise KeyError(f"Word '{word}' not in vocabulary '{self.name}'. "
                       f"(default_to_unk_if_missing={default_to_unk_if_missing}, add_unk={self.add_unk})")


    def __len__(self) -> int:
        """返回词汇表的大小 (唯一词的数量，包括 <UNK>/<PAD> 如果添加了的话)"""
        return len(self.idx2word)

    def save(self, filepath: str):
        """将词汇表保存到 JSON 文件。"""
        data = {
            "name": self.name,
            "word2idx": self.word2idx,
            "idx2word": self.idx2word,
            "word_counts": dict(self.word_counts), # Counter 转为 dict 以便 JSON 序列化
            "add_unk": self.add_unk,
            "add_pad": self.add_pad
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Vocabulary '{self.name}' saved to {filepath}")

    @classmethod
    def load(cls, filepath: str):
        """从 JSON 文件加载词汇表。这是一个类方法。"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # 从加载的数据创建新的 Vocabulary 实例
        # 使用 .get() 来处理旧版本词汇表文件可能没有 add_unk/add_pad 字段的情况
        vocab = cls(name=data["name"],
                    add_unk=data.get("add_unk", True), # 默认为 True 如果字段不存在
                    add_pad=data.get("add_pad", False))# 默认为 False 如果字段不存在
        vocab.word2idx = data["word2idx"]
        vocab.idx2word = data["idx2word"]
        vocab.word_counts = Counter(data.get("word_counts", {})) # 如果字段不存在则为空 Counter

        # 确保 <PAD> 和 <UNK> 的存在性和顺序与加载时的 add_pad/add_unk 设置一致
        # 如果加载的 word2idx/idx2word 与 add_pad/add_unk 不匹配，可能需要重建或警告
        # 例如，如果 add_pad=True 但加载的词汇表中没有 <PAD>，或者顺序不对
        # 为了简化，这里假设保存和加载时的 add_unk/add_pad 设置是预期的。
        # 一个更健壮的加载可能需要检查并修复这种不一致。
        return vocab

    # --- 属性方法 (Properties) ---
    @property
    def unk_idx(self) -> Optional[int]: # 返回 Optional[int] 表示可能为 None
        """获取 <UNK> 词元的 ID，如果存在的话。"""
        if self.add_unk and "<UNK>" in self.word2idx:
            return self.word2idx["<UNK>"]
        return None # 如果不允许 UNK 或 UNK 不在（理论上不应该）

    @property
    def pad_idx(self) -> Optional[int]:
        """获取 <PAD> 词元的 ID，如果存在的话。"""
        if self.add_pad and "<PAD>" in self.word2idx:
            return self.word2idx["<PAD>"]
        return None
    
if __name__ == '__main__':
    print("--- Testing Vocabulary Class ---")

    # Test 1: Basic initialization and adding words
    print("\n[Test 1: Basic Initialization and Adding Words]")
    vocab1 = Vocabulary("my_vocab", add_unk=True, add_pad=True)
    print(f"Initial vocab1 (len {len(vocab1)}): {vocab1.word2idx}")
    vocab1.add_sequence(["hello", "world", "hello", "python"])
    print(f"vocab1 after adding sequence (len {len(vocab1)}): {vocab1.word2idx}")
    print(f"Counts: {vocab1.word_counts}")
    print(f"ID for 'hello': {vocab1['hello']}")
    print(f"Word for ID 2: {vocab1[2]}") # Should be 'world' if PAD=0, UNK=1
    print(f"ID for 'unknown_word': {vocab1['unknown_word']}") # Should be UNK_ID
    print(f"PAD ID: {vocab1.pad_idx}, UNK ID: {vocab1.unk_idx}")

    # Test 2: Building from minimum frequency
    print("\n[Test 2: Building from Minimum Frequency]")
    vocab2 = Vocabulary("freq_vocab", add_unk=True, add_pad=False) # No PAD for simplicity
    vocab2.add_sequence(["a", "b", "a", "c", "a", "b", "d", "d", "d", "d"])
    # Counts: a:3, b:2, c:1, d:4. <UNK> initially.
    print(f"vocab2 before build (len {len(vocab2)}): {vocab2.word2idx}")
    print(f"Counts: {vocab2.word_counts}")
    vocab2.build_from_min_freq(min_freq=2)
    print(f"vocab2 after build (min_freq=2, len {len(vocab2)}): {vocab2.word2idx}")
    print(f"  'a' in vocab: {'a' in vocab2.word2idx}") # True
    print(f"  'c' in vocab: {'c' in vocab2.word2idx}") # False

    # Test 3: Getting ID with get_idx and error handling
    print("\n[Test 3: get_idx and Error Handling]")
    print(f"ID for 'a' (exists): {vocab2.get_idx('a')}")
    try:
        print(f"ID for 'c' (filtered, default to UNK): {vocab2.get_idx('c')}") # Should be UNK
    except KeyError as e:
        print(f"Error for 'c' (default to UNK): {e}")

    vocab_no_unk = Vocabulary("no_unk_vocab", add_unk=False)
    vocab_no_unk.add_sequence(["only_this"])
    try:
        print(f"ID for 'not_this' (no UNK): {vocab_no_unk.get_idx('not_this')}")
    except KeyError as e:
        print(f"Correctly raised error for 'not_this' in no_unk_vocab: {e}")
    try:
        _ = vocab_no_unk["other_not_this"]
    except KeyError as e:
        print(f"Correctly raised error for __getitem__ in no_unk_vocab: {e}")


    # Test 4: Save and Load
    print("\n[Test 4: Save and Load]")
    vocab_to_save = Vocabulary("save_test_vocab", add_pad=True, add_unk=True)
    vocab_to_save.add_sequence(["save", "me", "save", "again"])
    vocab_to_save.build_from_min_freq(1) # Finalize it

    save_file = "temp_test_vocab.json"
    vocab_to_save.save(save_file)
    print(f"Saved vocab: {vocab_to_save.word2idx}")

    loaded_vocab = Vocabulary.load(save_file)
    print(f"Loaded vocab: {loaded_vocab.word2idx}")
    print(f"  Names match: {vocab_to_save.name == loaded_vocab.name}")
    print(f"  Length match: {len(vocab_to_save) == len(loaded_vocab)}")
    print(f"  Word 'save' ID match: {vocab_to_save['save'] == loaded_vocab['save']}")
    print(f"  Counts match: {vocab_to_save.word_counts == loaded_vocab.word_counts}")
    print(f"  add_unk match: {vocab_to_save.add_unk == loaded_vocab.add_unk}")
    print(f"  add_pad match: {vocab_to_save.add_pad == loaded_vocab.add_pad}")


    # Clean up temp file
    # import os
    # if os.path.exists(save_file):
    #     os.remove(save_file)

    print("\n--- Vocabulary Class Test Finished ---")