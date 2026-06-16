"""
LZ77 压缩与解压模块

核心概念：
- 滑动窗口 (Sliding Window): 分为历史缓冲区（已处理的字节）和前瞻缓冲区（待处理的字节）
- 最长匹配 (Longest Match): 在历史缓冲区中查找与前瞻缓冲区开头最相似的字节串
- 哈希链 (Hash Chain): 通过哈希相同前缀的位置，加速匹配查找，避免暴力遍历
- 最小匹配长度阈值 (Min Match Length): 短匹配编码开销大于收益，需设阈值
"""

from typing import List, Tuple, Optional

WINDOW_SIZE = 32768
LOOKAHEAD_SIZE = 258
MIN_MATCH = 3
HASH_BITS = 15
HASH_SIZE = 1 << HASH_BITS
HASH_MASK = HASH_SIZE - 1


def _hash3(data: bytes, pos: int) -> int:
    if pos + 2 >= len(data):
        return 0
    h = (data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2]
    return ((h * 2654435761) & 0xFFFFFFFF) & HASH_MASK


class Token:
    __slots__ = ('is_literal', 'literal', 'distance', 'length')

    def __init__(self, is_literal: bool, literal: int = 0,
                 distance: int = 0, length: int = 0):
        self.is_literal = is_literal
        self.literal = literal
        self.distance = distance
        self.length = length

    def __repr__(self):
        if self.is_literal:
            return f"Lit(0x{self.literal:02x})"
        else:
            return f"Ref(d={self.distance}, l={self.length})"

    def __eq__(self, other):
        if not isinstance(other, Token):
            return False
        return (self.is_literal == other.is_literal and
                self.literal == other.literal and
                self.distance == other.distance and
                self.length == other.length)


def lz77_compress(data: bytes) -> List[Token]:
    """
    LZ77 压缩：将字节流转换为 Token 序列（字面量或引用）。

    使用哈希链加速匹配查找：
    1. 对每个位置，计算前3字节的哈希值
    2. 相同哈希值的历史位置通过链表连接（prev数组）
    3. 查找匹配时只需沿哈希链遍历候选位置，而非整个窗口
    """
    if not data:
        return []

    n = len(data)
    tokens: List[Token] = []

    head: List[int] = [-1] * HASH_SIZE
    prev: List[int] = [-1] * n

    pos = 0
    while pos < n:
        window_start = max(0, pos - WINDOW_SIZE)

        best_dist = 0
        best_len = 0

        if pos + MIN_MATCH <= n:
            h = _hash3(data, pos)
            chain_pos = head[h]
            chain_count = 0
            MAX_CHAIN = 4096

            while chain_pos != -1 and chain_count < MAX_CHAIN:
                if chain_pos < window_start:
                    break
                if data[chain_pos] == data[pos]:
                    match_len = 1
                    max_possible = min(LOOKAHEAD_SIZE, n - pos)
                    while (match_len < max_possible and
                           data[chain_pos + match_len] == data[pos + match_len]):
                        match_len += 1
                    if match_len > best_len:
                        best_len = match_len
                        best_dist = pos - chain_pos
                        if best_len == max_possible:
                            break
                chain_pos = prev[chain_pos]
                chain_count += 1

        if best_len >= MIN_MATCH:
            tokens.append(Token(False, distance=best_dist, length=best_len))
            for i in range(best_len):
                if pos + i + MIN_MATCH <= n:
                    h = _hash3(data, pos + i)
                    prev[pos + i] = head[h]
                    head[h] = pos + i
            pos += best_len
        else:
            tokens.append(Token(True, literal=data[pos]))
            if pos + MIN_MATCH <= n:
                h = _hash3(data, pos)
                prev[pos] = head[h]
                head[h] = pos
            pos += 1

    return tokens


def lz77_decompress(tokens: List[Token]) -> bytes:
    """
    LZ77 解压：将 Token 序列还原为字节流。

    引用回拷的关键：当引用的距离 < 长度时，源区间与目标区间重叠，
    此时不能一次性拷贝（会读到还没写入的位置），必须逐字节循环拷贝，
    这样后面的字节会复制前面刚写好的字节，实现"自我复制"效果。
    这正是 LZ77 能高效压缩重复模式（如 "aaaaa..."）的原因。
    """
    if not tokens:
        return b''

    output: List[int] = []

    for tok in tokens:
        if tok.is_literal:
            output.append(tok.literal)
        else:
            dist = tok.distance
            length = tok.length
            src_start = len(output) - dist
            for i in range(length):
                output.append(output[src_start + i])

    return bytes(output)
