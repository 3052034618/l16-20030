"""
霍夫曼编码与解码模块

核心概念：
- 最优前缀码 (Optimal Prefix Code): 根据符号出现频率构建，高频符号短码、低频符号长码，
  且任意码字不是另一码字的前缀，保证唯一可解。
- 霍夫曼树构建: 使用优先队列（最小堆），每次合并两个最小频率的节点，自底向上构造。
- 码表存储: 将符号到码字的映射表（或等价的树结构）随压缩数据一起存储，解压时重建。
"""

import heapq
import struct
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import Counter


@dataclass(order=True)
class HuffmanNode:
    freq: int
    symbol: Optional[int] = field(default=None, compare=False)
    left: Optional['HuffmanNode'] = field(default=None, compare=False)
    right: Optional['HuffmanNode'] = field(default=None, compare=False)

    def is_leaf(self) -> bool:
        return self.symbol is not None


def build_tree(freq: Dict[int, int]) -> Optional[HuffmanNode]:
    if not freq:
        return None
    if len(freq) == 1:
        sym = next(iter(freq))
        return HuffmanNode(freq=freq[sym], symbol=sym)
    heap: List[HuffmanNode] = []
    for sym, f in freq.items():
        heapq.heappush(heap, HuffmanNode(freq=f, symbol=sym))
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        merged = HuffmanNode(freq=a.freq + b.freq, left=a, right=b)
        heapq.heappush(heap, merged)
    return heap[0]


def build_code_table(root: HuffmanNode) -> Dict[int, Tuple[int, int]]:
    table: Dict[int, Tuple[int, int]] = {}

    def traverse(node: HuffmanNode, code: int, bits: int):
        if node.is_leaf():
            table[node.symbol] = (code, bits)
            return
        if node.left:
            traverse(node.left, (code << 1) | 0, bits + 1)
        if node.right:
            traverse(node.right, (code << 1) | 1, bits + 1)

    if root and root.is_leaf():
        table[root.symbol] = (0, 1)
    elif root:
        traverse(root, 0, 0)
    return table


def encode_symbols(symbols: List[int], code_table: Dict[int, Tuple[int, int]]) -> Tuple[bytes, int]:
    """
    对符号序列编码，返回 (编码后的字节数据, 总比特数)
    """
    output: List[int] = []
    current_byte = 0
    bits_filled = 0
    total_bits = 0

    for sym in symbols:
        code, bits = code_table[sym]
        total_bits += bits

        code_bits_left = bits
        while code_bits_left > 0:
            space_in_byte = 8 - bits_filled
            take = min(code_bits_left, space_in_byte)

            shift = code_bits_left - take
            partial = (code >> shift) & ((1 << take) - 1)

            current_byte = (current_byte << take) | partial
            bits_filled += take
            code_bits_left -= take

            if bits_filled == 8:
                output.append(current_byte)
                current_byte = 0
                bits_filled = 0

    if bits_filled > 0:
        current_byte <<= (8 - bits_filled)
        output.append(current_byte)

    return bytes(output), total_bits


def decode_symbols(data: bytes, total_bits: int, root: HuffmanNode) -> List[int]:
    """
    根据霍夫曼树从比特流解码符号序列
    """
    symbols: List[int] = []

    if root.is_leaf():
        sym = root.symbol
        return [sym] * total_bits

    node = root
    bits_read = 0
    i = 0
    n = len(data)

    while bits_read < total_bits and i < n:
        byte = data[i]
        for bit_pos in range(8):
            if bits_read >= total_bits:
                break
            bit = (byte >> (7 - bit_pos)) & 1
            bits_read += 1

            if bit == 0:
                node = node.left
            else:
                node = node.right

            if node.is_leaf():
                symbols.append(node.symbol)
                node = root
        i += 1

    return symbols


def serialize_code_table(code_table: Dict[int, Tuple[int, int]]) -> bytes:
    """
    将码表序列化为二进制格式，随压缩数据一起存储。

    格式:
      - 4字节: 条目数 N
      - 每个条目 4+4+4 = 12 字节:
          symbol (4B), code (4B), bits (4B)
    """
    N = len(code_table)
    parts: List[bytes] = [struct.pack('<I', N)]
    for sym, (code, bits) in code_table.items():
        parts.append(struct.pack('<III', sym & 0xFFFFFFFF,
                                 code & 0xFFFFFFFF,
                                 bits & 0xFFFFFFFF))
    return b''.join(parts)


def deserialize_code_table(data: bytes, offset: int) -> Tuple[Dict[int, Tuple[int, int]], int]:
    """从字节流的 offset 处反序列化码表，返回 (code_table, 新的offset)"""
    (N,) = struct.unpack_from('<I', data, offset)
    offset += 4
    table: Dict[int, Tuple[int, int]] = {}
    for _ in range(N):
        sym, code, bits = struct.unpack_from('<III', data, offset)
        offset += 12
        if sym >= 0x80000000:
            sym -= 0x100000000
        table[sym] = (code, bits)
    return table, offset


def code_table_to_tree(code_table: Dict[int, Tuple[int, int]]) -> HuffmanNode:
    """从码表反向构建霍夫曼树（用于解码）"""
    if len(code_table) == 1:
        sym = next(iter(code_table))
        return HuffmanNode(freq=0, symbol=sym)

    root = HuffmanNode(freq=0)
    for sym, (code, bits) in code_table.items():
        node = root
        for b in range(bits - 1, -1, -1):
            bit = (code >> b) & 1
            if bit == 0:
                if not node.left:
                    node.left = HuffmanNode(freq=0)
                node = node.left
            else:
                if not node.right:
                    node.right = HuffmanNode(freq=0)
                node = node.right
        node.symbol = sym
    return root


def huffman_encode(symbols: List[int]) -> bytes:
    """完整的霍夫曼编码流程：统计频率 -> 建树 -> 编码 -> 序列化码表+数据"""
    if not symbols:
        return struct.pack('<I', 0)

    freq = dict(Counter(symbols))
    tree = build_tree(freq)
    code_table = build_code_table(tree)

    encoded_data, total_bits = encode_symbols(symbols, code_table)

    header = serialize_code_table(code_table)
    result = header + struct.pack('<Q', total_bits) + encoded_data
    return result


def huffman_decode(data: bytes) -> List[int]:
    """完整的霍夫曼解码流程：反序列化码表 -> 重建树 -> 解码数据"""
    if len(data) < 4:
        return []
    (N,) = struct.unpack_from('<I', data, 0)
    if N == 0:
        return []

    code_table, offset = deserialize_code_table(data, 0)
    (total_bits,) = struct.unpack_from('<Q', data, offset)
    offset += 8
    encoded_body = data[offset:]

    tree = code_table_to_tree(code_table)
    return decode_symbols(encoded_body, total_bits, tree)
