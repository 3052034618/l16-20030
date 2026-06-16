"""
规范霍夫曼编码 (Canonical Huffman) 模块

为什么选规范霍夫曼（Canonical）而不是直接存 (symbol, code, bits)：
  1. 码长 (code length) 比完整码字更紧凑、更鲁棒
  2. 码字完全由码长按规则重建，避免存码字时发生位宽/字节序不一致
  3. 单符号、全零、极端偏斜等边界情况下表现稳定

规范码重建规则：
  - 按 码长升序 → 符号值升序 对所有出现的符号排序
  - 第一个符号码字 = 0（补齐到其码长）
  - 后续符号：前一个码字 +1，然后左移补齐到当前码长
  - 保证前缀性质，且等价于原霍夫曼树的带权外部路径长度

符号空间固定为 MAX_SYMBOL_SPACE = 513 (0..512)，覆盖：
  - 0..255: 字面量字节
  - 256:    引用起始标记
  - 257..512: length-MIN_MATCH (共256档，对应 MIN_MATCH..LOOKAHEAD_SIZE)
  - distance 拆成 hi/lo 两个字节，走 0..255 字面量符号
"""

import heapq
import struct
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import Counter

MAX_SYMBOL_SPACE = 513
MAX_CODE_BITS = 24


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


def _tree_to_code_lengths(root: HuffmanNode) -> Dict[int, int]:
    lengths: Dict[int, int] = {}

    def _limit(bits: int) -> int:
        return min(bits, MAX_CODE_BITS)

    def traverse(node: HuffmanNode, bits: int):
        if node.is_leaf():
            lengths[node.symbol] = _limit(bits) if bits > 0 else 1
            return
        if node.left:
            traverse(node.left, bits + 1)
        if node.right:
            traverse(node.right, bits + 1)

    if root.is_leaf():
        lengths[root.symbol] = 1
    else:
        traverse(root, 0)
    return lengths


def _lengths_to_canonical_codes(lengths: Dict[int, int]) -> Dict[int, Tuple[int, int]]:
    """
    按规范霍夫曼规则，从码长重建每个符号的 (code, bits)。

    正确算法：
      1. 按 码长升序 分组
      2. 当前 code 从 0 开始
      3. 进入每组前，code 左移 `当前码长 - 上一组码长` 位（首次进入时上一组视为0）
      4. 组内按符号值升序依次分配 code, code+1, ...
    这样保证前缀性质，不受码长是否连续影响。
    """
    if not lengths:
        return {}

    by_len: Dict[int, List[int]] = {}
    for sym, bl in lengths.items():
        by_len.setdefault(bl, []).append(sym)

    code_table: Dict[int, Tuple[int, int]] = {}
    code = 0
    prev_bl = 0
    for bl in sorted(by_len.keys()):
        if prev_bl > 0:
            code <<= (bl - prev_bl)
        syms = sorted(by_len[bl])
        for sym in syms:
            code_table[sym] = (code, bl)
            code += 1
        prev_bl = bl
    return code_table


def compute_canonical_code_table(freq: Dict[int, int]) -> Dict[int, Tuple[int, int]]:
    """由频率 → 霍夫曼树 → 码长 → 规范码字。对外主入口。"""
    if not freq:
        return {}
    tree = build_tree(freq)
    if tree is None:
        return {}
    lengths = _tree_to_code_lengths(tree)
    return _lengths_to_canonical_codes(lengths)


def _pack_code_lengths(lengths: Dict[int, int]) -> bytes:
    """
    序列化码长表：
      - 2B: 符号空间大小 (固定 MAX_SYMBOL_SPACE)
      - 对每个 0..MAX_SYMBOL_SPACE-1 符号：
          1B 码长 (0 表示该符号未出现)
    这是最稳定、最易校验的存储方式，不怕任何频率分布。
    """
    buf = bytearray()
    buf += struct.pack('<H', MAX_SYMBOL_SPACE)
    for sym in range(MAX_SYMBOL_SPACE):
        bl = lengths.get(sym, 0)
        if bl > 255:
            bl = 255
        buf.append(bl)
    return bytes(buf)


def _unpack_code_lengths(data: bytes, offset: int) -> Tuple[Dict[int, int], int]:
    (space_size,) = struct.unpack_from('<H', data, offset)
    offset += 2
    if space_size != MAX_SYMBOL_SPACE:
        raise ValueError(f"Unexpected symbol space size: {space_size}, "
                         f"expected {MAX_SYMBOL_SPACE}")
    lengths: Dict[int, int] = {}
    end = offset + MAX_SYMBOL_SPACE
    if end > len(data):
        raise ValueError("Truncated code-length table")
    for sym in range(MAX_SYMBOL_SPACE):
        bl = data[offset + sym]
        if bl > 0:
            lengths[sym] = bl
    if not lengths:
        raise ValueError("Empty Huffman code table")
    return lengths, end


def _lengths_to_decode_tree(lengths: Dict[int, int]) -> HuffmanNode:
    """由码长（按规范霍夫曼规则）重建解码用霍夫曼树。"""
    code_table = _lengths_to_canonical_codes(lengths)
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


class BitWriter:
    __slots__ = ('_buf', '_byte', '_bits')

    def __init__(self):
        self._buf: List[int] = []
        self._byte = 0
        self._bits = 0

    def write(self, value: int, bits: int):
        if bits <= 0:
            return
        mask = (1 << bits) - 1
        value &= mask
        remaining = bits
        while remaining > 0:
            free = 8 - self._bits
            take = min(remaining, free)
            shift = remaining - take
            part = (value >> shift) & ((1 << take) - 1)
            self._byte = (self._byte << take) | part
            self._bits += take
            remaining -= take
            if self._bits == 8:
                self._buf.append(self._byte)
                self._byte = 0
                self._bits = 0

    def finish(self) -> Tuple[bytes, int]:
        total_bits = len(self._buf) * 8 + self._bits
        if self._bits > 0:
            self._byte <<= (8 - self._bits)
            self._buf.append(self._byte)
            self._byte = 0
            self._bits = 0
        return bytes(self._buf), total_bits


class BitReader:
    def __init__(self, data: bytes, total_bits: int):
        self._data = data
        self._total = total_bits
        self._pos = 0
        self._bit = 0

    def read(self) -> Optional[int]:
        if self._pos * 8 + self._bit >= self._total:
            return None
        byte = self._data[self._pos]
        value = (byte >> (7 - self._bit)) & 1
        self._bit += 1
        if self._bit == 8:
            self._bit = 0
            self._pos += 1
        return value


def huffman_encode_block(symbols: List[int]) -> bytes:
    """
    编码一个符号块（对应 LZ77 一块的 token 符号流）。
    块内格式：
      [码长表 (2 + MAX_SYMBOL_SPACE 字节)]
      [总比特数 total_bits (8B, little-endian)]
      [比特流字节 ...]
    """
    if not symbols:
        header = struct.pack('<H', MAX_SYMBOL_SPACE)
        header += b'\x00' * MAX_SYMBOL_SPACE
        header += struct.pack('<Q', 0)
        return header

    freq = dict(Counter(symbols))
    tree = build_tree(freq)
    lengths = _tree_to_code_lengths(tree)
    code_table = _lengths_to_canonical_codes(lengths)

    bw = BitWriter()
    for sym in symbols:
        code, bits = code_table[sym]
        bw.write(code, bits)
    bitstream, total_bits = bw.finish()

    header = _pack_code_lengths(lengths)
    header += struct.pack('<Q', total_bits)
    return header + bitstream


def huffman_decode_block(data: bytes, offset: int) -> Tuple[List[int], int]:
    """
    从 data[offset:] 解码一个符号块。
    返回 (symbols, 新 offset)；解析失败抛出 ValueError。
    """
    if offset + 2 > len(data):
        raise ValueError("Truncated Huffman block header")

    (space_size,) = struct.unpack_from('<H', data, offset)
    if space_size == MAX_SYMBOL_SPACE:
        if offset + 2 + MAX_SYMBOL_SPACE > len(data):
            raise ValueError("Truncated code length table")
        all_zero = True
        for i in range(MAX_SYMBOL_SPACE):
            if data[offset + 2 + i] != 0:
                all_zero = False
                break
        if all_zero:
            if offset + 2 + MAX_SYMBOL_SPACE + 8 > len(data):
                raise ValueError("Truncated empty block total_bits")
            (total_bits,) = struct.unpack_from('<Q', data, offset + 2 + MAX_SYMBOL_SPACE)
            if total_bits != 0:
                raise ValueError("Empty code table but non-zero total_bits")
            return [], offset + 2 + MAX_SYMBOL_SPACE + 8

    lengths, after_lengths = _unpack_code_lengths(data, offset)
    if after_lengths + 8 > len(data):
        raise ValueError("Truncated total_bits field")
    (total_bits,) = struct.unpack_from('<Q', data, after_lengths)
    bitstream_start = after_lengths + 8

    tree = _lengths_to_decode_tree(lengths)

    if tree.is_leaf():
        sym = tree.symbol
        stream_bytes_needed = (total_bits + 7) // 8
        if bitstream_start + stream_bytes_needed > len(data) + 1:
            raise ValueError("Truncated bitstream for single-symbol case")
        symbols = [sym] * total_bits
        return symbols, bitstream_start + stream_bytes_needed

    stream_bytes_needed = (total_bits + 7) // 8
    if bitstream_start + stream_bytes_needed > len(data) + 1:
        raise ValueError("Truncated bitstream")
    bitstream = data[bitstream_start:bitstream_start + stream_bytes_needed]

    symbols: List[int] = []
    node = tree
    br = BitReader(bitstream, total_bits)
    while True:
        b = br.read()
        if b is None:
            break
        if b == 0:
            node = node.left
        else:
            node = node.right
        if node is None:
            raise ValueError("Invalid Huffman bitstream: fell off tree")
        if node.is_leaf():
            symbols.append(node.symbol)
            node = tree

    if node != tree:
        if node.is_leaf():
            pass

    return symbols, bitstream_start + stream_bytes_needed
