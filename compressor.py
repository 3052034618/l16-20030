"""
完整压缩引擎：LZ77 + 霍夫曼编码

流程：
  压缩: 原始字节 -> LZ77 Token 序列 -> 符号流编码 -> 霍夫曼熵编码 -> 输出
  解压: 压缩字节 -> 霍夫曼熵解码 -> 符号流还原 -> LZ77 Token -> 原始字节

符号流编码规则（将 Token 映射到整数符号，供霍夫曼编码）：
  - 字面量: 符号 0..255 直接对应字节值
  - 引用 token 分三步编码:
      1. 符号 256: 引用起始标记
      2. 符号 257 .. 257+255: 编码 (length - MIN_MATCH)，即 length=3 对应 257，length=258 对应 512
      3. distance 拆分为两个字节(高+低): 用 0..255 两个符号承载 distance (1..32768)

这样符号空间共 513 种 (0..512)，单个霍夫曼树即可覆盖。
"""

import struct
from typing import List

from lz77 import lz77_compress, lz77_decompress, Token, MIN_MATCH, WINDOW_SIZE, LOOKAHEAD_SIZE
from huffman import huffman_encode, huffman_decode

MAGIC = b'LZ77'
VERSION = 1

REF_MARK = 256
LEN_BASE = 257
MAX_SYMBOL = LEN_BASE + (LOOKAHEAD_SIZE - MIN_MATCH)


def tokens_to_symbols(tokens: List[Token]) -> List[int]:
    symbols: List[int] = []
    for tok in tokens:
        if tok.is_literal:
            symbols.append(tok.literal & 0xFF)
        else:
            length = tok.length
            distance = tok.distance
            symbols.append(REF_MARK)
            len_sym = LEN_BASE + (length - MIN_MATCH)
            symbols.append(len_sym)
            dist_hi = (distance >> 8) & 0xFF
            dist_lo = distance & 0xFF
            symbols.append(dist_hi)
            symbols.append(dist_lo)
    return symbols


def symbols_to_tokens(symbols: List[int]) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    n = len(symbols)
    while i < n:
        s = symbols[i]
        if s == REF_MARK:
            if i + 3 >= n:
                break
            len_sym = symbols[i + 1]
            dist_hi = symbols[i + 2]
            dist_lo = symbols[i + 3]
            length = (len_sym - LEN_BASE) + MIN_MATCH
            distance = (dist_hi << 8) | dist_lo
            tokens.append(Token(False, distance=distance, length=length))
            i += 4
        else:
            tokens.append(Token(True, literal=s & 0xFF))
            i += 1
    return tokens


def compress(data: bytes) -> bytes:
    if not data:
        return MAGIC + struct.pack('<HI', VERSION, 0)

    tokens = lz77_compress(data)
    symbols = tokens_to_symbols(tokens)
    huff_body = huffman_encode(symbols)

    original_len = len(data)
    header = MAGIC + struct.pack('<HI', VERSION, original_len)
    return header + huff_body


def decompress(data: bytes) -> bytes:
    if len(data) < len(MAGIC) + 6:
        raise ValueError("Compressed data too short")

    magic = data[:4]
    if magic != MAGIC:
        raise ValueError(f"Invalid magic: expected {MAGIC!r}, got {magic!r}")

    (version, original_len) = struct.unpack_from('<HI', data, 4)
    if version != VERSION:
        raise ValueError(f"Unsupported version: {version}")

    if original_len == 0:
        return b''

    huff_body = data[10:]
    symbols = huffman_decode(huff_body)
    tokens = symbols_to_tokens(symbols)
    result = lz77_decompress(tokens)

    if len(result) != original_len:
        raise ValueError(
            f"Decompressed length mismatch: expected {original_len}, got {len(result)}"
        )

    return result
