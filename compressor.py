"""
完整压缩引擎：LZ77 + 规范霍夫曼编码

压缩流格式（Version 2，分块结构）：

  +------------------ 文件头 -----------------+
  | MAGIC                4 bytes  "LZ77"
  | VERSION              2 bytes  uint16 LE = 2
  | FLAGS                1 byte   保留 = 0
  | ORIGINAL_SIZE        8 bytes  uint64 LE，原始文件总字节数
  | CHUNK_COUNT          4 bytes  uint32 LE，分块数
  +----------------- 每块 chunk header ---------------+
  |   ORIGINAL_CHUNK_SIZE  4 bytes  uint32 LE 块原始大小
  |   COMPRESSED_CHUNK_SIZE 4 bytes uint32 LE 块压缩后大小
  +---------------- 压缩块数据 ----------------+
  |  霍夫曼块 (码长表 + total_bits + 比特流)
  +--------------------------------------------+
"""

import os
import struct
import io
from typing import List, Tuple, Optional, BinaryIO, Callable

from lz77 import (
    LZ77Encoder, LZ77Decoder, Token,
    MIN_MATCH, WINDOW_SIZE, LOOKAHEAD_SIZE,
    lz77_compress, lz77_decompress,
)
from huffman import huffman_encode_block, huffman_decode_block

MAGIC = b'LZ77'
VERSION = 2
FLAGS = 0
CHUNK_SIZE = 1024 * 1024

REF_MARK = 256
LEN_BASE = 257
MAX_LEN_SYMBOL = LEN_BASE + (LOOKAHEAD_SIZE - MIN_MATCH)

MAX_SYMBOL_SPACE = 513

ProgressCB = Optional[Callable[[str, int], None]]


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
        if s < 0 or s >= MAX_SYMBOL_SPACE:
            raise ValueError(f"Invalid symbol value: {s}")
        if s == REF_MARK:
            if i + 3 >= n:
                raise ValueError("Truncated reference in symbol stream")
            len_sym = symbols[i + 1]
            if not (LEN_BASE <= len_sym <= MAX_LEN_SYMBOL):
                raise ValueError(f"Invalid length symbol: {len_sym}")
            dist_hi = symbols[i + 2]
            dist_lo = symbols[i + 3]
            if not (0 <= dist_hi <= 0xFF) or not (0 <= dist_lo <= 0xFF):
                raise ValueError(f"Invalid distance bytes: {dist_hi}, {dist_lo}")
            length = (len_sym - LEN_BASE) + MIN_MATCH
            distance = (dist_hi << 8) | dist_lo
            if distance <= 0 or distance > WINDOW_SIZE:
                raise ValueError(f"Invalid distance: {distance}")
            if length < MIN_MATCH or length > LOOKAHEAD_SIZE:
                raise ValueError(f"Invalid length: {length}")
            tokens.append(Token(False, distance=distance, length=length))
            i += 4
        else:
            tokens.append(Token(True, literal=s & 0xFF))
            i += 1
    return tokens


_FILE_HEADER_FMT = '<4sHBQI'
_FILE_HEADER_SIZE = struct.calcsize(_FILE_HEADER_FMT)
_CHUNK_HEADER_FMT = '<II'
_CHUNK_HEADER_SIZE = struct.calcsize(_CHUNK_HEADER_FMT)


def _write_file_header(out: BinaryIO, original_size: int, chunk_count: int):
    out.write(struct.pack(_FILE_HEADER_FMT, MAGIC, VERSION, FLAGS, original_size, chunk_count))


def _read_file_header(inp: BinaryIO) -> Tuple[int, int]:
    header = inp.read(_FILE_HEADER_SIZE)
    if len(header) < _FILE_HEADER_SIZE:
        raise ValueError("Compressed file too short")
    magic, version, flags, original_size, chunk_count = struct.unpack(_FILE_HEADER_FMT, header)
    if magic != MAGIC:
        raise ValueError(f"Invalid magic: expected {MAGIC!r}, got {magic!r}")
    if version != VERSION:
        raise ValueError(f"Unsupported version: {version}, expected {VERSION}")
    if flags != 0:
        raise ValueError(f"Unsupported flags: {flags}")
    if chunk_count < 0 or chunk_count > 10_000_000:
        raise ValueError(f"Invalid chunk count: {chunk_count}")
    return original_size, chunk_count


def _chunk_generator(inp: BinaryIO, chunk_size: int = CHUNK_SIZE):
    while True:
        chunk = inp.read(chunk_size)
        if not chunk:
            break
        yield chunk


def _tokens_byte_count(tokens: List[Token]) -> int:
    n = 0
    for tok in tokens:
        if tok.is_literal:
            n += 1
        else:
            n += tok.length
    return n


def compress_stream(src: BinaryIO, dst: BinaryIO,
                    chunk_size: int = CHUNK_SIZE,
                    progress_callback: ProgressCB = None) -> Tuple[int, int]:
    lz77_enc = LZ77Encoder()
    chunk_count = 0

    dst.write(b'\x00' * _FILE_HEADER_SIZE)

    for raw_chunk in _chunk_generator(src, chunk_size):
        tokens = lz77_enc.feed(raw_chunk)
        if progress_callback:
            progress_callback('read', len(raw_chunk))
        if tokens:
            orig_size = _tokens_byte_count(tokens)
            symbols = tokens_to_symbols(tokens)
            huff_block = huffman_encode_block(symbols)
            dst.write(struct.pack(_CHUNK_HEADER_FMT, orig_size, len(huff_block)))
            dst.write(huff_block)
            chunk_count += 1

    tail_tokens = lz77_enc.finish()
    if tail_tokens:
        orig_size = _tokens_byte_count(tail_tokens)
        tail_symbols = tokens_to_symbols(tail_tokens)
        tail_huff = huffman_encode_block(tail_symbols)
        dst.write(struct.pack(_CHUNK_HEADER_FMT, orig_size, len(tail_huff)))
        dst.write(tail_huff)
        chunk_count += 1

    original_size_final = lz77_enc.total_input_bytes
    compressed_size = dst.tell()

    dst.seek(0)
    _write_file_header(dst, original_size_final, chunk_count)
    dst.seek(0, os.SEEK_END)

    return original_size_final, compressed_size


def decompress_stream(src: BinaryIO, dst: BinaryIO,
                      progress_callback: ProgressCB = None) -> Tuple[int, int]:
    original_size, chunk_count = _read_file_header(src)

    lz77_dec = LZ77Decoder()
    total_orig_from_chunks = 0

    for idx in range(chunk_count):
        hdr = src.read(_CHUNK_HEADER_SIZE)
        if len(hdr) < _CHUNK_HEADER_SIZE:
            raise ValueError(f"Truncated chunk header at block {idx}")
        expected_orig_size, comp_size = struct.unpack(_CHUNK_HEADER_FMT, hdr)
        if comp_size <= 0 or comp_size > 1024 * 1024 * 1024:
            raise ValueError(f"Invalid compressed chunk size at block {idx}: {comp_size}")
        if expected_orig_size < 0 or expected_orig_size > 1024 * 1024 * 1024:
            raise ValueError(f"Invalid original chunk size at block {idx}: {expected_orig_size}")
        total_orig_from_chunks += expected_orig_size

        huff_block = src.read(comp_size)
        if len(huff_block) < comp_size:
            raise ValueError(f"Truncated compressed block {idx} (expected {comp_size}B, got {len(huff_block)}B)")

        before = lz77_dec.total_output_bytes
        symbols, consumed = huffman_decode_block(huff_block, 0)
        if consumed != comp_size:
            raise ValueError(
                f"Block {idx} size mismatch: header says {comp_size}B, "
                f"huffman decoder consumed {consumed}B"
            )
        tokens = symbols_to_tokens(symbols)
        out_bytes = lz77_dec.feed(tokens)
        after = lz77_dec.total_output_bytes

        chunk_produced = after - before
        if chunk_produced != expected_orig_size:
            raise ValueError(
                f"Block {idx} original size mismatch: "
                f"header says {expected_orig_size}B, produced {chunk_produced}B"
            )

        if out_bytes:
            dst.write(out_bytes)
        if progress_callback:
            progress_callback('write', expected_orig_size)

    tail = lz77_dec.finish()
    if tail:
        dst.write(tail)

    total_out = lz77_dec.total_output_bytes

    if total_orig_from_chunks != original_size:
        raise ValueError(
            f"Total original size mismatch: file header says {original_size}B, "
            f"sum of chunk headers says {total_orig_from_chunks}B"
        )

    if total_out != original_size:
        raise ValueError(
            f"Decompressed length mismatch: expected {original_size}B, got {total_out}B"
        )

    leftover = src.read(1)
    if leftover:
        raise ValueError(
            f"Trailing garbage after compressed data: unexpected {len(leftover)}+ extra bytes"
        )

    return original_size, total_out


def compress_bytes(data: bytes) -> bytes:
    src = io.BytesIO(data)
    dst = io.BytesIO()
    compress_stream(src, dst)
    return dst.getvalue()


def decompress_bytes(data: bytes) -> bytes:
    src = io.BytesIO(data)
    dst = io.BytesIO()
    decompress_stream(src, dst)
    return dst.getvalue()


def compress_file(src_path: str, dst_path: str,
                  chunk_size: int = CHUNK_SIZE,
                  progress_callback: ProgressCB = None) -> Tuple[int, int]:
    with open(src_path, 'rb') as src, open(dst_path, 'wb') as dst:
        return compress_stream(src, dst, chunk_size=chunk_size,
                               progress_callback=progress_callback)


def decompress_file(src_path: str, dst_path: str,
                    progress_callback: ProgressCB = None) -> Tuple[int, int]:
    with open(src_path, 'rb') as src, open(dst_path, 'wb') as dst:
        return decompress_stream(src, dst, progress_callback=progress_callback)
