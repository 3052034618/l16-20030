"""
压缩引擎测试：验证压缩 -> 解压往返一致。
覆盖：LZ77 单独测试、霍夫曼单独测试、完整引擎测试。
"""

import os
import random
import sys
from io import BytesIO

from lz77 import (
    lz77_compress, lz77_decompress, Token,
    WINDOW_SIZE, LOOKAHEAD_SIZE, MIN_MATCH
)
from huffman import (
    huffman_encode, huffman_decode,
    build_tree, build_code_table, code_table_to_tree,
    encode_symbols, decode_symbols
)
from compressor import compress, decompress


def assert_eq(actual, expected, msg=""):
    if actual != expected:
        raise AssertionError(
            f"{msg}\nExpected ({len(expected)} bytes): {expected[:80]!r}...\n"
            f"Actual   ({len(actual)} bytes): {actual[:80]!r}..."
        )


def roundtrip(data: bytes, label: str):
    print(f"[TEST] {label}: {len(data)} bytes ... ", end="", flush=True)
    compressed = compress(data)
    restored = decompress(compressed)
    ratio = len(compressed) / len(data) * 100 if data else 0.0
    assert_eq(restored, data, f"roundtrip failed for {label}")
    print(f"OK  compressed={len(compressed)}B ({ratio:.1f}%)")


def test_lz77_basic():
    print("=== LZ77 Basic Tests ===")

    cases = [
        (b"", "empty"),
        (b"A", "single byte"),
        (b"ABCDE", "no match short"),
        (b"ABABABAB", "overlap copy abab"),
        (b"AAAAA" * 100, "run of As"),
        (b"ABCABCABCXYZXYZ", "repeated patterns"),
        (b"Hello, World! Hello, World!", "phrase repeat"),
    ]
    for data, label in cases:
        print(f"  LZ77 {label}: {len(data)}B ... ", end="", flush=True)
        tokens = lz77_compress(data)
        out = lz77_decompress(tokens)
        assert_eq(out, data, f"LZ77 {label}")
        print(f"OK  tokens={len(tokens)}")


def test_lz77_long_overlap():
    print("  LZ77 long overlap copy (distance < length) ... ", end="", flush=True)
    data = b"ABCD" * 200
    tokens = lz77_compress(data)
    has_ref = any(not t.is_literal and t.length > t.distance for t in tokens)
    out = lz77_decompress(tokens)
    assert_eq(out, data, "long overlap")
    print(f"OK overlap_ref_found={has_ref}")


def test_lz77_window_boundary():
    print("  LZ77 window boundary ... ", end="", flush=True)
    part1 = os.urandom(WINDOW_SIZE)
    part2 = part1[-100:] + b"extra_suffix"
    data = part1 + part2
    tokens = lz77_compress(data)
    out = lz77_decompress(tokens)
    assert_eq(out, data, "window boundary")
    print("OK")


def test_lz77_lookahead_max():
    print(f"  LZ77 max lookahead ({LOOKAHEAD_SIZE}) ... ", end="", flush=True)
    pattern = b"XYZ123" * 200
    anchor = b"START" + pattern
    data = anchor + pattern
    tokens = lz77_compress(data)
    out = lz77_decompress(tokens)
    assert_eq(out, data, "max lookahead")
    max_len = max((t.length for t in tokens if not t.is_literal), default=0)
    print(f"OK  max_match_len={max_len}")


def test_huffman_basic():
    print("=== Huffman Basic Tests ===")

    cases = [
        ([], "empty"),
        ([42], "single symbol"),
        ([0, 0, 0, 1, 1, 2], "small freq biased"),
        (list(range(256)), "all 8-bit values once"),
        ([0] * 1000 + [1] * 500 + [2] * 100, "highly biased"),
    ]
    for syms, label in cases:
        print(f"  Huff {label}: {len(syms)} syms ... ", end="", flush=True)
        encoded = huffman_encode(syms)
        decoded = huffman_decode(encoded)
        if decoded != syms:
            raise AssertionError(
                f"Huff {label} mismatch:\n"
                f"  expected len={len(syms)}, got len={len(decoded)}\n"
                f"  expected[:20]={syms[:20]}\n  got[:20]={decoded[:20]}"
            )
        ratio = len(encoded) / max(1, len(syms)) * 100
        print(f"OK  encoded={len(encoded)}B ({ratio:.1f}%)")


def test_huffman_tree_roundtrip():
    print("  Huff code_table <-> tree roundtrip ... ", end="", flush=True)
    random.seed(42)
    syms = [random.randint(0, 512) for _ in range(5000)]
    from collections import Counter
    freq = dict(Counter(syms))
    tree = build_tree(freq)
    ct1 = build_code_table(tree)
    tree2 = code_table_to_tree(ct1)
    ct2 = build_code_table(tree2)
    for s, (c1, b1) in ct1.items():
        c2, b2 = ct2.get(s, (None, None))
        assert b1 == b2 and c1 == c2, f"symbol {s}: {(c1,b1)} != {(c2,b2)}"
    encoded, total_bits = encode_symbols(syms, ct1)
    decoded = decode_symbols(encoded, total_bits, tree2)
    assert decoded == syms, "decode via rebuilt tree mismatch"
    print("OK")


def test_full_roundtrip_cases():
    print("=== Full Compressor Roundtrip ===")

    roundtrip(b"", "empty")
    roundtrip(b"\x00", "one zero byte")
    roundtrip(b"\x00" * 10000, "10K zero bytes")
    roundtrip(b"ab" * 5000, "ab repeated 10K")
    roundtrip(b"The quick brown fox jumps over the lazy dog. " * 100, "text repeated")

    random.seed(123)
    roundtrip(os.urandom(100), "100 random bytes (incompressible)")
    roundtrip(os.urandom(1024), "1K random bytes")

    print("  structured data ... ", end="", flush=True)
    buf = BytesIO()
    for i in range(1000):
        tag = bytes([i & 0xFF]) * random.randint(3, 50)
        buf.write(tag)
    data = buf.getvalue()
    roundtrip(data, "structured run-length-like")

    print("  large (64KB+) with repetitions ... ", end="", flush=True)
    base = b"0123456789ABCDEF" * 1024
    data = base + base[::-1] + base
    roundtrip(data, "64KB+ repetitions")

    print("  near window-size match ... ", end="", flush=True)
    head = os.urandom(WINDOW_SIZE - 50)
    tail = head[-200:] + b"END"
    data = head + tail
    roundtrip(data, "near window match")

    print("  overlapping reference cascade ... ", end="", flush=True)
    s = b"abc"
    for _ in range(10):
        s = s + s
    roundtrip(s, "exponential dup cascade")


def test_header_validation():
    print("=== Header Validation ===")
    try:
        decompress(b"bad!")
    except ValueError as e:
        print(f"  short data rejected: OK ({e})")
    try:
        decompress(b"NOT!" + b"\x00" * 100)
    except ValueError as e:
        print(f"  bad magic rejected: OK ({e})")

    data = b"test header check"
    comp = bytearray(compress(data))
    comp[4] ^= 0xFF
    try:
        decompress(bytes(comp))
    except ValueError as e:
        print(f"  bad version rejected: OK ({e})")


def main():
    test_lz77_basic()
    test_lz77_long_overlap()
    test_lz77_window_boundary()
    test_lz77_lookahead_max()
    test_huffman_basic()
    test_huffman_tree_roundtrip()
    test_full_roundtrip_cases()
    test_header_validation()
    print("\nALL TESTS PASSED ✓")


if __name__ == "__main__":
    main()
