"""
系统测试 + 基准测试

覆盖：空文件、极小文件、全零极端频率、单字节极端频率、大重复、随机不可压缩、
文本类、损坏压缩包拒绝、流式分块、CLI、多种分块大小、级联重叠引用、混合分布。
"""

import os
import sys
import io
import tempfile
import time
import random
import hashlib
import traceback
import struct

from compressor import (
    compress_bytes, decompress_bytes,
    compress_file, decompress_file,
    compress_stream, decompress_stream,
    _FILE_HEADER_SIZE,
)
import lz77cli


def _human(n, suffix='B'):
    for u in ('', 'K', 'M', 'G'):
        if abs(n) < 1024.0:
            return f"{n:.2f} {u}{suffix}"
        n /= 1024.0
    return f"{n:.2f} T{suffix}"


def _make_text_like(size):
    words = [b"hello ", b"the ", b"and ", b"of ", b"to ",
             b"is ", b"in ", b"for ", b"with ", b"that "]
    buf = bytearray()
    rng = random.Random(7)
    while len(buf) < size:
        w = words[rng.randint(0, len(words) - 1)]
        buf.extend(w)
    return bytes(buf[:size])


class TestSuite:
    def __init__(self):
        self.passed = 0
        self.failed = 0

    def run(self, name, fn):
        try:
            fn()
            self.passed += 1
            print(f"  [PASS] {name}")
        except AssertionError as e:
            self.failed += 1
            print(f"  [FAIL] {name}: {e}")
        except Exception as e:
            self.failed += 1
            print(f"  [FAIL] {name}: {type(e).__name__}: {e}")
            traceback.print_exc()

    def summary(self):
        print(f"\n测试结果: {self.passed} 通过, {self.failed} 失败")


def assert_eq(actual, expected, msg=""):
    if actual != expected:
        raise AssertionError(msg)


def test_roundtrip(data, label):
    c = compress_bytes(data)
    d = decompress_bytes(c)
    assert_eq(d, data,
              f"{label}: size orig={len(data)} restored={len(d)}")


def run():
    ts = TestSuite()
    print("=== 系统测试")

    def t_empty():
        test_roundtrip(b'', '空文件')

    def t_tiny():
        for sz in range(1, 17):
            test_roundtrip(bytes(range(sz)), f'极小 {sz}B')

    def t_zeros():
        for sz in (1, 64, 1024, 100_000):
            test_roundtrip(b'\x00' * sz, f'全零 {_human(sz)}')

    def t_single_byte():
        for bv in (0x42, 0xFF, 0x00, 0xAA):
            test_roundtrip(bytes([bv]) * 50000, f'单字节 0x{bv:02x} x 50K')

    def t_repeated():
        for pattern, sz in [(b'AB', 50_000), (b'Hello World!', 200_000)]:
            n = sz // len(pattern) + 1
            data = (pattern * n)[:sz]
            test_roundtrip(data, f'重复 {pattern!r} x {_human(sz)}')

    def t_random():
        random.seed(42)
        for sz in (512, 8192, 100_000):
            data = os.urandom(sz)
            test_roundtrip(data, f'随机 {_human(sz)}')

    def t_text():
        test_roundtrip(_make_text_like(200_000), '文本类 200K')

    def t_corrupt():
        good = compress_bytes(b'Hello World' * 100)
        refused = 0
        cases = [
            (b'', '空压缩流'),
            (b'XXXX', '错误magic'),
            (good[:5], '截断文件头'),
            (b'XXXX' + good[4:], 'magic被篡改'),
            (good[:-1], '数据尾部截断'),
            (good + b'\x00\x00\x00', '尾部追加垃圾'),
        ]

        import io as _io
        src = _io.BytesIO(good)
        data = bytearray(good)

        pos = _FILE_HEADER_SIZE + 4
        if len(data) > pos + 4:
            orig_size = struct.unpack('<I', data[pos:pos+4])[0]
            tampered = bytearray(data)
            struct.pack_into('<I', tampered, pos, orig_size + 1)
            cases.append((bytes(tampered), '块原始大小被改大'))

        pos = _FILE_HEADER_SIZE + 4
        if len(data) > pos + 8:
            comp_size = struct.unpack('<I', data[pos+4:pos+8])[0]
            tampered = bytearray(data)
            struct.pack_into('<I', tampered, pos + 4, comp_size + 10)
            cases.append((bytes(tampered), '块压缩大小被改大'))

        for corrupted, label in cases:
            try:
                decompress_bytes(corrupted)
                raise AssertionError(f"应当拒绝 [{label}]，但解压成功了")
            except (ValueError, IndexError, struct.error):
                refused += 1

        if refused != len(cases):
            raise AssertionError(f"只拒绝了 {refused}/{len(cases)} 个坏包")
        print(f"    (共 {len(cases)} 种损坏全部被正确拒绝)")

    def t_stream():
        data = _make_text_like(400_000)
        src = io.BytesIO(data)
        dst = io.BytesIO()
        compress_stream(src, dst, chunk_size=64 * 1024)
        compressed = dst.getvalue()
        src2 = io.BytesIO(compressed)
        dst2 = io.BytesIO()
        decompress_stream(src2, dst2)
        assert_eq(dst2.getvalue(), data, '流式往返失败')

    def t_file_api():
        with tempfile.TemporaryDirectory() as tmp:
            data = os.urandom(100_000)
            sp = os.path.join(tmp, 'orig.bin')
            cp = os.path.join(tmp, 'out.lz77')
            dp = os.path.join(tmp, 'restored.bin')
            with open(sp, 'wb') as f:
                f.write(data)
            compress_file(sp, cp)
            decompress_file(cp, dp)
            with open(dp, 'rb') as f:
                restored = f.read()
            assert_eq(restored, data, '文件API往返不一致')

    def t_chunks():
        data = (b'A' * 200_000) + os.urandom(50_000)
        for cs in (1024, 4096, 65536):
            src = io.BytesIO(data)
            dst = io.BytesIO()
            compress_stream(src, dst, chunk_size=cs)
            cmpd = dst.getvalue()
            src2 = io.BytesIO(cmpd)
            dst2 = io.BytesIO()
            decompress_stream(src2, dst2)
            assert_eq(dst2.getvalue(), data, f'chunk_size={cs}')

    def t_cascade():
        s = b"abc"
        for _ in range(12):
            s = s + s
        test_roundtrip(s, f'级联重叠 {_human(len(s))}')

    def t_mixed():
        data = bytearray()
        data.extend(b'\x00' * 2000)
        data.extend(os.urandom(500))
        data.extend(b'\xFF' * 5000)
        data.extend(_make_text_like(20000))
        data.extend(os.urandom(100))
        test_roundtrip(bytes(data), '混合极端分布')

    def t_cli():
        with tempfile.TemporaryDirectory() as tmp:
            data = _make_text_like(50_000)
            sp = os.path.join(tmp, 'sample.txt')
            cp = os.path.join(tmp, 'sample.lz77')
            dp = os.path.join(tmp, 'sample.restored')
            with open(sp, 'wb') as f:
                f.write(data)
            assert_eq(lz77cli.main(['c', sp, cp]), 0, 'CLI压缩')
            assert_eq(lz77cli.main(['i', cp]), 0, 'CLI info')
            assert_eq(lz77cli.main(['d', cp, dp]), 0, 'CLI解压')
            assert_eq(lz77cli.main(['v', cp, sp]), 0, 'CLI verify')
            assert_eq(lz77cli.main(['verify', cp, sp]), 0, 'CLI verify别名')
            with open(dp, 'rb') as f:
                restored = f.read()
            assert_eq(restored, data, 'CLI往返不一致')

    ts.run('空文件', t_empty)
    ts.run('极小文件', t_tiny)
    ts.run('全零极端频率', t_zeros)
    ts.run('单字节极端频率', t_single_byte)
    ts.run('重复模式', t_repeated)
    ts.run('随机不可压缩', t_random)
    ts.run('文本类', t_text)
    ts.run('损坏包被拒绝', t_corrupt)
    ts.run('流式I/O往返', t_stream)
    ts.run('文件API', t_file_api)
    ts.run('多种分块大小', t_chunks)
    ts.run('级联重叠引用', t_cascade)
    ts.run('混合极端分布', t_mixed)
    ts.run('CLI功能', t_cli)

    ts.summary()

    print("\n=== 基准测试")
    data_sets = [
        ('全零 1MB', lambda: b'\x00' * (1 * 1024 * 1024)),
        ('文本类 1MB', lambda: _make_text_like(1_000_000)),
        ('随机 500K', lambda: os.urandom(500_000)),
        ('重复 1MB', lambda: (b'Hello, World! ' * 100000)[:1_000_000]),
    ]
    for name, gen in data_sets:
        data = gen()
        t0 = time.time()
        c = compress_bytes(data)
        tc = time.time() - t0
        t0 = time.time()
        d = decompress_bytes(c)
        td = time.time() - t0
        assert_eq(d, data, '基准往返失败')
        ratio = len(c) / len(data) * 100
        cspeed = len(data) / tc if tc > 0 else 0
        dspeed = len(data) / td if td > 0 else 0
        print(f"  {name:20s}  压缩率 {ratio:6.2f}%  "
              f"压缩 {_human(cspeed)}/s  "
              f"解压 {_human(dspeed)}/s")


if __name__ == '__main__':
    run()
