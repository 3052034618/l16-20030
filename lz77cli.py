"""
LZ77 + 霍夫曼压缩命令行工具

用法:
  python lz77cli.py c  <input> [<output>]          压缩
  python lz77cli.py d  <input> [<output>]          解压
  python lz77cli.py t  <input>                      往返测试(压+解, 内存比对)
  python lz77cli.py v  <compressed> <original>      校验: 解到临时文件, 比哈希
  python lz77cli.py i  <compressed>                 查看压缩文件信息

示例:
  python lz77cli.py c myfile.txt myfile.lz77
  python lz77cli.py d myfile.lz77 myfile.txt.restored
  python lz77cli.py v myfile.lz77 myfile.txt
"""

import os
import sys
import time
import argparse
import struct
import tempfile
import hashlib

from compressor import (
    compress_file, decompress_file,
    compress_bytes, decompress_bytes,
    MAGIC, VERSION, _FILE_HEADER_FMT, _FILE_HEADER_SIZE,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(64 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _human(n: float, suffix: str = 'B') -> str:
    for unit in ('', 'K', 'M', 'G', 'T'):
        if abs(n) < 1024.0:
            return f"{n:.2f} {unit}{suffix}"
        n /= 1024.0
    return f"{n:.2f} P{suffix}"


def cmd_compress(args):
    src = args.input
    if not os.path.isfile(src):
        print(f"error: input file not found: {src}", file=sys.stderr)
        return 2
    dst = args.output
    if not dst:
        dst = src + '.lz77'
    if os.path.abspath(os.path.normcase(src)) == os.path.abspath(os.path.normcase(dst)):
        print("error: input and output are the same file", file=sys.stderr)
        return 2

    t0 = time.time()
    original_size, compressed_size = compress_file(src, dst)
    dt = time.time() - t0

    ratio = compressed_size / original_size * 100 if original_size else 0
    speed = original_size / dt if dt > 0 else float('inf')
    print(f"[压缩完成]")
    print(f"  原始大小:    {_human(original_size)}  ({original_size} bytes)")
    print(f"  压缩后大小:  {_human(compressed_size)}  ({compressed_size} bytes)")
    print(f"  压缩率:      {ratio:.2f}%")
    print(f"  耗时:        {dt:.3f} s")
    print(f"  吞吐:        {_human(speed)}/s")
    return 0


def cmd_decompress(args):
    src = args.input
    if not os.path.isfile(src):
        print(f"error: input file not found: {src}", file=sys.stderr)
        return 2
    dst = args.output
    if not dst:
        base = src
        if base.lower().endswith('.lz77'):
            base = base[:-5]
        dst = base + '.restored'
    if os.path.abspath(os.path.normcase(src)) == os.path.abspath(os.path.normcase(dst)):
        print("error: input and output are the same file", file=sys.stderr)
        return 2

    t0 = time.time()
    original_size, restored_size = decompress_file(src, dst)
    dt = time.time() - t0

    compressed_size = os.path.getsize(src)
    ratio = compressed_size / original_size * 100 if original_size else 0
    speed = original_size / dt if dt > 0 else float('inf')
    print(f"[解压完成]")
    print(f"  压缩文件:    {_human(compressed_size)}")
    print(f"  还原大小:    {_human(restored_size)}  ({restored_size} bytes)")
    print(f"  原始大小:    {original_size} bytes")
    print(f"  压缩率:      {ratio:.2f}%")
    print(f"  耗时:        {dt:.3f} s")
    print(f"  吞吐:        {_human(speed)}/s")
    return 0


def cmd_test(args):
    src = args.input
    if not os.path.isfile(src):
        print(f"error: input file not found: {src}", file=sys.stderr)
        return 2
    import tempfile, filecmp

    with open(src, 'rb') as f:
        original = f.read()

    t0 = time.time()
    compressed = compress_bytes(original)
    t_comp = time.time() - t0

    t0 = time.time()
    restored = decompress_bytes(compressed)
    t_decomp = time.time() - t0

    ratio = len(compressed) / len(original) * 100 if original else 0
    match = restored == original

    print(f"[往返测试]  {'PASS ✓' if match else 'FAIL ✗'}")
    print(f"  原始大小:    {_human(len(original))}")
    print(f"  压缩后大小:  {_human(len(compressed))}")
    print(f"  压缩率:      {ratio:.2f}%")
    print(f"  压缩耗时:    {t_comp:.3f} s  ({_human(len(original)/t_comp if t_comp > 0 else float('inf'))}/s)")
    print(f"  解压耗时:    {t_decomp:.3f} s  ({_human(len(original)/t_decomp if t_decomp > 0 else float('inf'))}/s)")

    if args.output:
        with open(args.output, 'wb') as f:
            f.write(compressed)
        print(f"  压缩文件已保存到: {args.output}")
    return 0 if match else 1


def cmd_info(args):
    src = args.input
    if not os.path.isfile(src):
        print(f"error: input file not found: {src}", file=sys.stderr)
        return 2

    with open(src, 'rb') as f:
        header = f.read(_FILE_HEADER_SIZE)
    if len(header) < _FILE_HEADER_SIZE:
        print("not a valid compressed file (too short)")
        return 1

    magic, version, flags, original_size, chunk_count = struct.unpack(_FILE_HEADER_FMT, header)
    compressed_size = os.path.getsize(src)

    if magic != MAGIC:
        print(f"not a valid LZ77 file: bad magic {magic!r}")
        return 1

    ratio = compressed_size / original_size * 100 if original_size else 0

    print(f"[压缩文件信息] {src}")
    print(f"  Magic:        {magic!r}")
    print(f"  Version:      {version}")
    print(f"  Flags:        {flags}")
    print(f"  分块数量:     {chunk_count}")
    print(f"  原始大小:     {_human(original_size)}  ({original_size} bytes)")
    print(f"  压缩后大小:   {_human(compressed_size)}  ({compressed_size} bytes)")
    print(f"  压缩率:       {ratio:.2f}%")
    return 0


def cmd_verify(args):
    compressed = args.compressed
    original = args.original
    if not os.path.isfile(compressed):
        print(f"error: compressed file not found: {compressed}", file=sys.stderr)
        return 2
    if not os.path.isfile(original):
        print(f"error: original file not found: {original}", file=sys.stderr)
        return 2

    orig_hash = _sha256_file(original)

    t0 = time.time()
    ok = True
    restored_hash = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name
        try:
            decompress_file(compressed, tmp_path)
            restored_hash = _sha256_file(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except Exception as e:
        ok = False
        err_msg = str(e)
    dt = time.time() - t0

    match = ok and (restored_hash == orig_hash)

    print(f"[校验结果]  {'PASS ✓' if match else 'FAIL ✗'}")
    print(f"  原文件:      {original}")
    print(f"  压缩包:      {compressed}")
    print(f"  原文件哈希:  {orig_hash}")
    if ok:
        print(f"  还原后哈希:  {restored_hash}")
    else:
        print(f"  还原后哈希:  (解压失败: {err_msg})")
    print(f"  耗时:        {dt:.3f} s")
    return 0 if match else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='lz77cli',
        description='LZ77 + 霍夫曼编码的字节流压缩工具',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    pc = sub.add_parser('c', help='压缩文件')
    pc.add_argument('input')
    pc.add_argument('output', nargs='?', default=None)
    pc.set_defaults(func=cmd_compress)

    pd = sub.add_parser('d', help='解压文件')
    pd.add_argument('input')
    pd.add_argument('output', nargs='?', default=None)
    pd.set_defaults(func=cmd_decompress)

    pt = sub.add_parser('t', help='往返测试(压缩+解压+内存一致性校验)')
    pt.add_argument('input')
    pt.add_argument('output', nargs='?', default=None)
    pt.set_defaults(func=cmd_test)

    pv = sub.add_parser('v', aliases=['verify'], help='校验压缩包: 解到临时文件, 与原文件比哈希')
    pv.add_argument('compressed')
    pv.add_argument('original')
    pv.set_defaults(func=cmd_verify)

    pi = sub.add_parser('i', help='查看压缩文件信息')
    pi.add_argument('input')
    pi.set_defaults(func=cmd_info)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
