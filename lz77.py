"""
LZ77 压缩与解压模块

参数：
  WINDOW_SIZE    = 32768  滑动窗口大小（历史缓冲区）
  LOOKAHEAD_SIZE = 258    前瞻缓冲区大小（最大匹配长度）
  MIN_MATCH      = 3      最小匹配长度阈值
"""

from typing import List, Tuple

WINDOW_SIZE = 32768
LOOKAHEAD_SIZE = 258
MIN_MATCH = 3
HASH_BITS = 15
HASH_SIZE = 1 << HASH_BITS
HASH_MASK = HASH_SIZE - 1
MAX_CHAIN = 4096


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


class LZ77Encoder:
    """
    流式 LZ77 编码器。
    每次 feed() 喂入一块原始字节，内部保留跨块的滑动窗口历史和哈希链。
    finish() 后输出最终 token。
    """

    def __init__(self):
        self._buffer: bytearray = bytearray()
        self._pos: int = 0
        self._head: List[int] = [-1] * HASH_SIZE
        self._prev: List[int] = []
        self._tokens: List[Token] = []
        self._total_in: int = 0

    def _ensure_prev_capacity(self, n: int):
        cap = len(self._prev)
        if n > cap:
            extra = n - cap
            self._prev.extend([-1] * extra)

    def _advance_window(self):
        if self._pos > WINDOW_SIZE * 2:
            drop = self._pos - WINDOW_SIZE
            self._buffer = self._buffer[drop:]
            self._pos -= drop

            new_prev: List[int] = [-1] * len(self._buffer)
            for old_i in range(drop, len(self._prev)):
                new_i = old_i - drop
                if new_i >= 0 and new_i < len(new_prev):
                    p = self._prev[old_i]
                    new_prev[new_i] = p - drop if p >= drop else -1
            self._prev = new_prev

            for i in range(HASH_SIZE):
                if self._head[i] >= drop:
                    self._head[i] -= drop
                else:
                    self._head[i] = -1

    def feed(self, chunk: bytes) -> List[Token]:
        if not chunk:
            return []
        self._total_in += len(chunk)
        self._buffer.extend(chunk)
        self._ensure_prev_capacity(len(self._buffer))

        out_tokens: List[Token] = []
        n = len(self._buffer)

        while self._pos < n - (MIN_MATCH - 1):
            window_start = max(0, self._pos - WINDOW_SIZE)
            if self._pos + MIN_MATCH > n:
                break

            h = _hash3(bytes(self._buffer), self._pos)
            chain_pos = self._head[h]
            chain_count = 0

            best_len = 0
            best_dist = 0
            max_possible = min(LOOKAHEAD_SIZE, n - self._pos)

            while chain_pos != -1 and chain_count < MAX_CHAIN:
                if chain_pos < window_start:
                    break
                if self._buffer[chain_pos] == self._buffer[self._pos]:
                    ml = 1
                    while ml < max_possible:
                        if chain_pos + ml < self._pos:
                            if self._buffer[chain_pos + ml] != self._buffer[self._pos + ml]:
                                break
                        else:
                            if self._buffer[self._pos + (ml % (self._pos - chain_pos))] != self._buffer[self._pos + ml]:
                                break
                        ml += 1
                    if ml > best_len:
                        best_len = ml
                        best_dist = self._pos - chain_pos
                        if best_len == max_possible:
                            break
                chain_pos = self._prev[chain_pos]
                chain_count += 1

            if best_len >= MIN_MATCH:
                out_tokens.append(Token(False, distance=best_dist, length=best_len))
                for i in range(best_len):
                    p = self._pos + i
                    if p + MIN_MATCH <= n:
                        hh = _hash3(bytes(self._buffer), p)
                        self._prev[p] = self._head[hh]
                        self._head[hh] = p
                self._pos += best_len
            else:
                out_tokens.append(Token(True, literal=self._buffer[self._pos]))
                if self._pos + MIN_MATCH <= n:
                    hh = _hash3(bytes(self._buffer), self._pos)
                    self._prev[self._pos] = self._head[hh]
                    self._head[hh] = self._pos
                self._pos += 1

            if self._pos > WINDOW_SIZE * 2:
                self._advance_window()
                n = len(self._buffer)

        self._tokens.extend(out_tokens)
        return out_tokens

    def finish(self) -> List[Token]:
        tail_tokens: List[Token] = []
        n = len(self._buffer)
        while self._pos < n:
            tail_tokens.append(Token(True, literal=self._buffer[self._pos]))
            self._pos += 1
        self._tokens.extend(tail_tokens)
        return tail_tokens

    @property
    def total_input_bytes(self) -> int:
        return self._total_in


class LZ77Decoder:
    """
    流式 LZ77 解码器。
    每次 feed() 喂入一批 token，返回已经"滑出窗口"、可安全写入输出的字节。
    内部仅保留最近 WINDOW_SIZE 字节历史用于回拷引用，内存恒定 ~32KB。
    finish() 返回窗口内剩余的所有字节（最后 flush）。
    """

    def __init__(self):
        self._window: bytearray = bytearray()
        self._total_flushed: int = 0

    def feed(self, tokens: List[Token]) -> bytes:
        if not tokens:
            return b''
        for tok in tokens:
            if tok.is_literal:
                self._window.append(tok.literal)
            else:
                dist = tok.distance
                length = tok.length
                if dist <= 0 or dist > len(self._window):
                    raise ValueError(
                        f"Invalid LZ77 reference: distance={dist}, "
                        f"window_len={len(self._window)}"
                    )
                if length <= 0 or length > LOOKAHEAD_SIZE:
                    raise ValueError(f"Invalid LZ77 reference length: {length}")
                src_start = len(self._window) - dist
                for i in range(length):
                    self._window.append(self._window[src_start + i])

        if len(self._window) > WINDOW_SIZE:
            drop = len(self._window) - WINDOW_SIZE
            out = bytes(self._window[:drop])
            self._window = self._window[drop:]
            self._total_flushed += drop
            return out
        return b''

    def finish(self) -> bytes:
        out = bytes(self._window)
        self._total_flushed += len(self._window)
        self._window = bytearray()
        return out

    @property
    def total_output_bytes(self) -> int:
        return self._total_flushed + len(self._window)


def lz77_compress(data: bytes) -> List[Token]:
    enc = LZ77Encoder()
    enc.feed(data)
    enc.finish()
    return enc._tokens


def lz77_decompress(tokens: List[Token]) -> bytes:
    dec = LZ77Decoder()
    out = bytearray()
    out.extend(dec.feed(tokens))
    out.extend(dec.finish())
    return bytes(out)
