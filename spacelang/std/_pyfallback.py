"""Pure-Python 1:1 semantic fallback for `spacelang.std` (Pyodide & Stage 0)."""

from __future__ import annotations

import bisect
import builtins
import math
import operator
from typing import Any, Iterable

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MASK = (1 << 64) - 1
_UNSET = object()


def _to_i64(val: Any) -> int:
    iv = operator.index(val)
    if iv < _I64_MIN or iv > _I64_MAX:
        raise OverflowError("integer exceeds 64-bit signed range")
    return int(iv)


def _to_u64(val: Any) -> int:
    iv = operator.index(val)
    if iv < 0:
        raise ValueError("expected a non-negative integer")
    if iv > _U64_MASK:
        raise OverflowError("integer exceeds 64-bit unsigned range")
    return int(iv)


def _to_u64_masked(val: Any) -> int:
    return int(operator.index(val)) & _U64_MASK


def _to_f64(val: Any) -> float:
    if isinstance(val, (str, bytes, bytearray)):
        raise TypeError(f"must be real number, not {type(val).__name__}")
    if isinstance(val, float):
        return val
    if isinstance(val, int):
        return float(val)
    dunder_float = getattr(type(val), "__float__", None)
    if dunder_float is not None:
        res = dunder_float(val)
        if not isinstance(res, float):
            raise TypeError(f"__float__ returned non-float (type {type(res).__name__})")
        return res
    dunder_index = getattr(type(val), "__index__", None)
    if dunder_index is not None:
        return float(operator.index(val))
    raise TypeError(f"must be real number, not {type(val).__name__}")


def _to_u8(val: Any) -> int:
    iv = _to_i64(val)
    if iv < 0 or iv > 255:
        raise ValueError("byte must be in range(0, 256)")
    return iv


def _check_not_exported(export_count: int) -> None:
    if export_count > 0:
        raise BufferError("Existing exports of data: object cannot be re-sized")


def _nan_safe_sort(items: list[float]) -> None:
    finite = [x for x in items if not math.isnan(x)]
    nans = [x for x in items if math.isnan(x)]
    finite.sort()
    items[:] = finite + nans


class _BaseTypedArray:
    _kind_name: str = ""
    _view_cls: type[_BaseTypedView]
    _coerce: Any
    _zero: Any

    def __init__(self, init: Any = _UNSET, fill_value: Any = _UNSET) -> None:
        self._data: list[Any] = []
        self._export_count: int = 0
        if init is _UNSET:
            if fill_value is not _UNSET:
                raise TypeError("fill value is only accepted when initializing with an integer length")
            return
        if not isinstance(init, bool) and getattr(type(init), "__index__", None) is not None:
            count = operator.index(init)
            if count < 0:
                raise ValueError("array length must be non-negative")
            fv = self._zero if fill_value is _UNSET else self._coerce(fill_value)
            self._data = [fv] * count
            return
        if fill_value is not _UNSET:
            raise TypeError("fill value is only accepted when initializing with an integer length")
        self.extend(init)

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, slice):
            out = type(self)()
            out._data = self._data[key]
            return out
        return self._data[operator.index(key)]

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, slice):
            incoming = [self._coerce(x) for x in value]
            start, stop, step = key.indices(len(self._data))
            slicelen = len(range(start, stop, step))
            if step != 1:
                if len(incoming) != slicelen:
                    raise ValueError("attempt to assign sequence of wrong size to extended slice")
                self._data[key] = incoming
                return
            if len(incoming) != slicelen:
                _check_not_exported(self._export_count)
            self._data[start:stop] = incoming
            return
        idx = operator.index(key)
        coerced = self._coerce(value)
        self._data[idx] = coerced

    def __eq__(self, other: object) -> Any:
        if isinstance(other, (type(self), self._view_cls)):
            other_list = other.to_list() if isinstance(other, _BaseTypedView) else other._data
            if len(self._data) != len(other_list):
                return False
            return all(a == b for a, b in zip(self._data, other_list))
        return NotImplemented

    def __repr__(self) -> str:
        n = len(self._data)
        shown = ", ".join(repr(x) for x in self._data[:16])
        if n > 16:
            shown += ", ..."
        return f"{self._kind_name}([{shown}])"

    def append(self, value: Any) -> None:
        val = self._coerce(value)
        _check_not_exported(self._export_count)
        self._data.append(val)

    def extend(self, iterable: Iterable[Any]) -> None:
        if iterable is self:
            staged = list(self._data)
        elif isinstance(iterable, _BaseTypedView) and iterable._owner is self:
            staged = iterable.to_list()
        else:
            staged = [self._coerce(x) for x in iterable]
        _check_not_exported(self._export_count)
        self._data.extend(staged)

    def pop(self, index: int = -1) -> Any:
        idx = operator.index(index)
        _check_not_exported(self._export_count)
        if not self._data:
            raise IndexError("pop from empty array")
        return self._data.pop(idx)

    def clear(self) -> None:
        _check_not_exported(self._export_count)
        self._data.clear()

    def resize(self, new_len: int, fill_value: Any = _UNSET) -> None:
        n = operator.index(new_len)
        if n < 0:
            raise ValueError("resize length must be non-negative")
        fv = self._zero if fill_value is _UNSET else self._coerce(fill_value)
        _check_not_exported(self._export_count)
        cur = len(self._data)
        if n < cur:
            del self._data[n:]
        elif n > cur:
            self._data.extend([fv] * (n - cur))

    def copy(self) -> Any:
        out = type(self)()
        out._data = list(self._data)
        return out

    def fill(self, value: Any) -> None:
        fv = self._coerce(value)
        self._data[:] = [fv] * len(self._data)

    def sort(self) -> None:
        if self._zero == 0.0 and isinstance(self._zero, float):
            _nan_safe_sort(self._data)
        else:
            self._data.sort()

    def to_list(self) -> list[Any]:
        return list(self._data)


class _BaseTypedView:
    _kind_name: str = ""
    _owner_cls: type[_BaseTypedArray]

    def __init__(self, owner: _BaseTypedArray, offset: int, length: int) -> None:
        self._owner = owner
        self._offset = offset
        self._length = length
        owner._export_count += 1

    def __del__(self) -> None:
        owner = getattr(self, "_owner", None)
        if owner is not None and owner._export_count > 0:
            owner._export_count -= 1
            self._owner = None  # type: ignore[assignment]

    def __len__(self) -> int:
        return self._length

    def __iter__(self):
        for i in range(self._length):
            yield self._owner._data[self._offset + i]

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, slice):
            out = self._owner_cls()
            out._data = self._owner._data[self._offset : self._offset + self._length][key]
            return out
        idx = operator.index(key)
        if idx < 0:
            idx += self._length
        if idx < 0 or idx >= self._length:
            raise IndexError("index out of range")
        return self._owner._data[self._offset + idx]

    def __setitem__(self, key: Any, value: Any) -> None:
        idx = operator.index(key)
        if idx < 0:
            idx += self._length
        if idx < 0 or idx >= self._length:
            raise IndexError("index out of range")
        self._owner._data[self._offset + idx] = self._owner._coerce(value)

    def __eq__(self, other: object) -> Any:
        if isinstance(other, (type(self), self._owner_cls)):
            left = self.to_list()
            other_list = other.to_list() if isinstance(other, _BaseTypedView) else other._data
            if len(left) != len(other_list):
                return False
            return all(a == b for a, b in zip(left, other_list))
        return NotImplemented

    def __repr__(self) -> str:
        items = self._owner._data[self._offset : self._offset + builtins.min(self._length, 16)]
        shown = ", ".join(repr(x) for x in items)
        if self._length > 16:
            shown += ", ..."
        return f"{self._kind_name}([{shown}])"

    def fill(self, value: Any) -> None:
        fv = self._owner._coerce(value)
        self._owner._data[self._offset : self._offset + self._length] = [fv] * self._length

    def sort(self) -> None:
        sl = self._owner._data[self._offset : self._offset + self._length]
        if isinstance(self._owner._zero, float):
            _nan_safe_sort(sl)
        else:
            sl.sort()
        self._owner._data[self._offset : self._offset + self._length] = sl

    def to_list(self) -> list[Any]:
        return list(self._owner._data[self._offset : self._offset + self._length])


class IntView(_BaseTypedView):
    _kind_name = "IntView"


class FloatView(_BaseTypedView):
    _kind_name = "FloatView"


class ByteView(_BaseTypedView):
    _kind_name = "ByteView"

    def to_bytes(self) -> bytes:
        return bytes(self._owner._data[self._offset : self._offset + self._length])


class IntArray(_BaseTypedArray):
    _kind_name = "IntArray"
    _view_cls = IntView
    _coerce = staticmethod(_to_i64)
    _zero = 0


class FloatArray(_BaseTypedArray):
    _kind_name = "FloatArray"
    _view_cls = FloatView
    _coerce = staticmethod(_to_f64)
    _zero = 0.0


class ByteBuffer(_BaseTypedArray):
    _kind_name = "ByteBuffer"
    _view_cls = ByteView
    _coerce = staticmethod(_to_u8)
    _zero = 0

    def to_bytes(self) -> bytes:
        return bytes(self._data)


IntView._owner_cls = IntArray
FloatView._owner_cls = FloatArray
ByteView._owner_cls = ByteBuffer


def _slice_items(arr: Any) -> tuple[str, list[Any]]:
    if isinstance(arr, IntArray):
        return "i", arr._data
    if isinstance(arr, IntView):
        return "i", arr.to_list()
    if isinstance(arr, FloatArray):
        return "f", arr._data
    if isinstance(arr, FloatView):
        return "f", arr.to_list()
    if isinstance(arr, ByteBuffer):
        return "b", arr._data
    if isinstance(arr, ByteView):
        return "b", arr.to_list()
    raise TypeError("expected IntArray, FloatArray, ByteBuffer, or view")


def view(arr: Any, start: int | None = 0, stop: int | None = None) -> _BaseTypedView:
    if isinstance(arr, _BaseTypedArray):
        is_array = True
        owner = arr
        vcls = arr._view_cls
    elif isinstance(arr, _BaseTypedView):
        is_array = False
        owner = arr._owner
        vcls = type(arr)
    else:
        raise TypeError("view() expects IntArray, FloatArray, ByteBuffer, or view")
    s_raw = None if start is None else operator.index(start)
    e_raw = None if stop is None else operator.index(stop)
    if is_array:
        base_off = 0
        base_len = len(arr._data)
    else:
        base_off = arr._offset
        base_len = arr._length
    s = 0 if s_raw is None else s_raw
    e = base_len if e_raw is None else e_raw
    if s < 0:
        s += base_len
    if e < 0:
        e += base_len
    if s < 0:
        s = 0
    if s > base_len:
        s = base_len
    if e < s:
        e = s
    if e > base_len:
        e = base_len
    return vcls(owner, base_off + s, e - s)


def sum(arr: Any) -> int | float:  # noqa: A001
    kind, items = _slice_items(arr)
    if kind == "f":
        acc = 0.0
        for x in items:
            acc += x
        return acc
    acc_i = 0
    for x in items:
        acc_i += x
    return acc_i


def dot(a: Any, b: Any) -> int | float:
    ka, ia = _slice_items(a)
    kb, ib = _slice_items(b)
    if ka != kb or ka == "b":
        raise TypeError("dot() expects two IntArray/IntView or two FloatArray/FloatView arguments")
    if len(ia) != len(ib):
        raise ValueError("dot() arguments must have equal length")
    if ka == "f":
        acc = 0.0
        for x, y in zip(ia, ib):
            acc += x * y
        return acc
    acc_i = 0
    for x, y in zip(ia, ib):
        acc_i += x * y
    return acc_i


def argmin(arr: Any) -> int:
    _kind, items = _slice_items(arr)
    if not items:
        raise ValueError("argmin() arg is an empty sequence")
    best_idx = 0
    best_val = items[0]
    for i in range(1, len(items)):
        if items[i] < best_val:
            best_val = items[i]
            best_idx = i
    return best_idx


def argmax(arr: Any) -> int:
    _kind, items = _slice_items(arr)
    if not items:
        raise ValueError("argmax() arg is an empty sequence")
    best_idx = 0
    best_val = items[0]
    for i in range(1, len(items)):
        if items[i] > best_val:
            best_val = items[i]
            best_idx = i
    return best_idx


def min(arr: Any) -> int | float:  # noqa: A001
    _kind, items = _slice_items(arr)
    if not items:
        raise ValueError("min() arg is an empty sequence")
    return items[argmin(arr)]


def max(arr: Any) -> int | float:  # noqa: A001
    _kind, items = _slice_items(arr)
    if not items:
        raise ValueError("max() arg is an empty sequence")
    return items[argmax(arr)]


def sort(arr: Any) -> None:
    if isinstance(arr, (_BaseTypedArray, _BaseTypedView)):
        arr.sort()
        return
    raise TypeError("sort() expects IntArray, FloatArray, ByteBuffer, or view")


def lower_bound(arr: Any, target: Any) -> int:
    kind, items = _slice_items(arr)
    if kind == "i":
        t = _to_i64(target)
        return bisect.bisect_left(items, t)
    if kind == "f":
        tf = _to_f64(target)
        t_nan = math.isnan(tf)
        lo, hi = 0, len(items)
        while lo < hi:
            mid = (lo + hi) >> 1
            v = items[mid]
            if (not math.isnan(v)) if t_nan else (not math.isnan(v) and v < tf):
                lo = mid + 1
            else:
                hi = mid
        return lo
    tb = _to_u8(target)
    return bisect.bisect_left(items, tb)


def prefix_sum(arr: Any) -> IntArray | FloatArray:
    kind, items = _slice_items(arr)
    if kind == "i":
        out_i = IntArray()
        acc = 0
        for x in items:
            acc = _to_i64(acc + x)
            out_i._data.append(acc)
        return out_i
    if kind == "f":
        out_f = FloatArray()
        acc_f = 0.0
        for x in items:
            acc_f += x
            out_f._data.append(acc_f)
        return out_f
    raise TypeError("prefix_sum() expects IntArray, FloatArray, or view")


def fill(arr: Any, value: Any) -> None:
    if isinstance(arr, (_BaseTypedArray, _BaseTypedView)):
        arr.fill(value)
        return
    raise TypeError("fill() expects IntArray, FloatArray, ByteBuffer, or view")


# ------------------------------------------------------------------ Bit & Math Primitives


def popcount(x: Any) -> int:
    iv = operator.index(x)
    if iv < 0:
        raise ValueError("popcount() requires a non-negative integer")
    return int(iv).bit_count()


def clz(x: Any) -> int:
    uv = _to_u64(x)
    if uv == 0:
        return 64
    return 64 - uv.bit_length()


def ctz(x: Any) -> int:
    uv = _to_u64(x)
    if uv == 0:
        return 64
    return (uv & -uv).bit_length() - 1


def rotl64(x: Any, shift: Any) -> int:
    ux = _to_u64_masked(x)
    s = _to_i64(shift) & 63
    if s == 0:
        return ux
    return ((ux << s) | (ux >> (64 - s))) & _U64_MASK


def rotr64(x: Any, shift: Any) -> int:
    ux = _to_u64_masked(x)
    s = _to_i64(shift) & 63
    if s == 0:
        return ux
    return ((ux >> s) | (ux << (64 - s))) & _U64_MASK


def gcd(a: Any, b: Any) -> int:
    return math.gcd(_to_i64(a), _to_i64(b))


def isqrt(n: Any) -> int:
    return math.isqrt(_to_u64(n))


def powmod(base: Any, exp: Any, mod: Any) -> int:
    b = _to_i64(base)
    e = _to_u64(exp)
    m = _to_u64(mod)
    if m == 0:
        raise ValueError("powmod() modulus must be positive")
    return pow(b, e, m)


def is_prime(n: Any) -> bool:
    iv = operator.index(n)
    if iv < 2:
        return False
    if iv > _U64_MASK:
        raise OverflowError("is_prime() requires a 64-bit integer")
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if iv == p:
            return True
        if iv % p == 0:
            return False
    d = iv - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % iv == 0:
            continue
        x = pow(a, d, iv)
        if x == 1 or x == iv - 1:
            continue
        for _ in range(1, s):
            x = (x * x) % iv
            if x == iv - 1:
                break
        else:
            return False
    return True


class FastRng:
    """Deterministic xoshiro256** PRNG seeded with SplitMix64 (bit-identical to C++)."""

    def __init__(self, seed: int = 0) -> None:
        self._s = [0, 0, 0, 0]
        self.reseed(seed)

    @staticmethod
    def _splitmix64(state: int) -> tuple[int, int]:
        state = (state + 0x9E3779B97F4A7C15) & _U64_MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
        return state, (z ^ (z >> 31)) & _U64_MASK

    def reseed(self, seed: int) -> None:
        st = _to_u64_masked(seed)
        for i in range(4):
            st, val = self._splitmix64(st)
            self._s[i] = val

    def next_u64(self) -> int:
        s = self._s
        result = (rotl64((s[1] * 5) & _U64_MASK, 7) * 9) & _U64_MASK
        t = (s[1] << 17) & _U64_MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl64(s[3], 45)
        return result

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def randint(self, lo: int, hi: int) -> int:
        lo_i = _to_i64(lo)
        hi_i = _to_i64(hi)
        if lo_i > hi_i:
            raise ValueError("FastRng.randint: empty range (lo > hi)")
        span = (hi_i - lo_i) & _U64_MASK
        if span == _U64_MASK:
            v = self.next_u64()
            return v - (1 << 64) if v >= (1 << 63) else v
        bound = span + 1
        threshold = ((-bound) & _U64_MASK) % bound
        while True:
            r = self.next_u64()
            if r >= threshold:
                res = (lo_i + (r % bound)) & _U64_MASK
                return res - (1 << 64) if res >= (1 << 63) else res
