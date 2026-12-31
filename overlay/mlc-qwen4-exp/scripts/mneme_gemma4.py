"""Gemma 4 adapter for MnemeVolta's chunk scheduler (native GGUF, two SM70 ranks)."""

import ctypes as ct
import os
import threading
from dataclasses import dataclass


@dataclass
class Slot:
    index: int
    length: int = 0


class GemmaTarget:
    active_vocab = 262144
    optimized = True
    chunk = 512

    def __init__(self, library, model, index, context=32768, slots=2, rope="native", draft=None):
        if rope not in ("native", "yarn", "retuned") or not (
            1 <= slots <= 8
            and 2048 <= context <= (262144 if rope == "native" else 1048576)
            and context * slots <= 1048576
            and context % 256 == 0
        ):
            raise ValueError("invalid slots or per-slot capacity")
        self.owner = threading.get_ident()
        self.context = context
        self.slots = [Slot(i) for i in range(slots)]
        self.pair_calls = 0
        self.draft = bool(draft)
        if draft and slots > 2:
            raise ValueError("MTP needs one or two slots")
        # Bound the verified rows even if the full cache is much larger.
        packed = context * slots > 131072 or rope != "native"
        self.draft_limit = min(context, 65536) if packed else context
        self.lib = lib = ct.CDLL(os.fspath(library))
        P, Int, C = ct.c_void_p, ct.c_int, ct.c_char_p
        for name, ret, args in [
            ("new", P, [C, C, Int, Int, Int]),
            ("delete", None, [P]),
            ("error", C, []),
            ("run", Int, [P, Int, P, P, Int, P, Int]),
            ("reset", Int, [P, Int]),
            ("length", Int, [P, Int]),
            ("mtp", Int, [P, C, C]),
            ("spec", Int, [P, Int, P, P, Int, P, P]),
        ]:
            f = getattr(lib, "mv_g4_" + name)
            f.argtypes, f.restype = args, ret
        self.ptr = lib.mv_g4_new(
            os.fsencode(model),
            os.fsencode(index),
            slots,
            context,
            {"native": 0, "yarn": 1, "retuned": 2}[rope],
        )
        if not self.ptr:
            raise RuntimeError(lib.mv_g4_error().decode(errors="replace"))
        if draft and lib.mv_g4_mtp(self.ptr, os.fsencode(draft[0]), os.fsencode(draft[1])):
            self.release()
            raise RuntimeError(lib.mv_g4_error().decode(errors="replace"))

    def speculate(self, slots, ids, proposals=1):
        self._ready()
        w = len(slots)
        if (
            not self.draft
            or proposals not in (1, 3)
            or w not in (1, 2)
            or len(ids) != w
            or any(not 0 <= i < self.active_vocab for i in ids)
            or any(not 0 < s.length <= self.draft_limit - proposals - 1 for s in slots)
        ):
            raise ValueError("invalid Gemma draft request")
        cols = proposals + 1
        self._slots(slots, cols)
        rows = (ct.c_int * w)(*(s.index for s in slots))
        x = (ct.c_int * w)(*ids)
        y = (ct.c_int * (w * cols))()
        keep = (ct.c_int * w)()
        if self.lib.mv_g4_spec(self.ptr, w, rows, x, cols, y, keep):
            raise RuntimeError(self.lib.mv_g4_error().decode(errors="replace"))
        for s, n in zip(slots, keep):
            s.length += n
        return [y[i * cols : i * cols + keep[i]] for i in range(w)]

    def _ready(self):
        if not self.ptr or threading.get_ident() != self.owner:
            raise RuntimeError("Use the owning scheduler thread and a live target")

    def _step(self, slots, tokens, pp):
        self._ready()
        n, w = len(tokens), len(slots)
        if (
            not 1 <= w <= len(self.slots)
            or (pp and (w != 1 or not 0 < n <= self.chunk))
            or (not pp and n != w)
            or any(not 0 <= x < self.active_vocab for x in tokens)
        ):
            raise ValueError("invalid Gemma step")
        count = n if pp else 1
        self._slots(slots, count)
        rows = (ct.c_int * w)(*(s.index for s in slots))
        ids = (ct.c_int * n)(*tokens)
        results = (ct.c_int * w)()
        if self.lib.mv_g4_run(self.ptr, w, rows, ids, count, results, int(pp)):
            raise RuntimeError(self.lib.mv_g4_error().decode(errors="replace"))
        for s in slots:
            s.length += count
        return list(results)

    def _slots(self, slots, count):
        if len({s.index for s in slots}) != len(slots) or any(
            not 0 <= s.index < len(self.slots)
            or self.slots[s.index] is not s
            or s.length + count > self.context
            for s in slots
        ):
            raise ValueError("invalid Gemma slots or capacity")

    def greedy(self, slot, ids, mode):
        if mode not in ("prefill", "decode"):
            raise ValueError("unsupported step type")
        return self._step([slot], ids, mode == "prefill")[0]

    def greedy_batch(self, slots, tokens):
        return self._step(slots, tokens, False)

    def greedy_pair(self, ids):
        if len(self.slots) != 2:
            raise ValueError("requires two slots")
        out = self.greedy_batch(self.slots, ids)
        self.pair_calls += 1
        return out

    def reset(self, slot):
        self._ready()
        self._slots([slot], 0)
        if self.lib.mv_g4_reset(self.ptr, slot.index):
            raise RuntimeError("invalid Gemma slot or aborted engine")
        slot.length = 0

    def audit(self):
        self._ready()
        for s in self.slots:
            if s.length != self.lib.mv_g4_length(self.ptr, s.index):
                raise RuntimeError("Gemma cursor mismatch")
        return [s.length for s in self.slots]

    image_block = 256

    def bind_image(self, slot, start, features):
        self._ready()
        self._slots([slot], 0)
        if len(features) != 768 * 768 * 3:
            raise ValueError("invalid image resolution")
        if self.lib.mv_g4_image(self.ptr, slot.index, start, features, len(features)):
            raise RuntimeError(self.lib.mv_g4_error().decode(errors="replace"))

    def release(self):
        if self.ptr:
            self._ready()
            self.lib.mv_g4_delete(self.ptr)
            self.ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()


class GemmaVision:
    def __init__(self, target, projector, index):
        from mneme_image import check_pillow

        check_pillow()
        lib = target.lib
        lib.mv_g4_vision.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_char_p]
        lib.mv_g4_vision.restype = ct.c_int
        lib.mv_g4_image.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_char_p, ct.c_size_t]
        lib.mv_g4_image.restype = ct.c_int
        if lib.mv_g4_vision(target.ptr, os.fsencode(projector), os.fsencode(index)):
            raise RuntimeError(lib.mv_g4_error().decode(errors="replace"))

    def encode(self, rgb):
        # The HTTP decoder already performed orientation, resizing and
        # letterboxing. The CUDA tower is called when binding the slot.
        if len(rgb) != 768 * 768 * 3:
            raise ValueError("invalid Gemma image resolution")
        return rgb
