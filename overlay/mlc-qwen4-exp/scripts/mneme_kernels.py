"""Initialize rank-local SM70 Q8 planes before the first VM capture."""
import json
import os
import warnings


def plane_plan(params):
    """Return parameter indices, never host copies of device tensors."""
    by_name = {p['name']: (i, p['shape']) for i, p in enumerate(params)}
    if len(by_name) != len(params):
        raise ValueError('duplicate parameter name in compiled metadata')
    plan = []
    for name, (packed, shape) in by_name.items():
        if not name.endswith('.packed'):
            continue
        prefix = name[:-len('packed')]
        rows, row_shape = by_name[prefix + 'rows']
        cols, col_shape = by_name[prefix + 'columns']
        if col_shape != [2048] or row_shape not in ([2048, 2], [6176, 2]):
            continue
        n = row_shape[0]
        # 64 Q8_0 blocks of 34 bytes per row. The worker must still verify
        # every row's type, offset and the model-wide identity-column flag.
        if shape == [2176 * n]:
            plan.append((packed, rows, cols, n))
    return plan


def both(ref):
    return [int(ref.debug_get_from_remote(rank)) for rank in (0, 1)]


def close_planes(target):
    if both(target.call('mlc.gguf_native.planes.close')()) != [1, 1]:
        raise RuntimeError('failed to release the two Q8 slabs')


def prepare_planes(target):
    """All-or-none on both ranks. Call once after both physical reservations."""
    if os.environ.get('MLC_NATIVE_Q8_PLANES') != '1':
        return 0
    if (len(target.slots) != 2 or target.config['quantization'] != 'gguf_q4_k_m'
            or any(slot.length for slot in target.slots)):
        raise RuntimeError('Q8 planes require two empty, reserved native slots')
    resident = target.call('mlc.qwen4_long_cache.resident_bytes')
    for slot in target.slots:
        if min(both(resident(target.cache, slot.index))) <= 0:
            raise RuntimeError('reserve both slots before Q8 repack')
    params = json.loads(str(target.vm('_metadata')().debug_get_from_remote(0)))['params']
    plan = plane_plan(params)
    size = sum(2176 * n for _, _, _, n in plan)
    if len(plan) != 70 or size != 581427200:
        raise RuntimeError('unexpected Qwen4 TP2 projection layout')
    if both(target.call('mlc.gguf_native.planes.open')(size)) != [1, 1]:
        close_planes(target)
        warnings.warn('low free VRAM: both ranks will use native Q8 GEMV', RuntimeWarning)
        return 0
    get = target.call('vm.builtin.tuple_getitem')
    # Reuse the empty slab as temporary storage for the rank-local LM head.
    # The immutable shard on disk is never changed. Once the in-memory head
    # has moved, preparation failure requires full teardown, not fallback.
    head = os.environ.get('MLC_NEXT_EXPAND') == '1'
    if head:
        names = {p['name']: i for i, p in enumerate(params)}
        args = [get(target.params, names['lm_head.' + part]) for part in ('packed', 'rows', 'columns')]
        if both(target.call('mlc.next.planes.head')(*args)) != [124160, 124160]:
            raise RuntimeError('incompatible LM head')
    prepare = target.call('mlc.gguf_native.planes.prepare')
    for p, r, c, n in plan:
        done = prepare(get(target.params, p), get(target.params, r), get(target.params, c))
        if both(done) != [n, n]:
            if head:
                raise RuntimeError("invalid Q8 layout after LM head repack; restart workers")
            close_planes(target)
            warnings.warn('incompatible Q8 rows: both ranks will use native GEMV', RuntimeWarning)
            return 0
    for rank in (0, 1):
        target.session._sync_worker(rank)
    return size
