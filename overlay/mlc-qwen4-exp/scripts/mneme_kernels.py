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


def select_planes(params, layout, budget):
    """Select only validated whole Q8 projections. Never change slot capacity."""
    if budget < 0:
        raise ValueError('negative Q8 budget')
    candidates = []
    for entry in plane_plan(params):
        p, _, _, n = entry
        name = params[p]['name'].removesuffix('.packed')
        spec = layout['modules'][name]
        if (name.endswith(('.linear_attn.in_proj_qkvzab','.linear_attn.out_proj',
                           '.self_attn.o_proj','.ple.value_proj')) and
                set(spec['source_types']) == {8} and spec['shape']==[n,2048] and
                spec['packed_bytes']==2176*n):
            candidates.append(entry)
    info = layout['compatibility']
    if (len(candidates)!=info['q8_candidates'] or sum(x[3]*2176 for x in candidates)!=info['q8_bytes']):
        raise RuntimeError('compiled Q8 projections disagree with verified module plan')
    result = []
    for entry in candidates:
        size = entry[3]*2176
        if size <= budget:
            result.append(entry)
            budget -= size
    return result


def prepare_planes(target):
    """Both ranks use a common plan after all physical reservations."""
    target_info = getattr(target, 'native_layout', {})
    versioned = target_info.get('schema_version') == 2
    if target is not None:
        target.q8_status = dict(reason='disabled', selected=0, head=False)
    if os.environ.get('MLC_NATIVE_Q8_PLANES') != '1':
        return 0
    if (not 1 <= len(target.slots) <= 128 or target.config['quantization'] != 'gguf_q4_k_m'
            or any(slot.length for slot in target.slots)):
        raise RuntimeError('Q8 planes require empty, reserved native slots')
    resident = target.call('mlc.qwen4_long_cache.resident_bytes')
    for slot in target.slots:
        if min(both(resident(target.cache, slot.index))) <= 0:
            raise RuntimeError('reserve both slots before Q8 repack')
    params = json.loads(str(target.vm('_metadata')().debug_get_from_remote(0)))['params']
    compact = os.environ.get('MLC_DECODE8_COMPACT') == '1'
    if compact and (not versioned or len(target.slots)!=8 or os.environ.get('MLC_NEXT_EXPAND')!='1'):
        raise ValueError('compact Q8 requires the versioned 8-slot layout and the repacked head')
    scratch = 6176 * 2176
    if versioned:
        # The smallest physical rank determines the common optional copy budget.
        # Retain PlaneOpen's minimum even if the caller asks for less.
        safety = max(290, int(os.getenv('QV_Q8_RESERVE_MIB','384'))) << 20
        cap = int(os.getenv('QV_Q8_CAP_MIB','600'))
        if not 0 <= cap <= 600:
            raise ValueError('QV_Q8_CAP_MIB must be 0..600')
        free = both(target.call('mlc.qwen4_long_cache.free_bytes')())
        budget = min(cap << 20, max(0,min(free)-safety))
        if compact:
            # cap still limits the selected weights. Only one scratch buffer
            # must fit on both ranks. Never trade away the safety reserve.
            if budget < scratch:
                target.q8_status.update(rank_free=free, budget=budget, reason='budget')
                return 0
            budget = cap << 20
        plan = select_planes(params, target_info, budget)
        target.q8_status.update(rank_free=free, budget=budget, reason='budget')
        if not plan: return 0
    else:
        plan = plane_plan(params)
    size = sum(2176 * n for _, _, _, n in plan)
    if not versioned and (len(plan) != 70 or size != 581427200):
        raise RuntimeError('unexpected Qwen4 TP2 projection layout')
    entry = 'mlc.gguf_native.planes.open_compact8' if compact else 'mlc.gguf_native.planes.open'
    if both(target.call(entry)(size)) != [1, 1]:
        close_planes(target)
        target.q8_status['reason'] = 'allocation guard'
        warnings.warn('low free VRAM: both ranks will use native Q8 GEMV', RuntimeWarning)
        return 0
    get = target.call('vm.builtin.tuple_getitem')
    # The compact route reorders only worker-private device allocations.
    # The regular route uses the empty slab for the rank-local LM head.
    # The immutable shard on disk is never changed. Once the in-memory head
    # has moved, preparation failure requires full teardown, not fallback.
    head = os.environ.get('MLC_NEXT_EXPAND') == '1' and size >= 124160*2176
    if versioned:
        head = head and target_info['modules']['lm_head']['source_types']==[8]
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
            target.q8_status['reason'] = 'descriptor mismatch'
            warnings.warn('incompatible Q8 rows: both ranks will use native GEMV', RuntimeWarning)
            return 0
    for rank in (0, 1):
        target.session._sync_worker(rank)
    target.q8_status.update(reason='enabled', selected=len(plan), head=head,
                            modules=[params[p]['name'].removesuffix('.packed') for p,_,_,_ in plan])
    if compact:
        target.q8_status.update(compact=True,logical_bytes=size,workspace_bytes=scratch)
        return scratch
    return size
