"""CPU-only Qwen4-35B TP2 preflight. No import of TVM or code from a model repository."""
import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import re

import numpy as np


def digest(path, size=None):
    h = hashlib.sha256()
    with path.open('rb') as f:
        if size is None:
            for data in iter(lambda: f.read(8 << 20), b''):
                h.update(data)
        else:
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f'{path.name}: short header')
            h.update(data)
    return h.hexdigest()


def manifest(path):
    data = json.loads(path.read_text(encoding='utf8'))
    if (data.get('version') != 1 or not re.fullmatch('[a-zA-Z0-9._-]{1,128}', data['id']) or
            not re.fullmatch('[0-9a-f]{40}', data['revision']) or not data['repository'] or
            not data['flavor'].endswith('Q4_K_M') or not all(re.fullmatch('[0-9a-f]{64}', data[k])
                for k in ('tokenizer_sha256', 'embedded_template_sha256'))):
        raise ValueError('expected versioned Q4_K_M source, fixed revision and tokenizer digest')
    parts = data['shards']
    if [p['role'] for p in parts] != ['main', 'ple'] or parts[0]['file'].casefold() == parts[1]['file'].casefold():
        raise ValueError('expected distinct main and ple files in canonical order')
    for p in parts:
        if (not re.fullmatch(r'[A-Za-z0-9_.+-]+\.gguf', p['file']) or type(p['nbytes']) is not int or
                p['nbytes'] <= 0 or not all(re.fullmatch('[0-9a-f]{64}', p[k]) for k in ('sha256','header_sha256'))):
            raise ValueError('bad filename, size or digest in source manifest')
    return data


def local_file(root, path):
    """No redirected inputs, including intermediate symlinks and junctions."""
    path = path.absolute()
    if (not path.is_relative_to(root) or '..' in path.parts or not path.is_file() or
            path.resolve(strict=True) != path or path.is_symlink()):
        raise ValueError(f'expected a regular file under {root}: {path}')
    return path


def source_paths(root, weights):
    # Works both from overlay/mlc-qwen4-exp and from work/mlc-llm.
    directory = root / 'build/weights'
    weights = local_file(directory, weights)
    if weights.parent != directory or weights.suffix != '.json':
        raise ValueError('use a source manifest in build/weights')
    source = manifest(weights)
    gguf = root / 'work/input/gguf'
    paths = [local_file(gguf, gguf / part['file']) for part in source['shards']]
    if paths[0].samefile(paths[1]):
        raise ValueError('main and PLE refer to the same file')
    return source, paths


def check_directory(h, part, blocks):
    """Check spans against the *declared* file length even in prefix-only mode."""
    align = h.fields.get('general.alignment', 32)
    spans, problems = [], []
    for t in h.tensors:
        spec = ({6: (32, 22), 20: (32, 18)} if part['role']=='ple' else blocks).get(t.type_id)
        if not spec:
            problems.append(f'{t.name}: unsupported GGML type {t.type_id} for {part["role"]}')
            continue
        values, size = spec
        begin = h.data_start + t.offset
        end = begin + prod(t.shape)//values*size
        if t.shape[0] % values or t.offset % align or end > part['nbytes']:
            problems.append(f'{t.name}: invalid block width, alignment or payload range [{begin},{end})')
        spans.append((begin, end, t.name))
    limit = h.data_start
    for begin, end, name in sorted(spans):
        if begin < limit:
            problems.append(f'{name}: overlapping GGUF tensors')
        limit = max(limit, end)
    if not spans or part['nbytes'] not in (limit, (limit+align-1)//align*align):
        problems.append(f'{part["role"]}: declared size does not match final tensor')
    return problems


def check_geometry(fields, cfg, active_vocab):
    # The compiled graph derives PLE constants from the Qwen4 config. Verify the
    # exact resulting table; offsets with merely plausible bounds are not enough.
    expected_cfg = dict(num_hidden_layers=40, hidden_size=2048, vocab_size=248320,
        indexer_n_heads=4, indexer_head_dim=128, indexer_kv_heads=1, indexer_compress_ratio=4,
        indexer_budget=2048, ple_layer_ids=[2], ngram_size=3, heads_per_ngram=8, seed=1234,
        ngram_vocab_size_base=10000000, make_ngram_vocab_size_divisible_by=512,
        ngram_eos_token_id=248044, ple_embed_dim=2048, full_attention_interval=4,
        tensor_parallel_shards=2, ngram_table_on_disk=True, rope_theta=10000000,
        num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512,
        shared_expert_intermediate_size=512, head_dim=256, num_attention_heads=16,
        num_key_value_heads=2, linear_num_key_heads=16, linear_num_value_heads=32,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        hc_count=4, hc_lowrank=256, partial_rotary_factor=.25, rms_norm_eps=1e-6,
        ple_conv_kernel_size=4, norm_topk_prob=True, output_gate_type='sigmoid', hidden_act='silu')
    errors = [f'config.{k}: expected {v}, got {cfg.get(k)}' for k,v in expected_cfg.items() if cfg.get(k)!=v]
    if active_vocab != 248077:
        errors.append('active_vocab_size must be 248077')
    sizes = [10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
             10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339]
    mtp = fields.get('qwen4exp.nextn_predict_layers',0)
    if type(mtp) is not int or mtp not in (0,1):
        raise ValueError('unsupported MTP count')
    q = {'block_count':40+mtp, 'attention.recurrent_layers':([True]*3+[False])*10+[False]*mtp,
         'attention.compress_ratios':[0,0,0,4]*10+[4]*mtp, 'rope.freq_base':10000000,
         'rope.dimension_sections':[11,11,10,0], 'attention.indexer.top_k':2048,
         'attention.indexer.head_count':4, 'attention.indexer.key_length':128,
         'ple.layer_multipliers':[23703573157769,20109073645365,8052911324071],
         'ple.head_offsets':[sum(sizes[:i]) for i in range(len(sizes))], 'ple.head_vocab_sizes':sizes,
         'ple.image_token_id':248056, 'ple.eos_token_id':248044, 'ple.layers':[1],
         'embedding_length_per_layer_input':128, 'embedding_length':2048, 'expert_count':256,
         'expert_used_count':8, 'expert_feed_forward_length':512, 'expert_shared_feed_forward_length':512,
         'attention.head_count':16, 'attention.head_count_kv':2, 'attention.key_length':256,
         'attention.value_length':256, 'rope.dimension_count':64, 'full_attention_interval':4,
         'hyper_connection.count':4, 'hyper_connection.low_rank':256,
         'ssm.group_count':16, 'ssm.time_step_rank':32, 'ssm.state_size':128,
         'ssm.inner_size':4096, 'ssm.conv_kernel':4, 'ple.ngram_size':3,
         'ple.heads_per_ngram':8, 'ple.conv_kernel':4}
    expected = {'qwen4exp.'+k:v for k,v in q.items()}
    expected.update({'general.architecture':'qwen4exp', 'general.file_type':15,
                     'general.quantization_version':2, '_header.vocab_rows':248320,
                     'tokenizer.ggml.eos_token_id':248046, 'tokenizer.ggml.padding_token_id':248044,
                     '_header.tokenizer.ggml.tokens':'8602a5aeb57ffeab205af479d8d776f6d26a87ea71908599b5beef21a9e10001',
                     '_header.tokenizer.ggml.merges':'a284225c6b7eb3356459a6594322984eeb28a45ca0e5c7621459743f55fefa2b'})
    errors += [f'{k}: expected {v!r}, got {fields.get(k)!r}' for k,v in expected.items() if fields.get(k)!=v]
    if (fields.get('qwen4exp.context_length',0) < cfg['context_window_size'] or
            not np.isclose(fields.get('qwen4exp.attention.layer_norm_rms_epsilon',0),1e-6,rtol=1e-6,atol=0)):
        errors.append('context limit or RMS epsilon mismatch')
    return errors


def role_types(name):
    if name == 'model.embed_tokens.weight': return {8,13}
    if name == 'lm_head.weight': return {8}
    if name.endswith('.moe_gate_up_proj.weight'): return {12,13,23}
    if name.endswith('.moe_down_proj.weight'): return {13,14}
    if name.endswith('.index_qk_proj.weight'): return {30}
    if name.endswith(('.ple.key_proj.weight','.ple.value_proj.weight')): return {8,30}
    if name.endswith(('.ple.conv1d_weight',)): return {1,30}
    if name.endswith(('.gate.weight','.shared_expert_gate.weight','.conv1d_weight','.A_log','.dt_bias')):
        return {0}
    if 'norm' in name: return {0}
    # Q8-only shapes consumed by the fused shared expert, mHC and SM70 projections.
    return {8}


def describe(plan, layout, tensors, native):
    errors, q8 = [], []
    for item in plan:
        module = item.name.removesuffix('.weight')
        types = [native.type_id(tensors[n]) for n in item.sources]
        allowed = role_types(item.name)
        for n,t in zip(item.sources, types, strict=True):
            if t not in allowed:
                errors.append(f'{n}: GGML {t} not supported for {module}; allowed {sorted(allowed)}')
        spec = layout['modules'].get(module)
        if spec is not None:
            spec['source_types'] = types
            if (set(types)=={8} and spec['shape'] in ([2048,2048], [6176,2048]) and
                    spec['packed_bytes'] == spec['shape'][0]*2176):
                q8.append(module)
    if errors:
        raise ValueError('\n'.join(errors))
    return q8


def arena_bytes(adapter, native, plan, layout, cfg, rank, tensors):
    # Mirror the cache writer's 256 MiB file splitting, exact binary index
    # deduplication and per-file 256-byte arena alignment. Never read payloads.
    file_bytes = slab = total = 0
    maps = set()
    def add(size, mapped=False, key=None):
        nonlocal file_bytes, slab, total
        if file_bytes + size > 256 << 20:
            file_bytes = slab = 0
        file_bytes += size
        if mapped or key in maps: return
        if key is not None: maps.add(key)
        aligned = (slab+255)//256*256
        if aligned + size > 256 << 20: aligned = slab = 0
        total += aligned - slab + size
        slab = aligned + size
    for item in plan:
        module = item.name.removesuffix('.weight')
        spec = layout['modules'].get(module)
        if not spec:
            shape,_,_ = native._shard_indices(item,cfg,rank,2)
            add(prod(shape)*np.dtype(native.dense_dtype(item.name)).itemsize)
            continue
        r = native.rank_packing(adapter,item,tensors,cfg,rank,2)
        add(spec['packed_bytes'], mapped=module=='model.embed_tokens')
        desc = np.empty((len(r.row_ids),2),dtype='<i4')
        off = 0
        for i,(block_ids,nbytes) in enumerate(r.blocks):
            idx = np.flatnonzero((r.row_ids >> 32) == i)
            width = len(block_ids)*nbytes
            desc[idx,0] = off + np.arange(len(idx),dtype=np.int64)*width
            desc[idx,1] = spec['source_types'][i]
            off += len(idx)*width
        if off != r.bytes_used or not np.array_equal(r.columns,np.arange(len(r.columns))):
            raise ValueError(f'{module}: incompatible rank bytes or non-identity SM70 column map')
        add(desc.nbytes,key=('rows',hashlib.sha256(desc).digest()))
        add(r.columns.nbytes,key=('columns',hashlib.sha256(r.columns).digest()))
        if module=='model.embed_tokens': add(4)
    return total


def inspect_pair(packer, source, paths, chat, *, prefixes=False):
    """Metadata only. Never open an mmap or expose header tensors to the writer."""
    adapter = packer._load(packer._MODEL_DIR/'qwen4_gguf.py')
    native = packer._load(packer._MODEL_DIR/'qwen4_native_gguf_layout.py')
    legacy = packer._load(Path(packer.__file__).with_name('qwen4_gguf_to_mlc.py'))
    return prepare_pair(packer, adapter, native, legacy, source, paths, chat,
                        header_only=True, prefixes=prefixes)[1]


def check_mmap(heads, tensors, ple, native):
    """Compare every descriptor, including dense parameters and excluded MTP."""
    for h, actual in zip(heads, (list(tensors.values()), [ple]), strict=True):
        for ref, t in zip(h.tensors, actual, strict=True):
            block, size = ({6: (32,22), 20: (32,18)} if h is heads[1] else native.BLOCKS)[ref.type_id]
            nbytes = prod(ref.shape) // block * size
            if (ref.name != t.name or tuple(t.shape) != ref.shape or native.type_id(t) != ref.type_id or
                    t.data_offset != h.data_start + ref.offset or t.n_bytes != nbytes or
                    t.data.nbytes != nbytes or not t.data.flags.c_contiguous):
                raise ValueError(f'{ref.name}: mmap descriptor or payload span differs from GGUF header')


def prepare_pair(packer, adapter, native, legacy, source, paths, chat, *, header_only, prefixes=False):
    """Build the ABI once. For writing, bind the plan to verified mmap tensors only."""
    if prefixes and not header_only:
        raise ValueError('cannot pack header samples')
    errors, heads = [], []
    for i,(path,part) in enumerate(zip(paths,source['shards'],strict=True)):
        try:
            h = adapter.read_header(path)
            heads.append(h)
            if not prefixes and (path.name != part['file'] or path.stat().st_size != part['nbytes']):
                errors.append(f'{path.name}: wrong file name or size')
            if digest(path,h.data_start) != part['header_sha256']:
                errors.append(f'{path.name}: header digest mismatch; wrong version or mixed shards')
            if h.fields.get('split.no') != i or h.fields.get('split.count') != 2:
                errors.append(f'{path.name}: wrong split')
            errors += check_directory(h,part,native.BLOCKS)
        except (OSError,ValueError) as exc:
            errors.append(str(exc))
    if len(heads) != 2: raise ValueError('\n'.join(errors))
    cfg = chat['model_config']
    if chat.get('model_type')!='qwen4_moe' or chat.get('tensor_parallel_shards')!=2:
        errors.append('expected the Qwen4 MoE TP2 text graph configuration')
    errors += check_geometry(heads[0].fields,cfg,chat.get('active_vocab_size'))
    if heads[0].fields.get('_header.tokenizer.chat_template') != source['embedded_template_sha256']:
        errors.append('wrong embedded chat template for this source')
    if (len(heads[1].tensors)!=1 or heads[1].tensors[0].shape != (128,160003584)
            or heads[1].tensors[0].offset != 0):
        errors.append('expected a single [160003584,128] PLE table')
    if errors: raise ValueError('\n'.join(errors))
    h,tensors,(ple_path,ple) = native.open_q4_k_m(adapter,paths,header_only=True,ple_types=(6,20),headers=heads)
    legacy._check_metadata(h,cfg,adapter.metadata)
    table = legacy._check_ple(ple_path,ple,h,cfg,adapter)
    plan,layout = native.build_layout(adapter,cfg,tensors,2)
    used = {n for item in plan for n in item.sources}
    skipped = set(tensors)-used
    if any(not n.startswith('blk.40.') for n in skipped) or (skipped and h.fields['qwen4exp.block_count']!=41):
        raise ValueError(f'unknown non-MTP parameters: {sorted(skipped)}')
    q8 = describe(plan,layout,tensors,native)
    totals = [native.rank_totals(plan,layout,cfg,r) for r in range(2)]
    arena = [arena_bytes(adapter,native,plan,layout,cfg,r,tensors) for r in range(2)]
    summary = dict(version=1, profile='qwen4-tp2-sm70-text', id=source['id'],
        main_tensors=len(tensors), trunk_tensors=len(used), excluded_mtp_tensors=len(skipped),
        ple_type=adapter.tensor_type(ple), ple_type_id=ple.type_id, ple_row_bytes={6:88,20:72}[ple.type_id],
        ple_file_bytes=source['shards'][1]['nbytes'], mapped_embed_bytes=layout['modules']['model.embed_tokens']['packed_bytes'],
        embed_type=adapter.tensor_type(tensors['token_embd.weight']), rank_bytes=[x['ParamBytes'] for x in totals],
        arena_bytes=arena, rank_records=[x['ParamSize'] for x in totals],
        q8_candidates=len(q8), q8_bytes=sum(layout['modules'][k]['packed_bytes'] for k in q8),
        embedded_template_sha256=h.fields.get('_header.tokenizer.chat_template'),
        tokenizer_tokens_sha256=h.fields['_header.tokenizer.ggml.tokens'],
        tokenizer_merges_sha256=h.fields['_header.tokenizer.ggml.merges'])
    layout.update(schema_version=2, compatibility=summary, provenance=source)
    table.update(ggml_type=ple.type_id, row_bytes=summary['ple_row_bytes'])
    if not header_only:
        for path, part in zip(paths, source['shards'], strict=True):
            packer._verify_hash(path, part['sha256'])
        reader, tensors, (mapped_path, mapped_ple) = native.open_q4_k_m(
            adapter, paths, header_only=False, ple_types=(ple.type_id,))
        native._self_test_block_constants(adapter.gguf_api())
        check_mmap(heads, tensors, mapped_ple, native)
        legacy._check_metadata(reader, cfg, adapter.metadata)
        actual = legacy._check_ple(mapped_path, mapped_ple, reader, cfg, adapter)
        if mapped_path != ple_path or any(table[k] != v for k, v in actual.items()):
            raise ValueError('mmap PLE metadata differs from preflight')
    return plan, layout, tensors, ple_path, table, totals


def budget(summary, reference, slots, context, free_mib, safety_mib):
    """Delta from the recorded two-slot 512K machine, never a CUDA allocation claim."""
    if not (1 <= slots <= 128 and 512 <= context <= 524288 and safety_mib >= 0 and
            len(free_mib)==2 and all(v>=0 for v in free_mib)):
        raise ValueError('invalid slots, context, free or safety margin')
    kv = 10*(((context+15)//16)*(16*264+264) + ((context+3)//4)*256 + (128+496)*1024+240*256)
    rnn = 30*(16*128*128*4+3*4096*2+2*4+9*8192*2)
    delta = slots*(kv+rnn) - 2*(1813176320+rnn) - reference['q8_bytes']
    free = [int(m*2**20)-delta-(a-b) for m,a,b in zip(free_mib,summary['arena_bytes'],reference['arena_bytes'])]
    allowed = min(free) - safety_mib*2**20
    return dict(kind='estimate_only_fixed_workspace', slots=slots, capacity=context, safety_mib=safety_mib,
                kv_per_rank=kv*slots, rnn_per_rank=rnn*slots, free_no_planes=free,
                free_all_planes=[n-summary['q8_bytes'] for n in free], deficit_no_planes=max(0,-allowed),
                q8_copy_budget=max(0,min(summary['q8_bytes'],allowed)),
                host_files_plus_locked_embeddings=summary['ple_file_bytes']+2*summary['mapped_embed_bytes'])


if __name__ == '__main__':
    import qwen4_native_gguf_pack as packer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--chat-config',type=Path,required=True)
    p.add_argument('shards',type=Path,nargs=2)
    p.add_argument('--prefixes',action='store_true',help='limited header samples only, never pack')
    p.add_argument('--verify',action='store_true',help='read and verify both complete payloads')
    p.add_argument('--layout-output',type=Path)
    p.add_argument('--budget-reference',type=Path,help='Unsloth preflight v2 layout for capacity deltas')
    p.add_argument('--slots',type=int,default=2)
    p.add_argument('--capacity',type=int,default=524288)
    p.add_argument('--reference-free-mib',type=int,nargs=2,default=(92,134))
    p.add_argument('--safety-mib',type=int,default=384)
    a=p.parse_args()
    if a.prefixes and a.verify: p.error('prefixes are not complete files')
    src=manifest(a.weights)
    layout=inspect_pair(packer,src,a.shards,json.loads(a.chat_config.read_text(encoding='utf8')),prefixes=a.prefixes)
    if a.verify:
        for path,part in zip(a.shards,src['shards']): packer._verify_hash(path,part['sha256'])
    report=dict(check='full_sha256' if a.verify else 'headers_only', **layout['compatibility'])
    if a.budget_reference:
        reference=json.loads(a.budget_reference.read_text(encoding='utf8'))['compatibility']
        if reference['id']!='unsloth-qwen4-35b-a3b-ud-q4-k-m':
            p.error('reference must be the dual-512K Unsloth baseline')
        report['budget']=budget(layout['compatibility'],reference,a.slots,a.capacity,
                                a.reference_free_mib,a.safety_mib)
    print(json.dumps(report,indent=2))
    if a.layout_output: packer._write_json(a.layout_output,layout)
