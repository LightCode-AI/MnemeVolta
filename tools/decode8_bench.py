"""Single-host TP2 eight-request timing tool, private logs by default. No service management."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import stat
from statistics import median
import sys
import tempfile
from time import perf_counter

PREFIX='mlc.qwen4_long_cache.'
TP='mlc.qwen4.tp2_exchange.'
ORDER=list(range(8))
PERM=[6,2,0,7,5,1,4,3]
MAILBOX=65536+(8*1024**2+4096)+65536+128*32768

def require(ok,what):
    if not ok:raise ValueError(what)

def inputs(path,depth,vocab):
    if path:
        rows=json.loads(path.read_bytes())
        require(isinstance(rows,list) and len(rows)==8,'supply eight token arrays')
        require(all(isinstance(r,list) and len(r)==depth and
                    all(type(v)==int and 0<=v<vocab for v in r) for r in rows),'bad history')
    else:
        # Deterministic synthetic data. Real inputs change expert routing.
        gen=random.Random(62008)
        rows=[[gen.randrange(256,min(65000,vocab)) for _ in range(depth)] for _ in ORDER]
    require(len({tuple(r) for r in rows})==8,'histories must differ')
    return rows

def validate(model,graph,local):
    raw=(model/'gguf-native-layout.json').read_bytes()
    digest=sha256(raw).hexdigest()
    blob=graph.read_bytes()
    require(digest==(graph.parent/'native-v2').read_text().split()[0] and
            digest.encode() in blob,'graph and native model differ')
    require((graph.parent/'kernels').read_text().strip()=='optimized','optimized graph required')
    require(b'batch_decode_b4' in blob and b'batch_decode_b8' in blob,'no 4+8 symbols')
    if local:require(b'batch_decode_b8_local' in blob,'missing local-logits symbol')
    layout=json.loads(raw)
    require(layout['schema_version']==2,'use a v2 model')
    for k,v in {'MLC_TP2_BULK':'3','MV_DIRECT_EMBED':'1','MLC_QSA_PREFILL_TP2':'0',
                'MV_RR8_MAPPED_LAYERS':'0','MLC_NATIVE_LOCAL_TOP1':'0'}.items():
        require(os.environ.get(k)==v,'unexpected setting '+k)
    return digest,sha256(blob).hexdigest()

def both(reply):
    return [int(reply.debug_get_from_remote(i)) for i in (0,1)]

def calc(t,rows,args):
    from adapter58 import FlexSession
    def sync():
        for rank in (0,1):t.session._sync_worker(rank)
    def reserve():
        for s in t.slots:
            t.call(PREFIX+'begin')(t.cache,s.index,1,False)
            t.call(PREFIX+'abort')(t.cache)
        sync()
        return t.prepare_decode()
    workspace=reserve()
    oracle=[]
    if args.verify:
        for row in rows:
            slot=t.slots[0]
            for b in range(0,len(row),512):
                pred=int(t.forward(slot,row[b:b+512],'prefill').logits[-1].argmax())
            chain=[pred]
            for _ in range(args.steps):
                chain.append(int(t.forward(slot,[chain[-1]],'decode').logits[-1].argmax()))
            oracle.append(chain)
            t.reset(slot)
        sync()
    session=FlexSession(t,widths=[4,8],safety_bytes=160<<20,
                        workspace_per_active_slot=8<<20).start()
    clock=perf_counter
    start=clock()
    anchors=[session.enter(i,rows[i]) for i in ORDER]
    sync()
    prefill=clock()-start
    if oracle:require(anchors==[r[0] for r in oracle],'single-slot anchor mismatch')
    for i in ORDER:
        size=both(t.call(PREFIX+'host_prefix')(t.cache,t.rnn,i,args.depth,i+1,False))
        require(size[0]==size[1] and size[0]>0,'cannot save state')
    sync()
    def run(steps,shuffle=False):
        before=session.audit()
        sync()
        start=clock()
        offsets=[]
        answer=[]
        for j in range(steps):
            pred=session.step(PERM if shuffle and j%2==0 else None)
            offsets.append(clock()-start)
            answer.append(pred)
        sync()
        seconds=clock()-start
        after=session.audit()
        require(after.batch_calls==tuple(x+steps for x in before.batch_calls),'wide graph not used')
        require(all(slot.length==args.depth+steps for slot in t.slots),'length mismatch')
        ordered=[[p[i] for i in ORDER] for p in answer]
        if oracle:require(ordered==[[r[j+1] for r in oracle] for j in range(steps)],'single-slot disagreement')
        gaps=[1000*(b-a) for a,b in zip([0]+offsets,offsets)]
        return dict(seconds=seconds,tok_s=steps*8/seconds,per_stream=steps/seconds,p50_ms=median(gaps),
                    p95_ms=sorted(gaps)[math.ceil(.95*steps)-1],first_ms=gaps[0],shuffle=shuffle,
                    sequence_sha256=sha256(json.dumps(ordered).encode()).hexdigest())
    warm=run(min(8,args.steps))
    data=[]
    for k in range(args.rounds+1):
        for i in reversed(ORDER):session.exit(i)
        for i in ORDER:
            restored=both(t.call(PREFIX+'host_prefix')(t.cache,t.rnn,i,args.depth,i+1,True))
            require(restored==[args.depth]*2,'restore failed')
            t.slots[i].length=args.depth
            session.controller.enter(i,length=args.depth,token=anchors[i])
        data.append(run(args.steps,k==args.rounds))
    require(len({t['sequence_sha256'] for t in data})==1,'reordered output changed')
    for i in ORDER:require(both(t.call(PREFIX+'drop_prefix')(t.cache,i+1))==[1,1],'drop failed')
    session.adapter.release()
    return dict(workspace_bytes=workspace,prefill_s=prefill,prefill_tok_s=8*args.depth/prefill,
                warm=warm,rounds=data,compact=bool(t.q8_status.get('compact',False)),
                after_free_mib=[v/(1<<20) for v in both(t.call(PREFIX+'free_bytes')())],
                medians={k:median(v[k] for v in data[:-1]) for k in ('tok_s','per_stream','p50_ms','p95_ms')})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,help='JSON array of eight distinct equal-length token arrays')
    p.add_argument('--depth',type=int,default=512)
    p.add_argument('--steps',type=int,default=128)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--verify',action='store_true',help='first compute an independent full-logits single-slot oracle')
    p.add_argument('--check',action='store_true',help='check files and inputs, without initializing CUDA')
    args=p.parse_args()
    require(1<=args.steps<=2048 and 1<=args.rounds<=20,'steps or rounds')
    require(args.depth>0 and args.depth%512==0 and args.depth+args.steps<=131200,'depth must be a multiple of 512 within capacity')
    graph=Path(os.environ['QV_GRAPH']).resolve()
    model=Path(os.environ['QV_MODEL']).resolve()
    local=os.getenv('MLC_DECODE8_LOCAL')=='1'
    layout,graph_hash=validate(model,graph,local)
    capacity=max(33280,args.depth+args.steps)
    vocab=json.loads((model/'mlc-chat-config.json').read_bytes())['active_vocab_size']
    rows=inputs(args.input,args.depth,vocab)
    report=dict(layout=layout,graph=graph_hash,depth=args.depth,steps=args.steps,
                synthetic=args.input is None,verified=args.verify and not args.check,
                local=local,compact=os.getenv('MLC_DECODE8_COMPACT')=='1',capacity=capacity)
    if not args.check:
        from v100_qwen4_long import RawProcessSession,LongTarget
        workers=RawProcessSession(2,entrypoint='mlc_llm.cli.worker')
        try:
            workers.init_ccl('nccl',0,1)
            t=LongTarget(workers,model,graph,capacity,8,512,'seal4',max_history=1)
            require(t.active_vocab==vocab and t.exchange_bytes==MAILBOX,'worker layout')
            with tempfile.NamedTemporaryFile(dir='/dev/shm',prefix='mlc-qwen4-bench8-') as f:
                os.fchmod(f.fileno(),0o600)
                os.ftruncate(f.fileno(),MAILBOX)
                info=os.stat(f.name,follow_symlinks=False)
                require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode)==0o600 and
                        info.st_nlink==1 and info.st_uid==os.geteuid() and
                        os.path.samestat(info,os.fstat(f.fileno())),'mailbox owner')
                require(both(t.call(TP+'open')(f.name))==[0,1],'mailbox open')
            report.update(calc(t,rows,args))
            t.release()
            counts=both(workers.get_global_func(TP+'close')())
            require(counts[0]==counts[1],'exchange mismatch')
        finally:
            workers.shutdown()
    print(json.dumps(report,allow_nan=False))

if __name__=='__main__':main()
