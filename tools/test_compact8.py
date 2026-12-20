"""CPU-only tests for the opt-in, independent TP2 eight-slot plan."""
import json
from pathlib import Path
import os
from types import SimpleNamespace
import sys
from unittest import TestCase,main
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'overlay/mlc-qwen4-exp/scripts'))
from mneme_kernels import prepare_planes

class Reply:
    def __init__(self,*values):
        self.values=values
    def debug_get_from_remote(self,index):
        return self.values[index]

class Fixture:
    def __init__(self,atomic=False):
        self.slots=[SimpleNamespace(index=i,length=0) for i in range(8)]
        self.session=SimpleNamespace(_sync_worker=lambda i:self.calls.append(('sync',i)))
        self.config={'quantization':'gguf_q4_k_m'}
        self.cache=None
        self.calls=[]
        self.memory=Reply(600<<20,440<<20)
        self.fail_open=False
        self.fail_descriptor=False
        self.params=[]
        self.modules={}
        self.add('lm_head',124160)
        for i in range(40):
            self.add(f'layer{i}.self_attn.o_proj',2048)
            if i<30:self.add(f'layer{i}.linear_attn.in_proj_qkvzab',6176)
        if atomic:self.add('layer.ple.value_proj',2048)
        self.native_layout={'schema_version':2,'modules':self.modules,'compatibility':{
            'q8_candidates':71 if atomic else 70,'q8_bytes':585883648 if atomic else 581427200}}
    def add(self,stem,n):
        self.modules[stem]=dict(shape=[n,2048],source_types=[8],packed_bytes=2176*n)
        for suffix,shape in [('packed',[2176*n]),('columns',[2048]),('rows',[n,2])]:
            self.params.append(dict(name=stem+'.'+suffix,shape=shape))
    def vm(self,name):
        if name!='_metadata':raise AssertionError(name)
        return lambda:Reply(json.dumps({'params':self.params}),None)
    def call(self,name):
        def fn(*args):
            if name=='mlc.qwen4_long_cache.resident_bytes':return Reply(1,1)
            if name=='mlc.qwen4_long_cache.free_bytes':return self.memory
            if name=='vm.builtin.tuple_getitem':return args[0][args[1]]
            self.calls.append((name,*args))
            if name=='mlc.gguf_native.planes.open_compact8':return Reply(1,0 if self.fail_open else 1)
            if name=='mlc.gguf_native.planes.close':return Reply(1,1)
            if name=='mlc.next.planes.head':return Reply(124160,124160)
            if name=='mlc.gguf_native.planes.prepare':
                n=args[1]['shape'][0]
                return Reply(n,0 if self.fail_descriptor else n)
            raise AssertionError(name)
        return fn

@patch.dict(os.environ,MLC_NATIVE_Q8_PLANES='1',MLC_NEXT_EXPAND='1',MLC_DECODE8_COMPACT='1',
            QV_Q8_CAP_MIB='600',QV_Q8_RESERVE_MIB='384')
class Compact8Tests(TestCase):
    def test_both_weights(self):
        for atomic in (False,True):
            t=Fixture(atomic)
            self.assertEqual(prepare_planes(t),6176*2176)
            self.assertEqual(t.q8_status['logical_bytes'],585883648 if atomic else 581427200)
            self.assertEqual(t.q8_status['selected'],71 if atomic else 70)
            self.assertTrue(t.q8_status['head'] and t.q8_status['compact'])
            self.assertEqual(t.calls[0],('mlc.gguf_native.planes.open_compact8',t.q8_status['logical_bytes']))
            self.assertEqual(t.calls[-2:],[('sync',0),('sync',1)])
    def test_limit_and_reserve(self):
        t=Fixture()
        t.memory=Reply(1<<30,(384<<20)+6176*2176-1)
        self.assertEqual(prepare_planes(t),0)
        self.assertFalse(t.calls)
        t.memory=Reply(1<<30,(384<<20)+6176*2176)
        with patch.dict(os.environ,QV_Q8_CAP_MIB='128'):
            self.assertEqual(prepare_planes(t),6176*2176)
            self.assertLessEqual(t.q8_status['logical_bytes'],128<<20)
            self.assertFalse(t.q8_status['head'])
    def test_reject_other_widths(self):
        t=Fixture()
        t.slots=t.slots[:2]
        with self.assertRaises(ValueError):prepare_planes(t)
        self.assertFalse(t.calls)
    def test_one_rank_declines(self):
        t=Fixture()
        t.fail_open=True
        with self.assertWarns(RuntimeWarning):self.assertEqual(prepare_planes(t),0)
        self.assertEqual(t.calls[-1],('mlc.gguf_native.planes.close',))
    def test_no_silent_fallback_after_head(self):
        t=Fixture()
        t.fail_descriptor=True
        with self.assertRaisesRegex(RuntimeError,'restart workers'):prepare_planes(t)
    def test_no_partial_plan_on_bad_layout(self):
        t=Fixture()
        t.modules['layer0.self_attn.o_proj']['source_types']=[13]
        with self.assertRaisesRegex(RuntimeError,'module plan'):prepare_planes(t)
        self.assertFalse(t.calls)

if __name__=='__main__':main()
