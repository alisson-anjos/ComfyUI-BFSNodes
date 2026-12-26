import sys
from pathlib import Path
from types import ModuleType,SimpleNamespace
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import minimax_h3_temporal_kernel as bridge


def fake_api(monkeypatch):
 api=ModuleType('comfy_kitchen.temporal_attention');api.VERSION='h3_native_temporal_kernel_v1';api.is_available=lambda d:True
 records=[]
 api.TemporalPolicy=lambda *args:args
 def dense(q,k,v,p,**kw):records.append(('dense',p,kw));return torch.ones(1,dtype=torch.bfloat16)
 def sol(q,k,v,p,**kw):records.append(('sol',p,kw));return torch.ones(1,dtype=torch.bfloat16)
 api.int8_attention=dense;api.sol_attn=sol
 monkeypatch.setitem(sys.modules,'comfy_kitchen.temporal_attention',api)
 return api,records


def test_bridge_uses_one_native_call_and_preserves_policy(monkeypatch):
 api,records=fake_api(monkeypatch)
 api.supports_spark=lambda d:True
 q=SimpleNamespace(device=torch.device('cuda'),dtype=torch.bfloat16)
 plan=SimpleNamespace(source_start=4,source_stop=10,target_start=12,target_stop=21,source_frame_rows=2,target_frame_rows=3,frame_times=(0.,.7,1.4))
 ctx=SimpleNamespace(strength=2.,window=.2,falloff=.25,cap=6.)
 bridge.run('dense',q,q,q,plan,ctx)
 bridge.run('sol',q,q,q,plan,ctx,tau=1.3,token_aug=256,sink_q=(0,1))
 bridge.run('spark',q,q,q,plan,ctx,tau=1.3,token_aug=0,sink_q=(0,1),topk_ratio=0.2,key_order_from=64)
 assert len(records)==3 and [r[0] for r in records]==['dense','sol','sol']
 assert records[0][1]==(4,10,12,21,2,3,(0.,.7,1.4),2.,.2,.25,6.)
 assert records[1][2]=={'tau':1.3,'token_aug':256,'sink_q':(0,1)}
 assert records[2][2]=={'tau':1.3,'token_aug':0,'sink_q':(0,1),'topk_ratio':0.2,'key_order_from':64}
 assert bridge.supports_spark(q) is True
 api.supports_spark=lambda d:False
 assert bridge.supports_spark(q) is False
 assert bridge.run('spark',q,q,q,plan,ctx,topk_ratio=0.2,key_order_from=64) is None
 ctx.strength=3.
 assert bridge.policy_for(api,plan,ctx)[7]==3.


def test_bridge_rejects_wrong_extension_version(monkeypatch):
 api,_=fake_api(monkeypatch);api.VERSION='unknown'
 q=SimpleNamespace(device=torch.device('cuda'))
 with pytest.raises(RuntimeError,match='version'):bridge.api_for(q)


def test_cpu_and_missing_binary_keep_compatibility_path(monkeypatch):
 assert bridge.api_for(torch.zeros(1)) is None
 api,_=fake_api(monkeypatch);api.is_available=lambda d:False
 monkeypatch.setattr(bridge.bootstrap,'ensure',lambda d:None)
 q=SimpleNamespace(device=torch.device('cuda'))
 assert bridge.api_for(q) is None


@pytest.mark.parametrize('old,online,expected',[('binary',True,'new'),('source',True,'new'),('binary',False,'installed'),(None,True,'installed')])
def test_older_installed_kernel_is_replaced_only_when_known_and_available(monkeypatch,tmp_path,old,online,expected):
 api,_=fake_api(monkeypatch);api.__file__=str(tmp_path/'temporal_attention.py')
 folder=tmp_path/'backends/cuda/native_temporal';folder.mkdir(parents=True)
 binary=folder/('libck_temporal_sm120'+('.dll' if sys.platform=='win32' else '.so'));binary.write_bytes(b'lib')
 source=folder/'sol_attn_exact_temporal.cu';source.write_bytes(b'src')
 monkeypatch.setattr(torch.cuda,'get_device_capability',lambda d=None:(12,0))
 known=[bridge.bootstrap.digest(binary if old=='binary' else source)] if old else []
 monkeypatch.setitem(bridge.bootstrap.MANIFEST,'superseded',known)
 monkeypatch.setattr(bridge,'_INSTALLED',{})
 new=ModuleType('new');calls=[]
 monkeypatch.setattr(bridge.bootstrap,'ensure',lambda d:calls.append(d) or (new if online else None))
 q=SimpleNamespace(device=torch.device('cuda'))
 assert bridge.api_for(q) is (new if expected=='new' else api)
 bridge.api_for(q);assert len(calls)==(1 if old else 0)


def test_prepare_model_runs_before_sampling_when_cuda_is_selected(monkeypatch):
 calls=[]
 monkeypatch.setattr(bridge,'api_for',lambda q:calls.append(q.device) or 'ready')
 assert bridge.prepare_model(SimpleNamespace(load_device=torch.device('cuda:0'))) == 'ready'
 assert calls==[torch.device('cuda:0')]
 assert bridge.prepare_model(SimpleNamespace(load_device=torch.device('cpu'))) is None
 assert bridge.prepare_model(SimpleNamespace()) is None
