import sys
from pathlib import Path
from types import SimpleNamespace
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import minimax_h3_temporal_sol as sol
import minimax_h3_temporal_fast as fast
import minimax_h3_native_temporal_core as core
import minimax_h3_sparse_compat as compat

@pytest.mark.parametrize('strength,cap',[(2.,6.),(0.,6.),(2.,0.),(10.,6.)])
def test_temporal_sol_bias_matches_dense_policy(strength,cap):
 torch.manual_seed(14);frames,sf,tf=7,2,3;n=44
 pos=torch.zeros(n,3,dtype=torch.float64)
 times=torch.tensor([0,1,5,9,13,17,18],dtype=torch.float64)*5/3
 pos[4:18,0]=times.repeat_interleave(sf);pos[20:41,0]=times.repeat_interleave(tf)
 source=torch.zeros(n,dtype=torch.bool);source[4:18]=True
 target=torch.zeros(n,dtype=torch.bool);target[20:41]=True
 plan=fast.make_plan(pos,source,target,strength,.2,.25,cap)
 ctx=core.TemporalContext(pos[:,0].float()[None]/40,source[None],target[None],torch.ones(1,n,dtype=torch.bool),strength,.2,.25,cap)
 q,k,v=[torch.randn(1,2,n,128) for _ in range(3)]
 calls=[]
 def oracle(q,k,v,key_bias=None,**kw):
  assert kw['sink_blocks'][1]*64>=plan.source_stop
  assert kw['topk_ratio']==0. and kw['tail'] is True
  if key_bias is not None:
   assert key_bias.shape==(n,)
   assert torch.all(key_bias[~source]==0)
  calls.append(key_bias)
  return torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),attn_mask=None if key_bias is None else key_bias.view(1,1,1,-1)).transpose(1,2)
 actual=sol.attention(q,k,v,plan,ctx,tau=1.3,kernel=oracle)
 expected=core.dense_reference(q,k,v,ctx)
 torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
 assert len(calls)==(frames+1 if strength and cap else 1)
 # Repeat uses the compact cached biases and does not change the policy.
 torch.testing.assert_close(sol.attention(q,k,v,plan,ctx,tau=1.3,kernel=oracle),actual)


def make_sparse(vsa=False,topk=0.,spark=False,module='comfy_extras.nodes_sparse_attention'):
 SparseAttnPatch=type('SparseAttnPatch',(),{'__module__':module})
 patch=SparseAttnPatch();patch.vsa=vsa;patch.topk_ratio=topk;patch.spark_attn=spark
 previous=None
 def override(*args):return patch,previous,args
 override.__module__=module
 override.__qualname__='make_attention_override.<locals>.override'
 def block_patch(*args):return patch,args
 block_patch.__module__=override.__module__
 block_patch.__qualname__='make_h3_block_patch.<locals>.block_patch'
 return patch,override,block_patch


def test_only_sol_owned_hooks_are_bypassed_without_mutating_model():
 patch,override,block=make_sparse()
 options={'optimized_attention_override':override,'patches_replace':{'dit':{('double_block',0):block},'other':{'keep':1}}}
 dense,actual=compat.selection(options)
 assert dense is None and actual is patch
 copied=compat.without_owned_blocks(options,patch)
 assert copied['patches_replace']['dit']=={}
 assert copied['patches_replace']['other']=={'keep':1}
 assert options['patches_replace']['dit']
 # A dense selection applied after Sparse can hide the sparse closure; recover
 # the exact same state from the node's owned H3 block hook.
 hidden={**options,'optimized_attention_override':None}
 assert compat.selection(hidden)==(None,patch)
 unknown={**options,'patches_replace':{'dit':{'unknown':lambda:None}}}
 with pytest.raises(ValueError,match='another attention/block'):compat.selection(unknown)

@pytest.mark.parametrize('vsa,topk',[(True,0.),(False,.1)])
def test_vsa_and_sla_still_rejected(vsa,topk):
 _,override,block=make_sparse(vsa,topk)
 with pytest.raises(ValueError,match='only sol-attn and spark-attn'):compat.selection({'optimized_attention_override':override})
 with pytest.raises(ValueError,match='only sol-attn and spark-attn'):compat.selection({'patches_replace':{'dit':{'block':block}}})


def test_spark_attn_patch_is_accepted_and_invalid_topk_rejected():
 patch,override,block=make_sparse(vsa=False,topk=.2,spark=True)
 options={'optimized_attention_override':override,'patches_replace':{'dit':{('double_block',0):block}}}
 assert compat.is_spark(patch) is True
 assert compat.selection(options)==(None,patch)
 assert compat.selection({**options,'optimized_attention_override':None})==(None,patch)
 assert compat.without_owned_blocks(options,patch)['patches_replace']['dit']=={}
 for bad in (0.,1.,-0.1):
  _,bad_override,_=make_sparse(vsa=False,topk=bad,spark=True)
  with pytest.raises(ValueError,match='topk_ratio'):compat.selection({'optimized_attention_override':bad_override})


def test_temporal_spark_dispatches_native_and_zero_strength_fallback(monkeypatch):
 torch.manual_seed(14);frames,sf,tf=4,2,3;n=32
 pos=torch.zeros(n,3,dtype=torch.float64)
 times=torch.tensor([0,1,2,3],dtype=torch.float64)*5/3
 pos[4:12,0]=times.repeat_interleave(sf);pos[16:28,0]=times.repeat_interleave(tf)
 source=torch.zeros(n,dtype=torch.bool);source[4:12]=True
 target=torch.zeros(n,dtype=torch.bool);target[16:28]=True
 plan=fast.make_plan(pos,source,target,2.,.2,.25,6.)
 ctx2=core.TemporalContext(pos[:,0].float()[None]/40,source[None],target[None],torch.ones(1,n,dtype=torch.bool),2.,.2,.25,6.)
 ctx0=core.TemporalContext(pos[:,0].float()[None]/40,source[None],target[None],torch.ones(1,n,dtype=torch.bool),0.,.2,.25,6.)
 q,k,v=[torch.randn(1,2,n,128) for _ in range(3)]
 seen=[]
 monkeypatch.setattr(sol.native_kernel,'run',lambda kind,*a,**kw:(seen.append((kind,kw)),torch.zeros_like(q))[1])
 out=sol.attention(q,k,v,plan,ctx2,tau=1.3,token_aug=256,sink_q=(0,1),spark_attn=True,topk_ratio=0.2)
 assert out.shape==q.shape and len(seen)==1
 assert seen[0][0]=='spark'
 assert seen[0][1]['topk_ratio']==0.2 and seen[0][1]['token_aug']==0 and seen[0][1]['key_order_from']==64
 # Without native kernel: strength=0 runs official ck.sol_attn with key_order_from; active bias raises.
 monkeypatch.setattr(sol.native_kernel,'run',lambda *a,**kw:None)
 calls=[]
 def fake_ck(qs,ks,vs,**kw):calls.append(kw);return torch.zeros_like(qs)
 monkeypatch.setattr(sol,'sol_function',lambda:fake_ck)
 out0=sol.attention(q,k,v,plan,ctx0,tau=1.3,token_aug=256,sink_q=(0,1),spark_attn=True,topk_ratio=0.2)
 assert out0.shape==q.shape and len(calls)==1
 assert calls[0]['topk_ratio']==0.2 and calls[0]['token_aug']==0 and calls[0]['key_order_from']==64
 with pytest.raises(RuntimeError,match='ONE-PASS native extension with Spark support'):
  sol.attention(q,k,v,plan,ctx2,tau=1.3,sink_q=(0,1),spark_attn=True,topk_ratio=0.2)


@pytest.mark.parametrize('module',[
 '/home/alissonerdx/tools/ComfyUI/comfy_extras/nodes_sparse_attention',
 'C:\\ComfyUI\\comfy_extras\\nodes_sparse_attention',
 'nodes_sparse_attention',
 'comfy_extras.nodes_sparse_attention',
])
def test_comfy_file_loader_module_names_are_recognized(module):
 patch,override,block=make_sparse(module=module)
 options={'optimized_attention_override':override,'patches_replace':{'dit':{'block':block}}}
 assert compat.selection(options)==(None,patch)
 hidden={**options,'optimized_attention_override':None}
 assert compat.selection(hidden)==(None,patch)
 assert compat.without_owned_blocks(options,patch)['patches_replace']['dit']=={}

@pytest.mark.parametrize('module',['other_sparse_attention','nodes_sparse_attention_fake','/tmp/not_nodes_sparse_attention'])
def test_similar_unrelated_module_names_are_rejected(module):
 _,override,block=make_sparse(module=module)
 with pytest.raises(ValueError):compat.selection({'optimized_attention_override':override,'patches_replace':{'dit':{'block':block}}})


def test_actual_comfy_sparse_factories_under_file_loader_name():
 module='/home/alissonerdx/tools/ComfyUI/comfy_extras/nodes_sparse_attention'
 fixture=Path(__file__).parent/'fixtures/comfy_sparse_node_factories.py'
 namespace={'__name__':module}
 exec(compile(fixture.read_text(),str(fixture),'exec'),namespace)
 patch=namespace['SparseAttnPatch'](tau=1.3,topk_ratio=0.,vsa=False,sigma_start=1.,sigma_end=0.,min_tokens=12288,dense_blocks=set(),sink_conditioning='exact_kv_and_rows',extra_tokens=256,verbose=False)
 override=namespace['make_attention_override'](patch,None)
 block=namespace['make_h3_block_patch'](SimpleNamespace(),0,patch)
 options={'optimized_attention_override':override,'patches_replace':{'dit':{('double_block',0):block}}}
 assert compat.selection(options)==(None,patch)
 assert compat.without_owned_blocks(options,patch)['patches_replace']['dit']=={}
 assert options['patches_replace']['dit']


def load_sparse_factories():
 module='/opt/ComfyUI/comfy_extras/nodes_sparse_attention'
 fixture=Path(__file__).parent/'fixtures/comfy_sparse_node_factories.py'
 namespace={'__name__':module}
 exec(compile(fixture.read_text(),str(fixture),'exec'),namespace)
 def patch(**kw):
  return namespace['SparseAttnPatch'](**{**dict(tau=1.3,topk_ratio=0.,vsa=False,sigma_start=1.,sigma_end=0.,min_tokens=12288,dense_blocks=set(),sink_conditioning='exact_kv_and_rows',extra_tokens=256,verbose=False),**kw})
 return namespace,patch


@pytest.mark.parametrize('block_owner',[0,1])
def test_two_sparse_nodes_use_the_last_one_and_warn_once(capsys,block_owner):
 compat._warned.clear()
 ns,make=load_sparse_factories()
 first,last=make(tau=1.),make(tau=2.)
 dense=lambda *a,**k:None
 override=ns['make_attention_override'](last,ns['make_attention_override'](first,dense))
 block=ns['make_h3_block_patch'](SimpleNamespace(),0,(first,last)[block_owner])
 options={'optimized_attention_override':override,'patches_replace':{'dit':{('double_block',0):block}}}
 for _ in range(3):
  parent,patch=compat.selection(options)
  assert parent is dense and patch is last
  assert compat.without_owned_blocks(options,patch)['patches_replace']['dit']=={}
 assert capsys.readouterr().out.count('2 Model Sparse Attention nodes')==1
 foreign=ns['make_h3_block_patch'](SimpleNamespace(),0,make())
 with pytest.raises(ValueError,match='another attention/block'):
  compat.selection({**options,'patches_replace':{'dit':{'x':foreign}}})


def test_one_sparse_node_installed_twice_is_not_reported_as_two(capsys):
 compat._warned.clear()
 ns,make=load_sparse_factories();patch=make()
 override=ns['make_attention_override'](patch,ns['make_attention_override'](patch,None))
 assert compat.selection({'optimized_attention_override':override})==(None,patch)
 assert capsys.readouterr().out==''


def test_vsa_under_another_sparse_node_is_still_rejected():
 ns,make=load_sparse_factories()
 override=ns['make_attention_override'](make(),ns['make_attention_override'](make(vsa=True),None))
 with pytest.raises(ValueError,match='only sol-attn and spark-attn'):compat.selection({'optimized_attention_override':override})


def test_temporal_pruning_widget_and_validation():
 import minimax_h3_native_temporal as nt
 opt=nt.BFSMiniMaxH3NativeTemporal.INPUT_TYPES()['optional']
 assert list(opt.keys())[-1]=='temporal_pruning'
 choices,meta=opt['temporal_pruning']
 assert choices==['off','auto (balanced 4096)','fast (2048)']
 assert meta['default']=='off' and meta['advanced'] is True
 with pytest.raises(ValueError,match='temporal_pruning'):
  nt.patch_temporal_model(None,temporal_pruning='invalid-mode')


def test_temporal_pruning_forwarding_and_fallback(monkeypatch,capsys):
 torch.manual_seed(14);frames,sf,tf=4,2,3;n=32
 pos=torch.zeros(n,3,dtype=torch.float64)
 times=torch.tensor([0,1,2,3],dtype=torch.float64)*5/3
 pos[4:12,0]=times.repeat_interleave(sf);pos[16:28,0]=times.repeat_interleave(tf)
 source=torch.zeros(n,dtype=torch.bool);source[4:12]=True
 target=torch.zeros(n,dtype=torch.bool);target[16:28]=True
 plan=fast.make_plan(pos,source,target,2.,.2,.25,6.)
 ctx=core.TemporalContext(pos[:,0].float()[None]/40,source[None],target[None],torch.ones(1,n,dtype=torch.bool),2.,.2,.25,6.)
 q,k,v=[torch.randn(1,2,n,128) for _ in range(3)]
 seen=[]
 monkeypatch.setattr(sol.native_kernel,'supports_pruning',lambda _q:True)
 monkeypatch.setattr(sol.native_kernel,'run',lambda kind,*a,**kw:(seen.append((kind,kw)),torch.zeros_like(q))[1])
 def run(mode):
  for name in ('_pruned_active_logged','_pruned_skip_logged'):
   if hasattr(plan,name):delattr(plan,name)
  for _ in range(2):sol.attention(q,k,v,plan,ctx,tau=1.3,spark_attn=True,topk_ratio=0.2,temporal_pruning=mode)
  return seen[-1][1],[x for x in capsys.readouterr().out.splitlines() if 'temporal pruning' in x]
 kw,log=run('auto (balanced 4096)')  # 4 frames: too short, said once
 assert 'temporal_pruning_chunk' not in kw and len(log)==1 and 'NOT used' in log[0] and 'short' in log[0]
 kw,log=run('off')
 assert 'temporal_pruning_chunk' not in kw and not log
 monkeypatch.setattr(sol.pruned_kernel,'skip_reason',lambda *a:None)
 kw,log=run('auto (balanced 4096)')
 assert seen[-1][0]=='spark' and kw['temporal_pruning_chunk']==4096 and len(log)==1 and 'ACTIVE' in log[0]
 # When the binary has no pruning, the sidecar returning None falls through and says why.
 monkeypatch.setattr(sol.native_kernel,'supports_pruning',lambda _q:False)
 monkeypatch.setattr(sol.pruned_kernel,'run_spark',lambda *a,**kw:None)
 kw,log=run('fast (2048)')
 assert seen[-1][0]=='spark' and 'temporal_pruning_chunk' not in kw and len(log)==1 and 'no pruning' in log[0]


def test_temporal_pruning_skip_reasons():
 from types import SimpleNamespace as S
 reason=sol.pruned_kernel.skip_reason
 ctx=S(strength=2.,cap=6.)
 assert reason(S(frames=24),ctx,64+16385,64,4096) is None
 assert 'short' in reason(S(frames=23),ctx,64+16385,64,4096)
 assert 'tokens' in reason(S(frames=24),ctx,64+16384,64,4096)
 assert '0' in reason(S(frames=24),S(strength=0.,cap=6.),64+16385,64,4096)


def test_pruning_support_asks_the_binary(monkeypatch):
 from types import SimpleNamespace as S
 q=S(device='cuda');kernel=sol.native_kernel
 monkeypatch.setattr(kernel,'supports_spark',lambda _q:True)
 for api,expected in ((S(),False),(S(supports_temporal_pruning=lambda d:False),False),(S(supports_temporal_pruning=lambda d:True),True)):
  monkeypatch.setattr(kernel,'api_for',lambda _q,api=api:api)
  assert kernel.supports_pruning(q) is expected
