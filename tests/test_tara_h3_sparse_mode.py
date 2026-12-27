import pathlib
import sys
import time
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
import minimax_h3_native_temporal as nt


def pick(monkeypatch, dense, sparse, key='k'):
    now, calls = [0.0], []
    def run(name, cost):
        def f():
            calls.append(name)
            now[0] += cost
        return f
    choice = nt.pick_kernel(key, [('dense', run('dense', dense), None), ('sparse', run('sparse', sparse), None)], clock=lambda: now[0])[0]
    return choice, calls


@pytest.mark.parametrize('dense,sparse,expected', [(1, 2, 'dense'), (2, 1, 'sparse'), (1, 1, 'dense'), (1, 0.97, 'dense')])
def test_pick_fastest_with_dense_winning_ties(monkeypatch, dense, sparse, expected):
    monkeypatch.setattr(nt, 'KERNEL_CHOICES', {})
    assert pick(monkeypatch, dense, sparse)[0] == expected


def test_choice_is_measured_once(monkeypatch):
    monkeypatch.setattr(nt, 'KERNEL_CHOICES', {})
    assert len(pick(monkeypatch, 1, 2)[1]) == 4
    choice, calls = pick(monkeypatch, 5, 1)
    assert choice == 'dense' and calls == []


def test_unknown_mode():
    with pytest.raises(ValueError):
        nt.patch_temporal_model(None, sparse_attention='maybe')


def test_new_input_keeps_saved_widget_order():
    names = [n for n in nt.BFSMiniMaxH3NativeTemporal.INPUT_TYPES()['optional'] if n != 'reference_frames']
    assert names[-3:] == ['reference_mass', 'sparse_attention', 'temporal_pruning']


def boom(*a, **k):
    raise RuntimeError('not available')


@pytest.mark.parametrize('dense,sparse,expected', [(boom, lambda: 0, 'sparse'), (lambda: 0, boom, 'dense')])
def test_a_kernel_that_fails_is_never_picked(monkeypatch, dense, sparse, expected):
    monkeypatch.setattr(nt, 'KERNEL_CHOICES', {})
    assert nt.pick_kernel('k', [('dense', dense, None), ('sparse', sparse, None)])[0] == expected


def test_clear_error_when_nothing_works(monkeypatch):
    monkeypatch.setattr(nt, 'KERNEL_CHOICES', {})
    with pytest.raises(RuntimeError, match='flex'):
        nt.pick_kernel('k', [('dense', boom, None), ('sparse', None, 'not used')])
    assert nt.KERNEL_CHOICES == {}


class Spark:
    __name__ = 'spark'
    spark_attn, topk_ratio, tau, extra_tokens = True, 0.2, 1.3, 256
    def dense_reason(self, *a): return None
    def sinks(self, *a): return None, (0, 0)
    def log_once(self, *a): pass


def run_override(monkeypatch, *, has_triton, has_sage, has_flash, has_kitchen, full=False, pruning='off', blocked=None, auto=True):
    """One attention call with spark-attn connected on a machine that lacks some kernels."""
    from types import SimpleNamespace
    import comfy_kitchen as ck
    used, reports = [], []
    monkeypatch.setattr(nt.importlib.util, 'find_spec', lambda name, *a: object() if has_sage else None)
    ctx = SimpleNamespace(times=torch.zeros(1, 16), strength=2.0, window=0.2, falloff=0.25, cap=10.0)
    def partitions(q, k, v, plan, flash=None, **kw):
        name = {nt.fast.sage_with_lse: 'sage partitions', nt.fast.efficient_with_lse: 'efficient'}.get(flash, 'flash')
        if (name == 'sage partitions' and not has_sage) or (name == 'flash' and not has_flash):
            raise ImportError(name)
        used.append(name)
        time.sleep({'sage partitions': .01, 'flash': .06}.get(name, 0))
        return q
    monkeypatch.setattr(nt, 'KERNEL_CHOICES', {})
    monkeypatch.setattr(ck, 'sol_attn_is_available', lambda *a: True)
    monkeypatch.setattr(nt.sol.native_kernel, 'supports_spark', lambda q: has_kitchen)
    monkeypatch.setattr(nt.sol, 'attention', lambda q, *a, **k: (used.append('spark' if k['temporal_pruning'] == 'off' else 'spark pruned'), time.sleep(.15), q)[2])
    monkeypatch.setattr(nt.sol, 'pruning_blocked', lambda *a: blocked)
    monkeypatch.setattr(nt.fast, 'attention', partitions)
    monkeypatch.setattr(nt, 'fused', SimpleNamespace(attention=lambda q, *a: (used.append('sage fused'), time.sleep(.002), q)[2]) if has_triton else None)
    def native(kind, q, *a, **k):
        assert kind == 'spark' and k['_exact_all_keys'] and k['preserve_mass']
        if not full:
            return None
        used.append('kitchen full')
        return q
    monkeypatch.setattr(nt.sol.native_kernel, 'run', native)
    q = torch.zeros(1, 2, 16, 128)
    override = nt.attention_override(ctx, backend=nt.SOL_BACKEND, plan=SimpleNamespace(preserve_mass=True, mass_log=0.0),
                                     sparse_patch=Spark(), dense_backend=nt.BACKENDS[4], auto_sparse=auto, log_first=True, temporal_pruning=pruning,
                                     report=reports.append)
    override(None, q, q, q, 2, skip_reshape=True, skip_output_reshape=True, transformer_options={'block_index': 0})
    if pruning != 'off' and blocked is None:
        assert used == ['spark pruned']  # nothing else was measured
    return used[-1], reports


def test_full_kitchen_kernel_needs_no_triton_or_sage(monkeypatch):
    pytest.importorskip('comfy_kitchen')
    used, reports = run_override(monkeypatch, has_triton=False, has_sage=False, has_flash=True, has_kitchen=True, full=True)
    assert used == 'kitchen full'


def test_slightly_faster_sparse_does_not_replace_complete_attention(monkeypatch):
    monkeypatch.setattr(nt, 'KERNEL_CHOICES', {})
    now = [0.0]
    def cost(x):
        return lambda: now.__setitem__(0, now[0]+x)
    pick = lambda key, sparse: nt.pick_kernel(key, [('kitchen full', cost(1), None), ('spark-attn', cost(sparse), None)], clock=lambda: now[0])[0]
    assert pick('a', .9) == 'kitchen full' and pick('b', .7) == 'spark-attn'


@pytest.mark.parametrize('machine,expected', [
    (dict(has_triton=True, has_sage=True, has_flash=True, has_kitchen=True), 'sage fused'),
    (dict(has_triton=False, has_sage=True, has_flash=True, has_kitchen=True), 'sage partitions'),
    (dict(has_triton=False, has_sage=False, has_flash=True, has_kitchen=True), 'flash'),
    (dict(has_triton=False, has_sage=False, has_flash=False, has_kitchen=False), 'efficient'),
    (dict(has_triton=False, has_sage=False, has_flash=True, has_kitchen=False), 'flash'),
])
def test_machines_without_some_kernels(monkeypatch, machine, expected):
    pytest.importorskip('comfy_kitchen')
    used, reports = run_override(monkeypatch, **machine)
    assert used == expected
    if machine['has_flash']:
        rows = {row['name']: row for row in reports[0]['kernels']}
        assert set(rows) == {'sage fused', 'sage partitions', 'flash partitions', 'kitchen full', 'spark-attn'}
        assert sum(row['used'] for row in rows.values()) == 1
        assert ('not available' in rows['sage fused']['note']) == (not machine['has_triton'])
        assert (rows['spark-attn']['ms'] is None) == (not machine['has_kitchen'])


def test_unavailable_kernel_reads_calmly_and_keeps_the_reason(monkeypatch, capsys):
    monkeypatch.setattr(nt, 'KERNEL_CHOICES', {})
    def broken(exc):
        def run(): raise exc
        return run
    name, rows = nt.pick_kernel('x', [('kitchen full', lambda: 0, None),
                                      ('flash partitions', broken(RuntimeError('USE_FLASH_ATTENTION was not enabled for build.')), None),
                                      ('sage partitions', broken(torch.cuda.OutOfMemoryError('out of memory')), None)])
    assert name == 'kitchen full'
    assert [row['note'] for row in rows] == ['', 'not available on this system', 'not enough memory']
    assert rows[1]['detail'] == 'USE_FLASH_ATTENTION was not enabled for build.'
    assert 'flash partitions (not available on this system: USE_FLASH_ATTENTION' in capsys.readouterr().out


MACHINE = dict(has_triton=True, has_sage=True, has_flash=True, has_kitchen=True)
PRUNE = 'auto (balanced 4096)'


@pytest.mark.parametrize('auto', [True, False])
def test_pruning_runs_whatever_the_sparse_choice_is(monkeypatch, capsys, auto):
    pytest.importorskip('comfy_kitchen')
    used, reports = run_override(monkeypatch, **MACHINE, pruning=PRUNE, auto=auto)
    row, = reports[0]['kernels']
    assert used == 'spark pruned' and row['name'] == 'spark-attn' and row['used']
    assert row['note'] == ('forced by temporal_pruning' if auto else 'forced by sparse_attention')
    assert nt.KERNEL_CHOICES == {} and 'NOT used' not in capsys.readouterr().out


def test_auto_still_measures_when_pruning_cannot_run(monkeypatch, capsys):
    pytest.importorskip('comfy_kitchen')
    used, reports = run_override(monkeypatch, **MACHINE, pruning=PRUNE, blocked='the clip is short')
    out = capsys.readouterr().out
    assert used == 'sage fused' and len(reports[0]['kernels']) == 5
    assert out.count('temporal pruning NOT used: the clip is short') == 1 and 'pruning ACTIVE' not in out


def test_pruning_without_spark_says_what_is_missing(monkeypatch, capsys):
    from types import SimpleNamespace
    ctx = SimpleNamespace(times=torch.zeros(1, 16), strength=2.0, window=0.2, falloff=0.25, cap=10.0)
    monkeypatch.setattr(nt.fast, 'attention', lambda q, *a, **k: q)
    q = torch.zeros(1, 2, 16, 128)
    nt.attention_override(ctx, backend=nt.BACKENDS[0], plan=SimpleNamespace(), log_first=True, temporal_pruning=PRUNE)(
        None, q, q, q, 2, skip_reshape=True, skip_output_reshape=True)
    assert capsys.readouterr().out.count('NOT used: it needs a connected Model Sparse Attention') == 1
