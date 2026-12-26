import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import minimax_h3_native_temporal as node


def make(strength=2.0, n=16):
    ctx = SimpleNamespace(times=torch.zeros(1, n), strength=strength, window=0.2, falloff=0.25, cap=6.0)
    q = torch.zeros(1, 2, n, 128)
    return ctx, q


def call(override, q, original=lambda *a, **k: 'native'):
    return override(original, q, q, q, 2, skip_reshape=True, skip_output_reshape=True, transformer_options={'block_index': 3})


def test_auto_prefers_kitchen_one_pass(monkeypatch):
    ctx, q = make()
    monkeypatch.setattr(node.sol.native_kernel, 'run', lambda kind, *a, **k: 'kitchen' if kind == 'dense' else None)
    assert call(node.attention_override(ctx, backend=node.AUTO, plan=object()), q) == 'kitchen'


def test_auto_falls_back_to_partitions_once(monkeypatch):
    ctx, q = make()
    calls = []
    monkeypatch.setattr(node.sol.native_kernel, 'run', lambda *a, **k: calls.append(1))
    monkeypatch.setattr(node, 'fused', None)
    monkeypatch.setattr(node.fast, 'attention', lambda *a, **k: 'partitions')
    failed = set()
    override = node.attention_override(ctx, backend=node.AUTO, plan=object(), failed=failed)
    assert call(override, q) == 'partitions' and call(override, q) == 'partitions'
    assert failed == {'kitchen'} and len(calls) == 1


def test_zero_strength_runs_the_selected_backend_unchanged(monkeypatch):
    ctx, q = make(strength=0.0)
    monkeypatch.setattr(node.sol.native_kernel, 'run', lambda *a, **k: 'kitchen')
    assert call(node.attention_override(ctx, backend=node.AUTO, plan=object()), q) == 'native'


def test_partitions_falls_back_from_triton_out_of_resources_and_flash_to_efficient(monkeypatch):
    import pytest

    class OutOfResources(Exception):
        __module__ = 'triton.runtime.errors'

    ctx, q = make()
    attempts = []

    def fake_attention(*a, flash=None, **k):
        if flash is node.fast.sage_with_lse:
            attempts.append('sage')
            raise OutOfResources('shared memory')
        if flash is None:
            attempts.append('flash')
            raise RuntimeError('FlashAttention only supports Ampere')
        if flash is node.fast.efficient_with_lse:
            attempts.append('efficient')
            return 'efficient'
        pytest.fail(f'Unexpected flash callable: {flash}')

    monkeypatch.setattr(node.fast, 'attention', fake_attention)
    failed = set()
    override = node.attention_override(ctx, backend=node.BACKENDS[3], plan=object(), failed=failed)
    assert call(override, q) == 'efficient'
    assert call(override, q) == 'efficient'
    assert failed == {'sage', 'flash'}
    assert attempts == ['sage', 'flash', 'efficient', 'efficient']


def test_partitions_does_not_swallow_value_error(monkeypatch):
    import pytest

    ctx, q = make()

    def fake_attention(*a, **k):
        raise ValueError('bad layout')

    monkeypatch.setattr(node.fast, 'attention', fake_attention)
    override = node.attention_override(ctx, backend=node.BACKENDS[3], plan=object(), failed=set())
    with pytest.raises(ValueError, match='bad layout'):
        call(override, q)


def test_efficient_with_lse_slices_padded_lse(monkeypatch):
    class _FakeCudaDevice:
        type = 'cuda'

    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape
            self.device = _FakeCudaDevice()

        def contiguous(self):
            return self

    q = _FakeTensor((1, 2, 11, 8))
    out_t = torch.zeros(1, 2, 11, 8)
    lse_padded = torch.arange(1 * 2 * 32, dtype=torch.float64).reshape(1, 2, 32)
    monkeypatch.setattr(
        torch.ops.aten._scaled_dot_product_efficient_attention,
        'default',
        lambda *a, **k: (out_t, lse_padded, None, None),
    )
    out, lse = node.fast.efficient_with_lse(q, q, q)
    assert out.shape == (1, 2, 11, 8)
    assert lse.shape == (1, 2, 11)
    assert lse.dtype == torch.float32
    torch.testing.assert_close(lse, lse_padded[..., :11].float())


def _fake_sage_module(monkeypatch, fn):
    import sys
    import types

    mod = types.ModuleType('sageattention')
    mod.sageattn = fn
    monkeypatch.setitem(sys.modules, 'sageattention', mod)


def test_sage_with_lse_single_tensor_raises_runtime_error(monkeypatch):
    q = torch.zeros(1, 2, 4, 8)
    _fake_sage_module(monkeypatch, lambda *a, **k: q)
    with pytest.raises(RuntimeError, match='ignored return_lse=True'):
        node.fast.sage_with_lse(q, q, q)


def test_sage_with_lse_type_error_raises_runtime_error(monkeypatch):
    q = torch.zeros(1, 2, 4, 8)

    def old_sage(*a, **k):
        raise TypeError("unexpected keyword argument 'return_lse'")

    _fake_sage_module(monkeypatch, old_sage)
    with pytest.raises(RuntimeError, match='does not support return_lse=True'):
        node.fast.sage_with_lse(q, q, q)


def test_sage_with_lse_returns_out_and_fp32_lse(monkeypatch):
    q = torch.zeros(1, 2, 4, 8)
    lse_in = torch.ones(1, 2, 4, dtype=torch.float64)
    _fake_sage_module(monkeypatch, lambda *a, **k: (q, lse_in))
    out, lse = node.fast.sage_with_lse(q, q, q)
    assert out is q
    assert lse.dtype == torch.float32
    torch.testing.assert_close(lse, lse_in.float())
