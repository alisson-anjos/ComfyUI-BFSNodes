import sys, time
from pathlib import Path
import pytest
sys.path[:0] = [str(Path(__file__).parents[1])]
import minimax_h3_run_metrics as metrics


class Executor:
    class_obj = None
    def __init__(self, fail=False, pause=0):
        self.fail, self.pause = fail, pause
    def __call__(self, noise, latent, sampler, sigmas, mask, callback, disable_pbar, seed, latent_shapes=None):
        assert (noise, latent, sampler, mask, disable_pbar, seed) == ('n', 'l', 's', 'm', True, 7)
        for step in range(len(sigmas)-1):
            time.sleep(self.pause)
            callback(step, 'x0', 'x', len(sigmas)-1)
            if self.fail: raise RuntimeError('interrupted')
        return 'video'


def run(executor, report, callback=None, read=lambda device: {}):
    return metrics.outer_sample(report, read=read)(executor, 'n', 'l', 's', [1, .6, .3, 0], 'm', callback, True, 7,
                                                   latent_shapes=[(1, 24, 7, 30, 52), (1, 32, 2, 35)])


def test_reports_every_step_and_keeps_the_sampler_untouched():
    events, steps = [], []
    assert run(Executor(pause=.02), events.append, lambda *a: steps.append(a)) == 'video'
    assert steps == [(i, 'x0', 'x', 3) for i in range(3)]
    assert [(e['state'], e['step']) for e in events] == [('running', 0), ('running', 1), ('running', 2), ('running', 3), ('finished', 3)]
    last = events[-1]
    assert (last['width'], last['height'], last['frames']) == (832, 480, 22)
    assert last['elapsed'] >= last['first_step']+2*last['step_seconds'] > 0
    assert events[1]['step_seconds'] is None


def test_peak_between_steps_is_kept():
    start = time.perf_counter()
    peak = lambda device: dict(vram=9 if .3 < time.perf_counter()-start < 1.2 else 2, vram_total=10)
    events = []
    run(Executor(pause=.6), events.append, read=peak)
    assert events[0]['vram'] == 2 and events[-1]['vram'] == 9 and events[-1]['vram_total'] == 10


def test_interrupted_run_is_reported_and_still_raises():
    events = []
    with pytest.raises(RuntimeError, match='interrupted'): run(Executor(fail=True), events.append)
    assert events[-1]['state'] == 'stopped' and events[-1]['step'] == 1


def test_a_broken_panel_never_stops_the_run():
    def broken(data): raise OSError('no browser')
    assert run(Executor(), broken) == 'video'


def test_not_installed_without_panel_or_on_old_comfyui():
    class Model:
        def add_wrapper_with_key(self, *a): raise AssertionError
    metrics.install(Model(), None)
    metrics.install(object(), print)


def test_attention_that_ran_is_reported_from_zero_on_every_run():
    used, events = {'left from the previous run': 5}, []
    def executor(*a, **k):
        used['kitchen full'] = 40; used['spark-attn'] = 260
    executor.class_obj = None
    metrics.outer_sample(events.append, read=lambda d: {}, used=used, settings=dict(strength=2.0))(executor, 'n', 'l', 's', [1, 0])
    assert events[-1]['attention'] == [('spark-attn', 260), ('kitchen full', 40)] and events[-1]['settings'] == {'strength': 2.0}


def test_package_has_a_version():
    assert metrics.package().split()[-1][0].isdigit()
