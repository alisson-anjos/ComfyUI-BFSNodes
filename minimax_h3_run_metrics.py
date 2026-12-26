"""Time and memory of one sampler run, for the panel on the node. It only observes: the video does not change."""
import pathlib
import re
import threading
import time

KEY = 'tara_h3_run_metrics'
FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
PIXELS_PER_LATENT, FPS = 16, 24


def video_size(latent_shapes):
    """Output size from the video latent [batch, channels, time, height, width], or {}."""
    shape = list(latent_shapes[0]) if latent_shapes is not None and len(latent_shapes) else []
    if len(shape) != 5:
        return {}
    frames = sum(FRAMES_PER_LATENT[i % len(FRAMES_PER_LATENT)] for i in range(int(shape[2])))
    return dict(width=int(shape[4])*PIXELS_PER_LATENT, height=int(shape[3])*PIXELS_PER_LATENT, frames=frames,
                video_seconds=round(frames/FPS, 2))


def package():
    """Name and version of the installed node pack, such as "tara-h3 0.8.5"."""
    for folder in pathlib.Path(__file__).resolve().parents[:2]:
        try:
            text = (folder/'pyproject.toml').read_text(encoding='utf-8')
            return ' '.join(re.search(rf'^{key}\s*=\s*"([^"]+)"', text, re.M).group(1) for key in ('name', 'version'))
        except (OSError, AttributeError):
            pass
    return ''


def gpu_name(device):
    try:
        import torch
        return torch.cuda.get_device_name(device) if device is not None and device.type == 'cuda' else ''
    except Exception:
        return ''


def read_memory(device):
    """Bytes in use on the whole GPU (every program) and in system RAM. A value that cannot be read is left out."""
    found = {}
    try:
        import torch
        if device is not None and device.type == 'cuda':
            free, total = torch.cuda.mem_get_info(device)
            try:
                used = torch.cuda.device_memory_used(device)  # what nvidia-smi shows; needs pynvml
            except Exception:
                used = total-free  # can be off by more than 1 GB on Windows and WSL
            found.update(vram=used, vram_total=total)
    except Exception:
        pass
    try:
        import psutil
        memory = psutil.virtual_memory()
        found.update(ram=memory.total-memory.available, ram_total=memory.total)
    except Exception:
        pass
    return found


class MemoryPeak:
    """Highest memory use between start and stop, read four times per second in the background."""
    def __init__(self, read, interval=.25):
        self.read, self.interval, self.values = read, interval, {}
        self.lock, self.done = threading.Lock(), threading.Event()
        self.thread = threading.Thread(target=self._run, name='tara-run-metrics', daemon=True)

    def sample(self):
        now = self.read()
        with self.lock:
            for name, value in now.items():
                self.values[name] = max(value, self.values.get(name, 0))
            return dict(self.values)

    def _run(self):
        while not self.done.wait(self.interval):
            self.sample()

    def start(self):
        self.sample()
        self.thread.start()

    def stop(self):
        self.done.set()
        self.thread.join(timeout=2)
        return self.sample()


def outer_sample(report, read=read_memory, clock=time.perf_counter, used=None, settings=None):
    """ComfyUI OUTER_SAMPLE wrapper: the whole sampler run, model loading included."""
    def send(state, **data):
        try:
            report(dict(data, phase='metrics', state=state))
        except Exception:
            pass

    def wrapper(executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None, **kwargs):
        device = getattr(getattr(executor.class_obj, 'model_patcher', None), 'load_device', None)
        steps, ends = max(0, len(sigmas)-1), []
        try:
            size = video_size(kwargs.get('latent_shapes'))
        except Exception:
            size = {}
        size.update(gpu=gpu_name(device), package=package(), settings=settings or {})
        if used is not None:
            used.clear()
        memory = MemoryPeak(lambda: read(device))
        started = clock()

        def snapshot(now, peak):
            # The first step also loads the model and measures the kernels, so it is not in the average.
            return dict(size, attention=sorted((used or {}).items(), key=lambda item: -item[1]), steps=steps, step=len(ends), elapsed=now-started, first_step=ends[0]-started if ends else None,
                        step_seconds=(ends[-1]-ends[0])/(len(ends)-1) if len(ends) > 1 else None, **peak)

        def on_step(*args, **kw):
            result = callback(*args, **kw) if callback is not None else None
            ends.append(clock())
            send('running', **snapshot(ends[-1], memory.sample()))
            return result

        memory.start()
        send('running', **snapshot(started, memory.sample()))
        state = 'stopped'
        try:
            output = executor(noise, latent_image, sampler, sigmas, denoise_mask, on_step, disable_pbar, seed, **kwargs)
            state = 'finished'
            return output
        finally:
            peak = memory.stop()
            send(state, **snapshot(clock(), peak))
    return wrapper


def install(patched, report, used=None, settings=None):
    """Add the metrics to a cloned model. ComfyUI versions without sampler wrappers simply have no metrics."""
    if report is not None and hasattr(patched, 'add_wrapper_with_key'):
        patched.add_wrapper_with_key('outer_sample', KEY, outer_sample(report, used=used, settings=settings))
