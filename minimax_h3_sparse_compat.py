"""Recognize only the official ComfyUI sol-attn / spark-attn wrappers and owned block hooks."""
import inspect


def is_spark(patch):
    return bool(getattr(patch, 'spark_attn', False))


def _validate_patch(patch):
    if patch.vsa or (patch.topk_ratio != 0 and not is_spark(patch)):
        raise ValueError('Native temporal alignment supports only sol-attn and spark-attn; SLA and VSA remain incompatible.')
    if is_spark(patch) and not (0.0 < float(patch.topk_ratio) < 1.0):
        raise ValueError('Native temporal alignment requires spark-attn topk_ratio in (0, 1).')


def official_sparse_module(obj):
    name = getattr(obj, '__module__', '')
    # ComfyUI's file loader uses the extensionless absolute path as the
    # module name for .py extras, rather than a dotted import name.
    leaf = name.replace('\\', '/').rsplit('/', 1)[-1]
    return leaf == 'nodes_sparse_attention' or leaf.endswith('.nodes_sparse_attention')


_warned = set()


def sparse_patches(override):
    """The sparse nodes stacked on this hook, last connected first, and what is under them."""
    patches = []
    while override is not None and official_sparse_module(override):
        if not getattr(override, '__qualname__', '').endswith('make_attention_override.<locals>.override'):
            raise ValueError('Unsupported sparse attention wrapper for native temporal alignment.')
        cells = inspect.getclosurevars(override).nonlocals
        patch = cells.get('patch')
        if patch is None or type(patch).__name__ != 'SparseAttnPatch' or not official_sparse_module(type(patch)):
            raise ValueError('Unable to identify the official sparse attention patch.')
        _validate_patch(patch)
        # The node re-installs itself while sampling, so one node can appear more than once.
        if not any(patch is seen for seen in patches):
            patches.append(patch)
        override = cells.get('previous')
    return patches, override


def unwrap_sol(override):
    """Use the last Model Sparse Attention node; extra ones are ignored with one log line."""
    patches, parent = sparse_patches(override)
    if len(patches) > 1 and len(patches) not in _warned:
        _warned.add(len(patches))
        print(f'[TARA-H3] {len(patches)} Model Sparse Attention nodes are connected to this model; '
              'using the last one and ignoring the others. You can remove the extra nodes.', flush=True)
    return parent, (patches[0] if patches else None)


def without_owned_blocks(options, patch):
    blocks = options.get('patches_replace', {}).get('dit', {})
    if not blocks:
        return options
    if patch is None:
        raise ValueError('Remove VSA and other attention/block replacement patches before native temporal alignment.')
    owners = [patch, *sparse_patches(options.get('optimized_attention_override'))[0]]
    for callback in blocks.values():
        if (not official_sparse_module(callback) or
                not getattr(callback, '__qualname__', '').endswith('make_h3_block_patch.<locals>.block_patch') or
                not any(inspect.getclosurevars(callback).nonlocals.get('patch') is owner for owner in owners)):
            raise ValueError('Native temporal alignment conflicts with another attention/block replacement patch.')
    # A per-evaluation copy bypasses only this node's producer hooks. That native
    # producer has no temporal Q/K bias; leaving it installed would bypass TARA-H3.
    return dict(options, patches_replace={**options['patches_replace'], 'dit': {}})


def selection(options):
    """Recover sparse state even when a later dense node replaced its override."""
    dense, patch = unwrap_sol(options.get('optimized_attention_override'))
    if patch is None:
        for callback in options.get('patches_replace', {}).get('dit', {}).values():
            if (official_sparse_module(callback) and
                    getattr(callback, '__qualname__', '').endswith('make_h3_block_patch.<locals>.block_patch')):
                candidate = inspect.getclosurevars(callback).nonlocals.get('patch')
                if candidate is not None and type(candidate).__name__ == 'SparseAttnPatch' and official_sparse_module(type(candidate)):
                    _validate_patch(candidate)
                    patch = candidate
                    break
    without_owned_blocks(options, patch)
    return dense, patch
