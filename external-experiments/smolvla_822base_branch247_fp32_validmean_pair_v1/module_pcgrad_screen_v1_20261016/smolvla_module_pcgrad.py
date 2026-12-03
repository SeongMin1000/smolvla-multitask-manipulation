"""Experimental blockwise two-task PCGrad; no training defaults are changed."""

from collections import defaultdict

from train_smolvla_same_color_pcgrad import compute_pcgrad


def parameter_module_groups(names):
    """Use one group per expert transformer layer and per remaining module."""
    if len(set(names)) != len(names):
        raise ValueError('Parameter names must be unique')
    groups = defaultdict(list)
    for i, name in enumerate(names):
        if 'lm_expert.layers.' in name:
            key = 'expert_layer_' + name.split('lm_expert.layers.')[1].split('.')[0]
        else:
            key = name.rsplit('.', 1)[0]
        groups[key].append(i)
    return dict(groups)


def compute_module_pcgrad(g1, g2, groups, eps=1e-12):
    """Apply canonical symmetric PCGrad independently in disjoint blocks.

    Every parameter must belong to exactly one block. Raw gradients are never
    modified in place. This changes the projection geometry from global PCGrad;
    it does not inherit all guarantees of the original global algorithm.
    """
    if len(g1) != len(g2):
        raise ValueError('Gradient lists must have the same length')
    indices = [i for group in groups.values() for i in group]
    if sorted(indices) != list(range(len(g1))) or any(not group for group in groups.values()):
        raise ValueError('Groups must partition every parameter exactly once')
    result1, result2, diagnostics = list(g1), list(g2), []
    for name, group in groups.items():
        a, b, dot, cosine, conflict = compute_pcgrad([g1[i] for i in group], [g2[i] for i in group], eps)
        for i, x, y in zip(group, a, b, strict=True):
            result1[i], result2[i] = x, y
        diagnostics.append(dict(module=name, tensors=len(group), dot=dot,
                                cosine=cosine, conflict=bool(conflict)))
    return result1, result2, diagnostics
