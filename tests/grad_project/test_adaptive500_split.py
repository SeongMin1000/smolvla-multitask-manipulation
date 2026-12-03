import pytest

from lerobot.grad_project.training.train_adaptive500_baseline import select_validation_groups


def test_grouped_split_preserves_task_counts_and_is_repeatable():
    # Mirrors actual500EP collection group sizes, including asymmetric groups.
    shapes = [(3, 3)] * 58 + [(2, 2)] * 18 + [(2, 3)] * 8 + [(3, 2)] * 8
    groups = {(i,): [{'task': 'slot'}] * a + [{'task': 'stack'}] * b
              for i, (a, b) in enumerate(shapes)}
    held = select_validation_groups(groups)
    assert held == select_validation_groups(groups)
    for task in ('slot', 'stack'):
        assert sum(e['task'] == task for k in held for e in groups[k]) == 25
        assert sum(e['task'] == task for k in groups if k not in held for e in groups[k]) == 225


def test_impossible_split_does_not_split_group():
    groups = {(0,): [{'task': 'slot'}] * 30 + [{'task': 'stack'}] * 30}
    with pytest.raises(ValueError, match='Cannot reserve'):
        select_validation_groups(groups)
