from bench.workloads import make_workload


def test_deterministic():
    a = make_workload(50, "chat", 7)
    b = make_workload(50, "chat", 7)
    assert [r.prompt_ids for r in a] == [r.prompt_ids for r in b]
    assert [r.max_tokens for r in a] == [r.max_tokens for r in b]


def test_different_seed_differs():
    assert make_workload(10, "chat", 1)[0].prompt_ids != make_workload(10, "chat", 2)[0].prompt_ids


def test_bounds():
    for r in make_workload(300, "rag", 0):
        assert 16 <= len(r.prompt_ids) <= 8192 and 8 <= r.max_tokens <= 512


def test_shared_prefix_and_warmup_reuse():
    main = make_workload(40, "chat", 5, prefix_tokens=64, prefix_groups=3)
    warm = make_workload(6, "chat", 1005, prefix_seed=5, prefix_tokens=64, prefix_groups=3)
    by_group = {}
    for r in main:
        by_group.setdefault(r.prefix_group, set()).add(tuple(r.prompt_ids[:64]))
    assert all(len(v) == 1 for v in by_group.values())          # same group -> identical prefix
    assert len({next(iter(v)) for v in by_group.values()}) == len(by_group)  # groups differ
    for r in warm:                                              # warmup uses the same prefixes
        assert tuple(r.prompt_ids[:64]) in by_group[r.prefix_group]
