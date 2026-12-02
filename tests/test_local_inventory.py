from stratum.data.local_inventory import select


def test_selection_is_order_independent_and_covers_source_size_strata():
    rows = [{"kind": kind, "source_id": str(i), "bytes": size}
            for kind in ["codex", "claude"] for i, size in enumerate([10, 20, 30, 2_000_000, 3_000_000, 99_000_000])]
    selected = select(rows, per_stratum=1)
    assert selected == select(rows[::-1], per_stratum=1)
    assert set(selected) == {"codex", "claude"}
    for ids in selected.values():
        assert len(ids) == 2
        assert "5" not in ids
        assert any(i in ids for i in ["0", "1", "2"])
        assert any(i in ids for i in ["3", "4"])
