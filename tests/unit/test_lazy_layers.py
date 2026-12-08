"""The lazy layer list: layers load on demand, and with ``keep`` at most that many stay."""

from railnet.runtime.transformer import _LazyLinearsList


def _list(n=4):
    calls = []

    def loader(i):
        calls.append(i)
        return {"layer": i}

    return _LazyLinearsList(loader, n), calls


def test_default_caches_every_layer():
    lst, calls = _list()
    assert [lst[i]["layer"] for i in (0, 1, 0, 1)] == [0, 1, 0, 1]
    assert calls == [0, 1]


def test_keep_one_streams_layers():
    lst, calls = _list()
    lst.keep = 1
    assert [x["layer"] for x in lst] == [0, 1, 2, 3]
    assert [x["layer"] for x in lst] == [0, 1, 2, 3]
    assert calls == [0, 1, 2, 3, 0, 1, 2, 3]
    held = [x for x in list.__iter__(lst) if x is not None]
    assert held == [{"layer": 3}]


def test_keep_two_holds_the_last_two():
    lst, calls = _list()
    lst.keep = 2
    for i in (0, 1, 1, 2):
        lst[i]
    assert calls == [0, 1, 2]
    assert [i for i, x in enumerate(list.__iter__(lst)) if x is not None] == [1, 2]
