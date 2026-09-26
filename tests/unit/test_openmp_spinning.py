"""The native library bounds libgomp's spin-wait before it loads (railnet/csrc/builder.py):
with the default, idle OpenMP threads crowd out the working ones whenever something else
keeps a core busy. A wait policy the user chose is left alone."""

from __future__ import annotations

from railnet.csrc.builder import OPENMP_SPINCOUNT, _bound_openmp_spinning


def test_sets_the_spin_count_when_nothing_is_chosen():
    env: dict = {}
    assert _bound_openmp_spinning(env) is True
    assert env == {"GOMP_SPINCOUNT": OPENMP_SPINCOUNT}


def test_leaves_a_users_choice_alone():
    for chosen in ({"GOMP_SPINCOUNT": "300000"}, {"OMP_WAIT_POLICY": "active"}):
        env = dict(chosen)
        assert _bound_openmp_spinning(env) is False
        assert env == chosen
