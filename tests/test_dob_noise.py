import random
from datetime import date

from generator.dob_noise import degrade_dob, swap_adjacent_digits


def test_swap_changes_the_date_but_keeps_the_digits():
    out = swap_adjacent_digits("1962-02-20", random.Random(1))
    assert out != "1962-02-20"
    assert sorted(out.replace("-", "")) == sorted("19620220")


def test_valid_only_swap_gives_a_real_date():
    for seed in range(50):
        out = swap_adjacent_digits("1962-02-20", random.Random(seed), valid_only=True)
        date.fromisoformat(out)


def test_degrade_kinds():
    d = date(1962, 2, 20)
    assert degrade_dob(d, {"blank": 1.0}, random.Random(1)) == ("", "blank")
    assert degrade_dob(d, {"year_only": 1.0}, random.Random(1)) == ("1962", "year_only")
    assert degrade_dob(d, {"complete": 1.0}, random.Random(1)) == ("1962-02-20", "complete")