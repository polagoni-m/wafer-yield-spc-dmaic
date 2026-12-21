import numpy as np

from waferdmaic.spc import western_electric


def we(z):
    return western_electric(np.asarray(z, float), 0.0, 1.0)


def test_in_control_sequence_has_no_signals():
    r = we([0.5, -0.5, 0.3, -0.2, 0.1, -0.4, 0.2, -0.1, 0.6, -0.3])
    assert all(len(v) == 0 for v in r.values())


def test_rule1_beyond_three_sigma():
    r = we([0, 0, 3.2, 0, -3.5, 0])
    assert r[1] == [2, 4]


def test_rule1_exactly_three_sigma_is_not_a_signal():
    assert we([0, 3.0, 0])[1] == []


def test_rule2_two_of_three_beyond_two_sigma_same_side():
    r = we([0, 2.5, 0.1, 2.2, 0])
    assert r[2] == [3]
    # opposite sides do not count
    assert we([0, 2.5, -2.5, 0])[2] == []


def test_rule3_four_of_five_beyond_one_sigma_same_side():
    r = we([0, 1.5, 1.2, 0.2, 1.1, 1.3, 0])
    assert r[3] == [5]
    assert we([0, 1.5, -1.2, 1.1, -1.3, 1.4])[3] == []


def test_rule4_eight_in_a_row_same_side():
    r = we([0.1] * 7 + [0.2] + [-0.1])
    assert r[4] == [7]
    assert we([0.1] * 7 + [-0.2])[4] == []


def test_rule4_seven_in_a_row_is_not_enough():
    assert we([-0.1] + [0.1] * 7)[4] == []
    assert we([-0.1] + [0.1] * 8)[4] == [8]


def test_rule4_counts_each_extension():
    r = we([-0.3] * 10)
    assert r[4] == [7, 8, 9]


def test_per_point_sigma():
    x = np.array([0.0, 2.0, 0.0])
    sig = np.array([1.0, 0.5, 1.0])  # point 1 is 4 sigma away with its own limit width
    assert western_electric(x, 0.0, sig)[1] == [1]
