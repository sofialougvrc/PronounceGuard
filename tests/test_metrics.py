from pronounceguard.metrics import phoneme_error_rate


def test_per_exact_match_is_zero():
    assert phoneme_error_rate("B A1 Y A0 N I0", "B A1 Y A0 N I0") == 0.0


def test_per_counts_substitution_and_insertion():
    assert phoneme_error_rate("A B C", "A D C E") == 2 / 3


def test_per_empty_reference():
    assert phoneme_error_rate("", "") == 0.0
    assert phoneme_error_rate("", "A") == 1.0
