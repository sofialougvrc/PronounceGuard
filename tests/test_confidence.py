from pronounceguard.confidence import confidence_from_samples, sequence_disagreement


def test_confidence_rewards_consensus():
    high = confidence_from_samples(["A B C", "A B C", "A B C", "A B C"])
    low = confidence_from_samples(["A B C", "X Y Z", "A D C", "Q"])
    assert high > low
    assert 0.0 <= low <= 1.0


def test_sequence_disagreement_is_pairwise_per():
    disagreement = sequence_disagreement(["A B C", "A D C"])
    assert round(disagreement, 4) == round(1 / 3, 4)
