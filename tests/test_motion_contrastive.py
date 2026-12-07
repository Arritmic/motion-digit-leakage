"""Physical-view invariants, contrastive pair rules and stable losses."""

# ruff: noqa: E402
import math

import pytest

torch = pytest.importorskip("torch")

from humidb_research.motion_contrastive import (
    MotionAugmenter,
    contrastive_loss,
    contrastive_masks,
    negative_log_weights,
    validate_negative_weighting,
)


def test_augmented_views_are_synchronized_nonwrapping_and_do_not_mutate():
    values = torch.arange(32).float()[None, None].repeat(20, 2, 1)
    original = values.clone()
    augmenter = MotionAugmenter(
        ("nacc__x", "gyro__x"), torch.ones(1, 2, 1), noise_std=0, shift_steps=2
    )
    torch.manual_seed(7)
    view = augmenter(values)
    torch.testing.assert_close(values, original)
    torch.testing.assert_close(view[:, 0], view[:, 1])
    assert (view.diff(dim=-1) >= 0).all()  # No circular roll to beginning/end.
    assert (view - values).abs().max() <= 2
    torch.manual_seed(7)
    torch.testing.assert_close(view, augmenter(values))


def test_noise_recomputes_magnitude_and_scalar_gravity():
    names = ("nacc__x", "nacc__y", "nacc__z", "nacc__magnitude", "grav__value", "grav__magnitude")
    values = torch.randn(4, 6, 32)
    augmenter = MotionAugmenter(names, torch.ones(1, 6, 1), noise_std=0.01, shift_steps=1)
    result = augmenter(values)
    torch.testing.assert_close(result[:, 3], torch.linalg.vector_norm(result[:, :3], dim=1))
    torch.testing.assert_close(result[:, 5], result[:, 4].abs())


def test_missing_source_axes_and_excessive_shift_are_rejected():
    with pytest.raises(ValueError, match="all source axes"):
        MotionAugmenter(
            ("nacc__x", "nacc__magnitude"), torch.ones(1, 2, 1), noise_std=0.01, shift_steps=0
        )
    aug = MotionAugmenter(("nacc__x",), torch.ones(1, 1, 1), noise_std=0, shift_steps=3)
    with pytest.raises(ValueError, match="one eighth"):
        aug(torch.zeros(2, 1, 16))


def test_constant_channel_noise_scale_is_zero_and_invalid_scales_fail():
    aug = MotionAugmenter(("grav__value",), torch.zeros(1, 1, 1), noise_std=0.01, shift_steps=0)
    x = torch.full((2, 1, 16), 9.81)
    torch.testing.assert_close(aug(x), x)
    with pytest.raises(ValueError, match="channel-aligned"):
        MotionAugmenter(("gyro__x",), torch.tensor([[[-1.0]]]), noise_std=0.01, shift_steps=0)


def test_cross_domain_positive_rules_do_not_make_same_digit_false_negatives():
    # digit 4 on phones A,A,B; digit 7 on phone B. Phone ID itself is never an input.
    positive, denominator, facts = contrastive_masks(
        4,
        device=torch.device("cpu"),
        labels=torch.tensor([4, 4, 4, 7]),
        domains=torch.tensor([0, 0, 1, 1]),
    )
    assert not positive[0, 0] and not denominator[0, 0]  # Exclude self.
    assert positive[0, 4]  # Same recording's other augmented view.
    assert positive[0, 2] and positive[0, 6]  # Same digit across device domains.
    assert not denominator[0, 1]  # Same digit, same phone: ignored, not negative.
    assert denominator[0, 3] and not positive[0, 3]  # Different digit: negative.
    assert facts["anchors_with_cross_recording_positive"] == 6


def test_simclr_uses_only_instance_identity():
    positive, denominator, _ = contrastive_masks(3, device=torch.device("cpu"))
    assert positive.sum(dim=1).tolist() == [1] * 6
    assert denominator.sum(dim=1).tolist() == [5] * 6
    with pytest.raises(ValueError, match="supervised"):
        contrastive_masks(3, device=torch.device("cpu"), domains=torch.arange(3))


def test_loss_matches_uniform_embedding_reference_and_has_finite_gradients():
    projected = torch.ones(6, 8, requires_grad=True)
    loss, _ = contrastive_loss(projected, temperature=0.1)
    assert loss.item() == pytest.approx(math.log(5))
    loss.backward()
    assert torch.isfinite(projected.grad).all()
    for temperature in (0.01, 0.1, 1):
        z = torch.randn(8, 8, requires_grad=True)
        loss, _ = contrastive_loss(
            z,
            temperature=temperature,
            labels=torch.tensor([0, 1, 0, 1]),
            domains=torch.tensor([0, 1, 1, 0]),
        )
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


def test_invalid_contrastive_batches_are_rejected():
    with pytest.raises(ValueError, match="two recordings"):
        contrastive_loss(torch.randn(2, 8), temperature=0.1)
    with pytest.raises(ValueError, match="two different digits"):
        contrastive_loss(torch.randn(8, 8), temperature=0.1, labels=torch.ones(4))


def test_manual_negative_weights_are_symmetric_priors_and_preserve_mass():
    labels = torch.tensor([4, 4, 9, 1])
    positive, denominator, _ = contrastive_masks(
        4, device=torch.device("cpu"), labels=labels, domains=torch.tensor([0, 0, 1, 2])
    )
    negative = denominator & ~positive
    weights, facts = negative_log_weights(
        torch.zeros(8, 8), negative, labels, pairs=("4:9",), pair_weight=2
    )
    w = weights.exp()
    assert w[0, 2] / w[0, 3] == pytest.approx(2)  # 4->9 emphasized over 4->1.
    assert w[2, 0] / w[2, 3] == pytest.approx(2)  # 9->4 also emphasized.
    assert weights[0, 1] == 0  # Ignored same-digit/same-domain unchanged.
    assert (weights[positive] == 0).all()
    torch.testing.assert_close(w.masked_fill(~negative, 0).sum(1), negative.sum(1).float())
    assert facts["listed_negative_pairs"] == 16
    assert facts["negative_weight_sum"] == pytest.approx(negative.sum().item())


def test_online_weights_prefer_similar_negatives_without_dropping_any():
    labels = torch.tensor([4, 9, 1])
    positive, denominator, _ = contrastive_masks(3, device=torch.device("cpu"), labels=labels)
    negative = denominator & ~positive
    sim = torch.zeros(6, 6, requires_grad=True)
    with torch.no_grad():
        sim[0, 1], sim[0, 2] = 0.8, -0.8
    logw, _ = negative_log_weights(sim, negative, labels, beta=2)
    assert not logw.requires_grad
    assert logw[0, 1].exp() / logw[0, 2].exp() == pytest.approx(math.exp(3.2))
    assert (logw[negative].exp() > 0).all()
    assert (logw[~negative] == 0).all()
    torch.testing.assert_close(logw.exp().masked_fill(~negative, 0).sum(1), negative.sum(1).float())


def test_weighted_loss_matches_explicit_reference_and_changes_gradient():
    torch.manual_seed(8)
    z = torch.randn(8, 5, requires_grad=True)
    labels = torch.tensor([4, 9, 4, 1])
    plain, _ = contrastive_loss(z, temperature=0.2, labels=labels)
    weighted, facts = contrastive_loss(
        z, temperature=0.2, labels=labels, negative_pairs=("4:9",), negative_pair_weight=2
    )
    normalized = torch.nn.functional.normalize(z, dim=1)
    logits = normalized @ normalized.T / 0.2
    repeated = labels.repeat(2)
    terms = []
    for i in range(8):
        positives = [j for j in range(8) if j != i and repeated[j] == repeated[i]]
        negatives = [j for j in range(8) if repeated[j] != repeated[i]]
        priors = [2 if {int(repeated[i]), int(repeated[j])} == {4, 9} else 1 for j in negatives]
        mean = sum(priors) / len(priors)
        denominator = sum(logits[i, j].exp() for j in positives) + sum(
            p / mean * logits[i, j].exp() for j, p in zip(negatives, priors, strict=True)
        )
        terms.append(denominator.log() - torch.stack([logits[i, j] for j in positives]).mean())
    torch.testing.assert_close(weighted, torch.stack(terms).mean())
    plain_grad = torch.autograd.grad(plain, z, retain_graph=True)[0]
    weighted_grad = torch.autograd.grad(weighted, z)[0]
    assert torch.isfinite(weighted_grad).all()
    assert not torch.allclose(plain_grad, weighted_grad)
    assert facts["negative_pairs"] > 0


def test_zero_hardness_preserves_original_loss_and_gradient_exactly():
    z = torch.randn(8, 5, requires_grad=True)
    labels = torch.tensor([0, 1, 0, 2])
    actual, _ = contrastive_loss(z, temperature=0.1, labels=labels)
    p, d, _ = contrastive_masks(4, device=z.device, labels=labels)
    norm = torch.nn.functional.normalize(z, dim=1)
    logits = norm @ norm.T / 0.1
    expected = -(
        (logits - logits.masked_fill(~d, -torch.inf).logsumexp(1, keepdim=True))
        .masked_fill(~p, 0)
        .sum(1)
        / p.sum(1)
    ).mean()
    assert torch.equal(actual, expected)
    assert torch.equal(
        torch.autograd.grad(actual, z, retain_graph=True)[0], torch.autograd.grad(expected, z)[0]
    )


@pytest.mark.parametrize(
    "pairs,weight,beta",
    [
        (("4:4",), 2, 0),
        (("4:9", "9:4"), 2, 0),
        (("4:10",), 2, 0),
        (("4:9",), 1, 0),
        ((), 2, 0),
        ((), 1, -1),
        ((), 1, float("nan")),
    ],
)
def test_invalid_negative_priors_fail(pairs, weight, beta):
    with pytest.raises(ValueError):
        validate_negative_weighting(pairs, weight, beta)


def test_hardening_refuses_label_free_ssl():
    with pytest.raises(ValueError, match="supervised"):
        contrastive_loss(torch.randn(6, 8), temperature=0.1, hard_negative_beta=2)
