import numpy as np
from rdagent.scenarios.qlib.proposal.bandit import LinearThompsonTwoArm


def test_repeated_observations_use_prior_mean_once() -> None:
    bandit = LinearThompsonTwoArm(dim=1)
    for _ in range(2):
        bandit.update("factor", np.array([1.0]), 2.0)

    # Unit prior precision plus two unit-precision observations of 2.
    np.testing.assert_allclose(bandit.mean["factor"], [4.0 / 3.0])


def test_online_posterior_matches_batch_solution() -> None:
    prior_var, noise_var = 10.0, 0.5
    bandit = LinearThompsonTwoArm(dim=2, prior_var=prior_var, noise_var=noise_var)
    contexts = np.array([[1.0, 0.5], [2.0, -1.0], [-0.5, 1.5]])
    rewards = np.array([0.1, -0.2, 0.3])

    for x, reward in zip(contexts, rewards, strict=True):
        bandit.update("model", x, reward)

    precision = np.eye(2) / prior_var + contexts.T @ contexts / noise_var
    expected = np.linalg.solve(precision, contexts.T @ rewards / noise_var)
    np.testing.assert_allclose(bandit.precision["model"], precision)
    np.testing.assert_allclose(bandit.mean["model"], expected)
    np.testing.assert_array_equal(bandit.mean["factor"], np.zeros(2))
    np.testing.assert_array_equal(bandit.precision["factor"], np.eye(2) / prior_var)
