import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rdagent.app.finetune.llm.conf import FT_RD_SETTING
from rdagent.components.coder.finetune import conf as ft_conf


class _FakeEnv:
    def __init__(self) -> None:
        self.conf = SimpleNamespace(extra_volumes={}, running_timeout_period="unset", enable_cache=None)
        self.prepared = False

    def prepare(self) -> None:
        self.prepared = True


class TestGetFtEnvTimeout(unittest.TestCase):
    def _get_env(self, **kwargs) -> _FakeEnv:
        with (
            patch.object(ft_conf, "FTDockerEnv", _FakeEnv),
            patch.object(ft_conf, "_get_standard_ft_volumes", return_value={}),
            patch.object(ft_conf, "FTCoderCoSTEERSettings", lambda: SimpleNamespace(env_type="docker")),
        ):
            return ft_conf.get_ft_env(**kwargs)

    def test_default_keeps_operation_timeout(self) -> None:
        env = self._get_env(enable_cache=False)
        self.assertEqual(env.conf.running_timeout_period, FT_RD_SETTING.full_timeout)
        self.assertFalse(env.conf.enable_cache)
        self.assertTrue(env.prepared)

    def test_none_means_no_time_limit(self) -> None:
        # The exact call ws_ft makes to launch a workspace with no time limit.
        env = self._get_env(running_timeout_period=None, enable_cache=False)
        self.assertIsNone(env.conf.running_timeout_period)
        self.assertFalse(env.conf.enable_cache)

    def test_explicit_value_overrides_operation_timeout(self) -> None:
        env = self._get_env(running_timeout_period=123, enable_cache=False)
        self.assertEqual(env.conf.running_timeout_period, 123)


if __name__ == "__main__":
    unittest.main()
