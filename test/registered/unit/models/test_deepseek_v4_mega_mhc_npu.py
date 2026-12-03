import sys
import types
import unittest
from unittest import mock

from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestNpuMegaMhcGate(unittest.TestCase):
    def setUp(self):
        mhc._npu_mega_mhc_provider.cache_clear()
        self.addCleanup(mhc._npu_mega_mhc_provider.cache_clear)
        self.enterContext(mock.patch.object(mhc, "_is_npu", True))
        self.enterContext(
            mock.patch.object(
                mhc, "is_batch_invariant_mode_enabled", return_value=False
            )
        )
        self.cfg = mhc.HcConfig(
            mult=4,
            sinkhorn_iters=20,
            eps=1e-6,
            rms_eps=1e-6,
            hidden=5120,
            pre_from_prev=True,
            cp_prefill=False,
        )

    def test_unavailable_provider_is_probed_once(self):
        for error in (ModuleNotFoundError, ImportError):
            with self.subTest(error=error):
                mhc._npu_mega_mhc_provider.cache_clear()
                with mock.patch("builtins.__import__", side_effect=error) as load:
                    first = mhc._can_use_mega_mhc(self.cfg)
                    second = mhc._can_use_mega_mhc(self.cfg)
                self.assertFalse(first)
                self.assertFalse(second)
                load.assert_called_once()
                self.assertEqual(load.call_args.args[0], "deep_gemm")

    def test_provider_without_mega_mhc_falls_back(self):
        provider = types.SimpleNamespace(get_num_sms=lambda: 32)
        with mock.patch.dict(sys.modules, {"deep_gemm": provider}):
            self.assertFalse(mhc._can_use_mega_mhc(self.cfg))

    def test_sms_count_is_checked_each_time(self):
        provider = types.SimpleNamespace(
            mega_mhc=mock.Mock(), get_num_sms=mock.Mock(side_effect=[32, 16])
        )
        with mock.patch.dict(sys.modules, {"deep_gemm": provider}):
            self.assertTrue(mhc._can_use_mega_mhc(self.cfg))
            self.assertFalse(mhc._can_use_mega_mhc(self.cfg))


if __name__ == "__main__":
    unittest.main()
