"""GPU-to-GPU copy policy: STRATUM_P2P modes, IOMMU detection, host staging."""

import os
import unittest
from unittest import mock

import torch

from stratum import peer


class PeerPolicyTest(unittest.TestCase):
    def setUp(self):
        self._env = os.environ.pop(peer.ENV_VAR, None)
        peer.reset_peer_policy()

    def tearDown(self):
        os.environ.pop(peer.ENV_VAR, None)
        if self._env is not None:
            os.environ[peer.ENV_VAR] = self._env
        peer.reset_peer_policy()

    def _decide(self, mode, *, driver=True, iommu=None):
        if mode is not None:
            os.environ[peer.ENV_VAR] = mode
        peer.reset_peer_policy()
        with mock.patch.object(peer, "_driver_peer_access", return_value=driver), \
                mock.patch.object(peer, "iommu_translation_type",
                                  side_effect=lambda d: (iommu or {}).get(d)):
            return peer.peer_copy_allowed(1, 2)

    def test_auto_uses_peer_when_driver_allows_and_no_iommu(self):
        self.assertTrue(self._decide(None))

    def test_auto_refuses_peer_behind_translating_iommu(self):
        self.assertFalse(self._decide("auto", iommu={2: "DMA-FQ"}))

    def test_off_never_uses_peer(self):
        self.assertFalse(self._decide("off"))

    def test_on_overrides_iommu_detection(self):
        self.assertTrue(self._decide("on", iommu={1: "DMA"}))

    def test_no_driver_access_is_never_peer(self):
        self.assertFalse(self._decide("on", driver=False))

    def test_invalid_mode_raises(self):
        os.environ[peer.ENV_VAR] = "maybe"
        with self.assertRaises(ValueError):
            peer.p2p_mode()

    def test_same_device_is_allowed(self):
        os.environ[peer.ENV_VAR] = "off"
        self.assertTrue(peer.peer_copy_allowed(3, 3))

    def test_iommu_type_reads_sysfs(self):
        peer.reset_peer_policy()
        with mock.patch.object(peer, "pci_address", return_value="0000:01:00.0"), \
                mock.patch("builtins.open", mock.mock_open(read_data="DMA-FQ\n")) as opened:
            self.assertEqual(peer.iommu_translation_type(0), "DMA-FQ")
        opened.assert_called_once_with("/sys/bus/pci/devices/0000:01:00.0/iommu_group/type",
                                       encoding="ascii")
        peer.reset_peer_policy()
        with mock.patch.object(peer, "pci_address", return_value="0000:01:00.0"), \
                mock.patch("builtins.open", mock.mock_open(read_data="identity\n")):
            self.assertIsNone(peer.iommu_translation_type(0))

    def test_host_staging_pool_follows_policy(self):
        from stratum import host_staging
        with mock.patch.object(host_staging, "peer_copy_allowed", return_value=False) as allowed:
            self.assertFalse(host_staging._has_peer_access(1, 2))
        allowed.assert_called_once_with(1, 2)

    def test_cpu_to_device_is_plain_copy(self):
        t = torch.arange(4.0)
        self.assertTrue(torch.equal(peer.to_device(t, "cpu"), t))


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "two CUDA devices required")
class PeerStagedCopyTest(unittest.TestCase):
    def setUp(self):
        self._env = os.environ.get(peer.ENV_VAR)
        os.environ[peer.ENV_VAR] = "off"
        peer.reset_peer_policy()

    def tearDown(self):
        if self._env is None:
            os.environ.pop(peer.ENV_VAR, None)
        else:
            os.environ[peer.ENV_VAR] = self._env
        peer.reset_peer_policy()

    def test_staged_copy_goes_through_host_and_keeps_autograd(self):
        src = torch.randn(1000, device="cuda:0", requires_grad=True)
        seen = []
        real_to = torch.Tensor.to

        def spy(self, *args, **kwargs):
            seen.append(torch.device(args[0]) if args and isinstance(args[0], (str, torch.device))
                        else kwargs.get("device"))
            return real_to(self, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "to", spy):
            out = peer.to_device(src * 2, "cuda:1")
        self.assertEqual(out.device, torch.device("cuda:1"))
        self.assertEqual(seen[0], torch.device("cpu"))
        torch.testing.assert_close(out.cpu(), (src * 2).detach().cpu())
        (out * 3).sum().backward()
        torch.testing.assert_close(src.grad.cpu(), torch.full((1000,), 6.0))

    def test_pipeline_tree_move_uses_policy(self):
        from stratum.pipeline import _move_tensor_tree
        mask = {"cu_seqlens": torch.tensor([0, 3, 9], dtype=torch.int32, device="cuda:0"),
                "max_seqlen": 6}
        moved = _move_tensor_tree(mask, torch.device("cuda:1"))
        self.assertEqual(moved["cu_seqlens"].device, torch.device("cuda:1"))
        self.assertEqual(moved["cu_seqlens"].tolist(), [0, 3, 9])
        self.assertEqual(moved["max_seqlen"], 6)


if __name__ == "__main__":
    unittest.main()
