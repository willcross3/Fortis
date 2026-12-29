"""Offline Vulkan selection and fallback tests. No GPU or model required."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from engine import hardware, llama_engine


class VulkanTests(unittest.TestCase):
    def test_marker_and_import_required(self):
        with patch.object(hardware, "vulkan_marker_exists", return_value=False):
            self.assertFalse(hardware.can_use_vulkan())
        with patch.object(hardware, "vulkan_marker_exists", return_value=True):
            with patch.dict(sys.modules, {"llama_cpp": types.ModuleType("llama_cpp")}):
                self.assertTrue(hardware.can_use_vulkan())
            with patch.dict(sys.modules, {"llama_cpp": None}):
                self.assertFalse(hardware.can_use_vulkan())

    def test_auto_layers_and_explicit_override(self):
        with patch.object(hardware, "can_use_vulkan", return_value=True), \
             patch.object(llama_engine.settings, "n_gpu_layers", -1):
            self.assertEqual(llama_engine._auto_gpu_layers(), 999)
        with patch.object(llama_engine.settings, "n_gpu_layers", 12):
            self.assertEqual(llama_engine._auto_gpu_layers(), 12)

    def test_amd_memory_used_for_tier_detection(self):
        with patch.object(hardware, "_vram_gb", return_value=0), \
             patch.object(hardware, "_amd_devices", return_value=[8.0]), \
             patch.object(hardware, "_ram_gb", return_value=16):
            hw = hardware.detect()
            self.assertTrue(hw.has_amd)
            self.assertFalse(hw.has_nvidia)
            self.assertEqual(hw.vram_gb, 8.0)

    def test_vulkan_retries_with_fewer_layers(self):
        attempts = []
        fake = types.ModuleType("llama_cpp")

        class FakeLlama:
            def __init__(self, **kwargs):
                attempts.append(kwargs["n_gpu_layers"])
                if len(attempts) < 3:
                    raise RuntimeError("Vulkan out of memory")

            def create_chat_completion(self, **kwargs):
                return {}

        fake.Llama = FakeLlama
        saved = dict(llama_engine._STATE)
        try:
            llama_engine._STATE.update(model=None, path=None, error=None, offload_level=None)
            with tempfile.TemporaryDirectory() as tmp:
                model = Path(tmp) / "test.gguf"
                model.write_bytes(b"test")
                with patch.dict(sys.modules, {"llama_cpp": fake}), \
                     patch.object(hardware, "can_use_vulkan", return_value=True), \
                     patch.object(llama_engine, "current_model_path", return_value=str(model)), \
                     patch.object(llama_engine.settings, "n_gpu_layers", -1):
                    llama_engine._load_sync()
            self.assertEqual(attempts, [999, 32, 16])
            self.assertEqual(llama_engine._STATE["offload_level"], 16)
        finally:
            llama_engine._STATE.clear()
            llama_engine._STATE.update(saved)

    def test_non_gpu_error_is_not_retried(self):
        self.assertFalse(llama_engine._is_cuda_oom_error(ValueError("invalid model header")))


if __name__ == "__main__":
    unittest.main()
