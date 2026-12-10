"""Backward-compatible re-export shim for InSAR processor."""

from sar_copilot.pipelines.insar.sbas_processor import InSARJobConfig, SBASProcessor

InSARProcessor = SBASProcessor

__all__ = ["InSARJobConfig", "InSARProcessor", "SBASProcessor"]
