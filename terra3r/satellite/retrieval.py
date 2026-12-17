"""Explicit integration points for AnyLoc/RoMa-style initialisation."""
from __future__ import annotations


class SatelliteRetriever:
    def build_index(self, dop, metadata):
        raise NotImplementedError

    def retrieve(self, uav_image, topk=5):
        raise NotImplementedError


class CrossViewMatcher:
    def match(self, uav_image, satellite_image):
        raise NotImplementedError


class RoMaV2Matcher(CrossViewMatcher):
    """Reserved interface: no RoMa weights or synthetic matches are bundled."""
    def match(self, uav_image, satellite_image):
        raise NotImplementedError('RoMa v2 is not integrated; provide an external verified match result')
