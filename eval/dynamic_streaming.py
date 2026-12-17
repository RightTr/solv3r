"""Configuration-driven construction of Terra3R dynamic-crop streaming.

This module deliberately does not implement AnyLoc or RoMa.  Retrieval mode
accepts only an externally verified ``SatelliteCrop`` and otherwise reports an
explicit failed initialization instead of fabricating a location.
"""
from __future__ import annotations

from terra3r.satellite import (CropUpdatePolicy, InitializationResult,
                                PriorAssistedInitializer, SatelliteCropManager)
from eval.streaming import TerraStreamingAlignment


def initialize_crop(manager, initialization, *, image_hw, prior=None, retrieval_crop=None):
    mode = initialization.get('mode', 'prior_assisted')
    if mode == 'prior_assisted':
        if prior is None:
            return InitializationResult(False, None, mode, None)
        settings = {**initialization.get('prior', {}), **initialization}
        initializer = PriorAssistedInitializer(
            manager, seed=initialization.get('seed', 42),
            xy_noise_std_m=settings.get('xy_noise_std_m', 10.),
            heading_noise_std_deg=settings.get('heading_noise_std_deg', 10.),
            agl_relative_noise_std=settings.get('agl_relative_noise_std', .2),
            ground_z=settings.get('vertical_origin_z', 0.),
            initial_padding_m=settings.get('initial_padding_m'),
        )
        return initializer.initialize(prior, image_hw)
    if mode == 'retrieval':
        if retrieval_crop is None:
            return InitializationResult(False, None, 'retrieval', None)
        return InitializationResult(True, retrieval_crop, 'retrieval', None)
    raise ValueError(f'unknown satellite initialization mode: {mode}')


def build_dynamic_streaming(model, dop_image, pixel_to_global, config, *, image_hw,
                            prior=None, retrieval_crop=None, **streaming_kwargs):
    """Create a causal dynamic session without changing Terra3R's network.

    Returns ``(solver, initialization)``.  A failed initialization returns
    ``(None, result)`` so callers must choose a fallback rather than silently
    consuming GT information or an invented retrieval match.
    """
    satellite = config.get('satellite', config)
    crop_settings = satellite.get('crop', {})
    manager = SatelliteCropManager(
        dop_image, pixel_to_global,
        patch_size=crop_settings.get('patch_size', 14),
        output_gsd=crop_settings.get('output_gsd'),
        expansion_ratio=crop_settings.get('expansion_ratio', 1.3),
        padding_m=crop_settings.get('padding_m', 10.),
        use_valid_mask=crop_settings.get('use_valid_mask', True),
    )
    result = initialize_crop(manager, satellite.get('initialization', {}), image_hw=image_hw,
                             prior=prior, retrieval_crop=retrieval_crop)
    if not result.success:
        return None, result
    streaming = satellite.get('streaming', {})
    policy = CropUpdatePolicy(
        mode=streaming.get('update_policy', 'per_window'),
        min_interval_frames=streaming.get('min_interval_frames', 3),
        max_interval_frames=streaming.get('max_interval_frames', 20),
        min_footprint_coverage=streaming.get('min_footprint_coverage', .8),
        heading_threshold_deg=streaming.get('heading_threshold_deg', 20.),
    )
    crop = result.crop
    solver = TerraStreamingAlignment(
        model, crop.image, crop.gsd, anchors=streaming_kwargs.pop('anchors', 6),
        crop_manager=manager, initial_crop=crop, crop_policy=policy,
        alignment_prior=result.alignment_prior,
        carry_alignment_state=satellite.get('alignment', {}).get('carry_alignment_state', True),
        **streaming_kwargs)
    return solver, result
