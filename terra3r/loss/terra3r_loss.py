"""Combine geometry, satellite alignment and matching losses."""
from contextlib import nullcontext

import torch
from torch import nn

from .satellite import satellite_loss
from .matching import matching_loss, direct_matching_loss
from .dsm import dsm_loss, centered_dsm_loss
from .solv3r_loss import solv3r_loss
from .geometry import relative_geometry_loss
from ..network.cameras import canonicalize_geometry


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_alignment=.2, lambda_matching=.1, lambda_geometry=1.,
                 matching_queries=128, matching_overlap_threshold=.1, matching_min_valid_fraction=.5,
                 matching_negative_radius_m=10., matching_mode="bce", matching_negative_margin_patches=3,
                 matching_s2u_weight=.5, matching_u2s_weight=.5, alignment_weights=None,
                 canonical_options=None, monitor_geometry=False,
                 geometry_weights=None, geometry_loss_mode="solv3r", sah_supervision="final", sah_refine_decay=0.6,
                 lambda_dsm=0., lambda_dsm_gradient=0.5, lambda_dsm_centered=0., dsm_centered_beta=2.):
        super().__init__()
        self.lambda_dsm_centered = lambda_dsm_centered
        self.dsm_centered_beta = dsm_centered_beta
        self.lambda_dsm = lambda_dsm
        self.lambda_dsm_gradient = lambda_dsm_gradient
        self.lambda_alignment = lambda_alignment
        self.lambda_geometry = lambda_geometry
        self.monitor_geometry = monitor_geometry
        self.geometry_weights = geometry_weights or {}
        self.geometry_loss_mode = geometry_loss_mode
        self.geometry_loss = {"solv3r": solv3r_loss, "relative": relative_geometry_loss}[geometry_loss_mode]
        self.lambda_matching = lambda_matching
        self.matching_mode = matching_mode
        self.matching_s2u_weight = matching_s2u_weight
        self.matching_u2s_weight = matching_u2s_weight
        self.matching_loss = {'bce': matching_loss, 'direct': direct_matching_loss}[matching_mode]
        self.matching_negative_margin_patches = matching_negative_margin_patches
        self.matching_negative_radius_m = matching_negative_radius_m
        self.matching_queries = matching_queries
        self.matching_overlap_threshold = matching_overlap_threshold
        self.matching_min_valid_fraction = matching_min_valid_fraction
        self.alignment_weights = alignment_weights
        self.canonical_options = canonical_options
        self.sah_supervision = sah_supervision
        self.sah_refine_decay = sah_refine_decay

    def forward(self, outputs, targets):
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(self.canonical_options or {}))
        phi_steps = outputs['geo_state'].get('phi_steps')
        step_metrics = {}
        if self.sah_supervision == 'all' and phi_steps is not None and len(phi_steps) > 1:
            alignments = []
            for i, phi in enumerate(phi_steps):
                step_output = {**outputs, 'geo_state': {**outputs['geo_state'], 'phi': phi}}
                result = satellite_loss(step_output, targets, self.alignment_weights,
                                        canonical_options=self.canonical_options, canonical=canonical)
                alignments.append(result)
                step_metrics.update({f'sah_step{i + 1}_camera': result['sat_camera_xy'].detach(),
                                     f'sah_step{i + 1}_point': result['sat_point_xy'].detach(),
                                     f'sah_step{i + 1}_point_3d': result['sat_point_3d'].detach(),
                                     f'sah_step{i + 1}_scale': phi[5].detach().exp()})
            weights = phi_steps.new_tensor([self.sah_refine_decay ** (len(phi_steps) - 1 - i)
                                            for i in range(len(phi_steps))])
            alignment = dict(alignments[-1])
            alignment['sat_total'] = sum(w * item['sat_total'] for w, item in zip(weights, alignments)) / weights.sum()
        else:
            alignment = satellite_loss(outputs, targets, self.alignment_weights,
                                       canonical_options=self.canonical_options, canonical=canonical)
        with torch.no_grad() if self.monitor_geometry else nullcontext():
            geometry = self.geometry_loss(outputs, targets, canonical=canonical,
                                          canonical_options=self.canonical_options, **self.geometry_weights)
        total = self.lambda_geometry * geometry['geo_total'] + self.lambda_alignment * alignment['sat_total']
        matching = outputs['geo_state'].get('matching')
        metrics = {}
        if matching is not None:
            if self.matching_mode == 'direct':
                metrics = self.matching_loss(matching, outputs['geo_state']['phi'],
                                             self.matching_s2u_weight, self.matching_u2s_weight)
            else:
                metrics = self.matching_loss(matching, outputs['geo_state']['phi'])
            total = total + self.lambda_matching * metrics['match_loss']
        if self.lambda_dsm:
            dsm = dsm_loss(outputs['geo_state']['dsm_height'], targets['dsm_height'], targets['dsm_mask'])
            total = total + self.lambda_dsm * dsm['dsm_height'] + self.lambda_dsm_gradient * dsm['dsm_gradient']
            metrics.update(dsm)
        if self.lambda_dsm_centered:
            centered = centered_dsm_loss(outputs['geo_state']['dsm_height'], targets['dsm_sample_pixels'],
                                         targets['dsm_sample_height_m'], targets['dsm_sample_mask'],
                                         beta=self.dsm_centered_beta)
            total = total + self.lambda_dsm_centered * centered['dsm_centered']
            metrics.update(centered)
        return {'total': total, **geometry, **alignment, **metrics, **step_metrics}
