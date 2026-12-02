"""Frozen RoMa GP initialization and optional decoder distillation target."""
import torch
import torch.nn.functional as F

from .coarse_matcher import RoMaCoarseMatcher


class GRMInitializer:
    def __init__(self, dino_checkpoint, roma_checkpoint, device, satellite_size=(392, 392)):
        self.device = torch.device(device)
        self.model = RoMaCoarseMatcher(dino_checkpoint, roma_checkpoint).to(self.device).eval()
        self.satellite_size = tuple(satellite_size)
        self.mean = torch.tensor([.485, .456, .406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, sample, query_grid, output_device, return_teacher=False):
        images = sample['rgb'].to(self.device).float()
        satellite = sample['satellite'][None].to(self.device).float()
        satellite = F.interpolate(satellite, size=self.satellite_size, mode='bilinear', align_corners=False)
        satellite = (satellite - self.mean) / self.std
        images = (images - self.mean) / self.std
        with torch.autocast(device_type=self.device.type, enabled=False):
            target = self.model.encode_target(satellite)
            initial, teacher = [], []
            for image in images.split(1):
                features = self.model.project_image(image)
                gp = self.model.gp(features, target)
                _, _, h, w = gp.shape
                features = torch.cat((gp, features), dim=1)
                pooled = F.adaptive_avg_pool2d(features, query_grid).flatten(2).transpose(1, 2)
                initial.append(pooled.squeeze(0))
                if return_teacher:
                    tokens = features.flatten(2).transpose(1, 2)
                    hidden = self.model.embedding_decoder.blocks(tokens.float())
                    hidden = hidden.transpose(1, 2).reshape(1, -1, h, w)
                    hidden = F.adaptive_avg_pool2d(hidden, query_grid).flatten(2).transpose(1, 2)
                    teacher.append(hidden.squeeze(0))
        match = torch.cat(initial, dim=0).to(output_device)
        target = torch.cat(teacher, dim=0).to(output_device) if return_teacher else None
        return match, target
