import torch

from dataloader.base import BaseSequenceDataset
from train.terra3r_utils import RandomFrameBatchSampler


class FakeSampler:
    epoch = 0

    def __iter__(self):
        return iter(range(80))

    def __len__(self):
        return 80


class FakeSequence(BaseSequenceDataset):
    def load_images(self, sequence, frame_ids):
        return torch.tensor(frame_ids)

    def load_requested_fields(self, sequence, frame_ids):
        return {'requested_ids': torch.tensor(frame_ids)}


def test_batch_frame_counts_and_resume_order():
    sampler = FakeSampler()
    batches = RandomFrameBatchSampler(sampler, batch_size=4, min_frames=2, max_frames=6, seed=42)
    first = list(batches)
    assert first == list(batches)
    assert {batch[0][1] for batch in first} == {2, 3, 4, 5, 6}
    assert all(len({count for _, count in batch}) == 1 for batch in first)
    sampler.epoch = 1
    assert first != list(batches)


def test_sampled_frames_used_by_images_and_labels():
    from pathlib import Path
    ds = FakeSequence.__new__(FakeSequence)
    sequence = Path('/scene/tile')
    ds.index = [(sequence, (10, 11, 12, 13, 14, 15))]
    ds.sequence_fps = {sequence: 10.}
    ds.mode = 'window'
    sample = ds[(0, 3)]
    assert sample['frame_ids'].tolist() == [10, 11, 12]
    assert sample['rgb'].tolist() == sample['requested_ids'].tolist() == [10, 11, 12]
    assert len(ds[0]['frame_ids']) == 6


def test_solver_accepts_each_frame_count():
    from terra3r.network import Terra3RNetwork
    from train.terra3r_utils import TrainingStep

    class Loss(torch.nn.Module):
        lambda_matching = 0
        def forward(self, pred, sample):
            return {'total': pred['depth'].mean()}

    model = Terra3RNetwork(embed_dim=48, num_heads=4, head_dim=16, head_heads=2, head_depth=1)
    for count in range(2, 7):
        samples = [{'rgb': torch.rand(count, 3, 28, 28), 'satellite': torch.rand(3, 28, 42),
                    'uav_features': torch.rand(count, 4, 48), 'satellite_features': torch.rand(1, 6, 48)}
                   for _ in range(2)]
        pred, losses = TrainingStep(model, Loss(), {'train_calls': [2], 'grad_calls': 1})(samples, 16)
        assert pred['depth'].shape[0] == count and torch.isfinite(losses['total'])
