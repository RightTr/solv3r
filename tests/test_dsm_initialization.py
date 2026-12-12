import torch

from terra3r.network.dsm_head import SatelliteDSMHead
from terra3r.network.heads import DecoderHead
from terra3r.network.rope import PositionGetter, RotaryPositionEmbedding2D


def test_initialize_from_depth_and_finetune():
    settings = dict(in_dim=16, embed_dim=16, depth=1, num_heads=2, patch_size=4,
                    rope=RotaryPositionEmbedding2D(), dim_upsample=(8,), num_res_blocks=0,
                    last_conv_channels=8)
    depth = DecoderHead(out_dim=2, head_type='conv', **settings)
    dsm = SatelliteDSMHead(**settings)
    dsm.initialize_from(depth)
    for name, tensor in dsm.decoder.state_dict().items():
        expected = depth.state_dict()[name]
        if name in ('output_block.2.weight', 'output_block.2.bias'):
            expected = expected[:1]
        torch.testing.assert_close(tensor, expected)
    assert all(p.requires_grad for p in dsm.parameters())
    assert dsm.decoder.proj_in.weight.data_ptr() != depth.proj_in.weight.data_ptr()
    tokens = torch.randn(1, 6, 16)
    pos = PositionGetter()(1, 2, 3, tokens.device) + 1
    height = dsm(tokens, (2, 3), pos)
    original = depth(tokens, H=8, W=12, pos=pos)[0][:, :1]
    torch.testing.assert_close(height, original)
    height.square().mean().backward()
    assert dsm.decoder.output_block[2].weight.grad is not None
    assert depth.output_block[2].weight.grad is None
