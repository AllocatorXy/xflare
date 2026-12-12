#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned upstream TP collectives using CPU-only mocked transports.

Imports require the preparation environment. The tests allocate no model weights,
initialize no CUDA device and create no distributed process group.
"""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from ignition.parameters import SpeculationParameters
from hyperflare_recipes.recipes.deepseek41 import bootstrap as upstream
from xflare_recipes.deepseek41 import XFlareTP1Config, XFlareDeepSeekWeightLoader


class DeepSeek41CollectiveConfigTests(unittest.TestCase):
    def config(self, world=2):
        default = XFlareTP1Config()
        return replace(
            default,
            devices=tuple(range(world)),
            context=1048576,
            hot_slots=144,
            layer_major_prefill=True,
            parameters=replace(
                default.parameters,
                max_concurrency=4,
                prefill_chunk=65536,
                speculation=SpeculationParameters(
                    draft_tokens=7, token_capacity=128,
                    packed_verification=True, mtp_only=True,
                ),
            ),
        )

    def test_tp2_collective_configuration_calls_pinned_helpers(self):
        config = self.config()
        self.assertFalse(torch.cuda.is_initialized())
        peer_storage = object()
        with (
            mock.patch.object(upstream, 'create_all_reduce_runtime') as reduce,
            mock.patch.object(upstream, 'create_dma_all_reduce_runtime') as dma,
            mock.patch.object(upstream, 'create_all_gather_runtime') as gather,
            mock.patch.object(upstream, 'create_result_broadcast_runtime') as broadcast,
        ):
            result = upstream._collective_runtimes(
                config, object(), 'cuda:0',
                coordinator=SimpleNamespace(spans_hosts=False),
                core_storage=SimpleNamespace(peer_storage=peer_storage),
                verification_samples=128,
            )
        self.assertIs(result[0], reduce.return_value)
        self.assertIs(result[1], dma.return_value)
        self.assertIs(result[2], gather.return_value)
        self.assertIs(result[3], broadcast.return_value)
        reduce.assert_called_once()
        dma.assert_called_once()
        self.assertEqual(dma.call_args.kwargs['hidden_size'], 5120)
        self.assertIs(dma.call_args.kwargs['ipc'], peer_storage)
        self.assertFalse(torch.cuda.is_initialized())

    def test_tp2_dspark_context_gather_has_capacity(self):
        config = self.config()
        with mock.patch.object(upstream, 'create_all_gather_runtime') as gather:
            result = upstream._context_gather_runtime(
                config, object(), 'cuda:0',
                coordinator=SimpleNamespace(spans_hosts=False),
                core_storage=SimpleNamespace(peer_storage=object()),
            )
        self.assertIs(result, gather.return_value)
        self.assertGreaterEqual(gather.call_args.kwargs['max_rows'], 128)
        self.assertEqual(gather.call_args.kwargs['columns'], 5120)
        self.assertFalse(torch.cuda.is_initialized())

    def test_unsupported_upstream_export_modes_fail_before_preparation(self):
        config = self.config()
        with self.assertRaisesRegex(ValueError, 'tiered MoE offload'):
            replace(config, parameters=replace(
                config.parameters,
                tiered_moe_offload=replace(config.parameters.tiered_moe_offload, enabled=True),
            ))
        with self.assertRaisesRegex(ValueError, 'packed prefill'):
            replace(config, parameters=replace(config.parameters, packed_prefill=True))
        self.assertFalse(torch.cuda.is_initialized())

    def test_tp1_collectives_remain_absent(self):
        config = self.config(world=1)
        self.assertEqual(
            upstream._collective_runtimes(
                config, None, 'cuda:0', coordinator=None,
                core_storage=None, verification_samples=128,
            ),
            (None,) * 5,
        )
        self.assertIsNone(upstream._context_gather_runtime(
            config, None, 'cuda:0', coordinator=None, core_storage=None,
        ))
        self.assertFalse(torch.cuda.is_initialized())

    def test_tp2_overlay_slices_weight_and_scale_bytes_per_rank(self):
        from b12x.gemm import wo_projection

        weight = torch.arange(16, dtype=torch.uint8).reshape(2, 8)
        scale = torch.tensor([[1, 127, 128, 254]], dtype=torch.uint8)
        overlay = {
            'layers.2.attn.wo_b.weight': weight,
            'layers.2.attn.wo_b.scale': scale,
        }
        for groups in ((0, 4), (4, 8)):
            with self.subTest(groups=groups):
                loader = object.__new__(XFlareDeepSeekWeightLoader)
                loader._overlay_file = SimpleNamespace(get_tensor=overlay.__getitem__)
                loader._overlay_keys = set(overlay)
                loader._overlay_applied = 0
                loader._session = mock.Mock()
                loader.config = SimpleNamespace(text={
                    'num_attention_heads': 4, 'head_dim': 2,
                    'o_groups': 4, 'o_lora_rank': 2, 'hidden_size': 2,
                })
                a = torch.empty((4, 2), dtype=torch.float8_e4m3fn)
                sa = torch.empty((2, 1), dtype=torch.float8_e8m0fnu)
                b = torch.empty((2, 4), dtype=torch.float8_e4m3fn)
                sb = torch.empty((1, 2), dtype=torch.float8_e8m0fnu)
                loader._dense_blocks = mock.Mock(side_effect=[
                    (a, sa, 2, 2), (b, sb, 2, 2),
                ])
                with mock.patch.object(wo_projection, 'pack_weights') as pack:
                    loader.load_attention_output('layers.2.attn', groups, pad=True)
                c0, c1 = groups
                torch.testing.assert_close(b.view(torch.uint8), weight[:, c0:c1])
                torch.testing.assert_close(sb.view(torch.uint8), scale[:, c0 // 2:c1 // 2])
                self.assertEqual(loader._overlay_applied, 2)
                packed_weight, packed_scale = pack.call_args.args[2:4]
                self.assertEqual(packed_weight.dtype, torch.float8_e4m3fn)
                self.assertEqual(packed_scale.dtype, torch.float8_e8m0fnu)
                self.assertEqual(packed_weight.shape, (2, 4))
                self.assertEqual(packed_scale.shape, (1, 2))
                torch.testing.assert_close(packed_weight.view(torch.uint8), weight[:, c0:c1])
                torch.testing.assert_close(packed_scale.view(torch.uint8), scale[:, c0 // 2:c1 // 2])
                loader._session.flush.assert_called_once()
        self.assertFalse(torch.cuda.is_initialized())

    def test_tp2_export_geometry_retains_midpoint_graph(self):
        config = self.config()
        self.assertEqual(config.devices, (0, 1))
        self.assertEqual(config.max_active, 4)
        self.assertEqual(config.context, 1048576)
        self.assertEqual(config.hot_slots, 144)
        self.assertEqual(config.elastic_hot_slots, 0)
        self.assertIn(24576, config.prefill_capacities)
        self.assertEqual(config.prefill_capacities[-1], 65536)


if __name__ == '__main__':
    unittest.main()
