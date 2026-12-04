# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License").
"""Verify Store replay reads the scheduler's usable Host KV capacity."""

import unittest

from cache_tier_replay import _host_kv_usable_blocks


class CacheTierReplayTest(unittest.TestCase):
    def test_reads_usable_blocks_regardless_of_field_order(self) -> None:
        lines = [
            "[KVCacheInit] tier=hbm component=scheduler event=blocks dp_rank=0 block_type=kv usable_blocks=21",
            "[KVCacheInit] tier=host component=scheduler event=blocks dp_rank=1 block_type=kv usable_blocks=23",
            "[KVCacheInit] tier=host component=scheduler event=blocks dp_rank=0 block_type=swa usable_blocks=25",
            "I1204 scheduler.cpp:45] [KVCacheInit] usable_blocks=7 dp_rank=0 event=blocks num_blocks=8 "
            "block_size=128 tier=host block_type=kv component=scheduler",
        ]
        self.assertEqual(_host_kv_usable_blocks(iter(lines)), 7)

    def test_rejects_missing_matching_record(self) -> None:
        with self.assertRaisesRegex(AssertionError, "Missing Host KV block counts"):
            _host_kv_usable_blocks(["[KVCacheInit] tier=host component=worker event=shape cache_role=key"])

    def test_rejects_missing_or_invalid_usable_blocks(self) -> None:
        prefix = "[KVCacheInit] tier=host component=scheduler event=blocks dp_rank=0 block_type=kv num_blocks=8"
        for field in ("", " usable_blocks=0", " usable_blocks=unknown"):
            with self.subTest(field=field), self.assertRaisesRegex(AssertionError, "Invalid Host KV usable_blocks"):
                _host_kv_usable_blocks([prefix + field])
