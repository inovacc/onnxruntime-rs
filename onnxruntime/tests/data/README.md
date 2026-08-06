# Test fixtures

<!-- rev:002 (RFC 3339) 2026-08-06T07:52:11Z -->

Everything here is **vendored, not referenced**. The default build of this
workspace does not need the `third_party/onnxruntime` submodule (Plan 1 made it
optional on purpose), and a test that reached into `third_party/` would quietly
undo that: `cargo test` would start failing on a fresh clone that had not run
`git submodule update --init`.

So the bytes live in the repository. They are byte-identical copies — the
SHA-256s below were taken from both sides of the copy.

## Provenance

Upstream: <https://github.com/microsoft/onnxruntime>, pinned by the submodule at
`da9b5e364c465de65c49d91e696cd6485270757f` (tag `v1.28.0`).

| File | Upstream path (relative to the ORT repo root) | Bytes | SHA-256 (first 16) |
|---|---|---|---|
| `bert_toy_optimized.onnx` | `onnxruntime/test/testdata/bert_toy_optimized.onnx` | 257,362 | `823B176465118879` |
| `test_voice_commands/model.onnx` | `onnxruntime/test/testdata/ort_minimal_e2e_test_data/test_voice_commands/model.onnx` | 11,605 | `04C28A31E87D4907` |
| `test_voice_commands/test_data_set_0/input_0.pb` | …`/test_voice_commands/test_data_set_0/input_0.pb` | 41 | `24BF01B4D0D5450E` |
| `test_voice_commands/test_data_set_0/output_0.pb` | …`/test_voice_commands/test_data_set_0/output_0.pb` | 121 | `4D99993B6616C512` |
| `abs_0d_input.onnx` | `onnxruntime/test/testdata/abs_0d_input.onnx` | 189 | `6BA6EB1E7E14E9BF` |

`mnist_5.jpg`, `mushroom.png` and `upsample.onnx` predate this work and belong
to `tests/integration_tests.rs`; they are not covered by the table above.

## Licence

ONNX Runtime is distributed under the **MIT License**, Copyright (c) Microsoft
Corporation. The full text ships with the submodule at
`third_party/onnxruntime/LICENSE` and with the release runtime at
`third_party/runtime/onnxruntime-win-x64-1.28.0/LICENSE`.

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction […] subject to the following conditions:
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.

That notice is reproduced here because these files are substantial portions of
that Software redistributed inside this repository.

## What each fixture is for

### `bert_toy_optimized.onnx` — the Tier-1 encoder

A five-layer toy BERT exported by PyTorch 1.1. Read out of the graph itself
(see `tests/tier1.rs`, which asserts every number below against the live
session rather than trusting this table):

| | Name | Element type | Shape |
|---|---|---|---|
| input 0 | `input_ids` | `INT64` | `['batch', 'max_seq_len_in_batch']` |
| input 1 | `token_type_ids` | `INT64` | `['batch', 'max_seq_len_in_batch']` |
| input 2 | `input_mask` | `INT64` | `['batch', 'max_seq_len_in_batch']` |
| output 0 | `prediction_scores` | `FLOAT` | `['batch', 'max_seq_len_in_batch', 99]` |
| output 1 | `seq_relationship_score` | `FLOAT` | `['batch', 2]` |

Weight shapes that bound the legal inputs: `word_embeddings.weight` is
`[99, 32]`, so token ids must be in `0..99`; `token_type_embeddings.weight` is
`[16, 32]`, so segment ids must be in `0..16`; `position_embeddings.weight` is
`[512, 32]`, so sequences are at most 512 long.

This is the only fixture in the submodule with the Tier-1 shape — three `i64`
inputs and two `f32` outputs — which is the shape the pre-Plan-2 `run<TIn,
TOut>` signature could not express at all.

### `test_voice_commands/` — the golden oracle

**`bert_toy_optimized.onnx` has no upstream expected-output data.** All 12
`test_data_set_*` directories in the submodule were enumerated; none of them
belongs to it, and upstream only ever uses it to build *training* graphs
(`orttraining/orttraining/test/graph/gradient_graph_builder_test.cc:552,1297`),
never to check an inference result. The nearby `bert_toy_fetches.h` holds
weight **gradients** for a different model, not logits.

So the numeric oracle comes from a fixture that does have upstream-authored
expected output: ORT's minimal-build end-to-end model, `input_1` `FLOAT [1, 6]`
→ `dense_1` `FLOAT [1, 26]`, with `input_0.pb` and `output_0.pb` written by
upstream.

The `.pb` files are ONNX `TensorProto` messages. `tests/tier1.rs` parses them
with about eighty lines of protobuf wire-format walking rather than taking a
dependency on a protobuf crate — the two messages use six field numbers between
them.

Filenames inside a `test_data_set_*` directory are **not** uniform upstream
(`input_0.pb` here, `test_data_0_input.pb` under `squeezenet/`), so the test
globs the directory and classifies by substring instead of templating a name.

### `abs_0d_input.onnx` — the rank-0 regression fixture

A single `Abs` node, `absInput_1` `FLOAT` scalar → `absOutput_0` `FLOAT` scalar.
Both are **rank 0**: no dimensions at all, not one dimension of extent 1.

It exists here because `Session` used to reject rank 0. `get_tensor_dimensions`
failed with `OrtError::InvalidDimensions` for `num_dims == 0`, and that function
runs for every input and every output of every model at load time — so any model
declaring a scalar failed the whole `with_model_from_file` call, while
`Value`'s own rank-0 handling was correct and tested. `tests/rank0.rs` pins the
session-level half, which no unit test could reach: the rejection lived on the
path from `SessionGet{Input,Output}TypeInfo`, so proving it needed a real model.

Chosen from upstream's 874 test models by scanning for a `TensorShapeProto` with
zero `dim` entries; it is the smallest such model that is also a plain
single-op inference graph.
