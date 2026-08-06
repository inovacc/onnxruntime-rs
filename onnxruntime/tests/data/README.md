# Test fixtures

<!-- rev:005 (RFC 3339) 2026-08-06T21:32:00Z -->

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
| `phi35_vision_layernorm_fp16.onnx` | `onnxruntime/test/python/transformers/test_data/models/phi-3.5-v-instruct-vision-layernorm.onnx` | 459 | `E764C0AF77047582` |
| `gpt2_past.onnx` | `onnxruntime/test/python/transformers/test_data/models/gpt2_past.onnx` | 182,687 | `17F8FE9D6E153B76` |
| `gpt2_past_mask_one_layer.onnx` | `onnxruntime/test/testdata/transform/fusion/gpt2_past_mask_one_layer.onnx` | 10,363 | `6E714B774B978C77` |
| `optional_inputs_ir4.onnx` | `onnxruntime/test/testdata/optional_inputs_ir4.onnx` | 433 | `75A92ABDF18C53A8` |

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

### `optional_inputs_ir4.onnx` — the overridable-initializer fixture

The fixture for `tests/overridable_initializers.rs`, and the reason it is here
rather than any of the other 55 candidates is that upstream wrote it for this
exact question: its graph is named `ModelWithOptionalInputs`.

| | Name | Element type | Declared shape | Family |
|---|---|---|---|---|
| input 0 | `required_input` | `FLOAT` | `[1]` | declared input |
| input 1 | `other_required_input` | `FLOAT` | `[1]` | declared input |
| — | `optional_input` | `FLOAT` | `[1]` | **overridable initializer**, default `1.0` |
| output 0 | `add_output` | `FLOAT` | `[1]` | `required_input + optional_input` |
| output 1 | `identity_output` | `FLOAT` | `[1]` | `Identity(other_required_input)` |

IR version 4, opset 11, two nodes (`Add`, `Identity`), no external data.

`optional_input` is an overridable initializer because it appears in **both**
`GraphProto.input` and `GraphProto.initializer` — that is the whole of the
ONNX-level condition, and it is what makes ONNX Runtime report it through
`SessionGetOverridableInitializerCount` and leave it out of
`SessionGetInputCount` (`onnxruntime_c_api.h:1709`, `:1772`). Because the crate
never called that family, a name like this one could not be fed by any route:
`docs/BACKLOG.md` **BL-018**.

The `Add` node is what makes an override *observable*, which is what the test
turns on: feeding `optional_input` must change `add_output` and must not change
`identity_output`. A fixture built only from `Identity` nodes — upstream's
`overridable_initializer.onnx`, the obvious-looking alternative — would have let
a broken override pass, because the output is the fed value itself and "the
override worked" and "the value was echoed" are the same observation there.

**The default value `1.0` is not asserted from this table.** The test pins it
behaviourally: `required_input = 10.0` with no override must give `11.0`. So the
test cannot drift away from the fixture, and this row cannot drift away from the
test.

Chosen by scanning all 874 `.onnx` files in the submodule for a name present in
both the graph's `input` and `initializer` lists
(`.scripts/05-I_scan_overridable_initializers.py`, which walks the protobuf wire
format directly because the `onnx` Python package is not installed here). **56
models qualify**; this is the smallest one that has *both* required inputs and an
overridable initializer whose value reaches an arithmetic node.

### `phi35_vision_layernorm_fp16.onnx` — the FLOAT16 graph

The one fixture here whose arithmetic is **FLOAT16 in and FLOAT16 out**, which is
what `tests/float16_model.rs` exists to exercise. 78 of the candidate tensors
surveyed in the submodule are FLOAT16 — including all three GQA fixtures — so
this is the element type the decoding work is gated on, not a corner case.

| | Name | Element type | Shape |
|---|---|---|---|
| input 0 | `onnx::ReduceMean_0` | `FLOAT16` | `[1, 2, 20]` |
| output 0 | `15` | `FLOAT16` | `[1, 2, 20]` |

The names are ugly because this is an unmodified slice of a PyTorch export;
`tests/float16_model.rs` asserts them verbatim rather than tidying them.

One `LayerNormalization` node (opset 14, `ai.onnx` domain only) plus two
`Constant` nodes holding its `scale` and `bias`. Both constants are
`FLOAT16[20]` with every element `0x3C00` — all ones — and `epsilon` is `1e-5`.
There is **no `axis` attribute**, so the default `-1` applies and the two rows of
twenty normalise independently. Every one of those facts is re-read from the
file's bytes by `float16_model::the_fixture_is_the_graph_this_test_thinks_it_is`,
so the test cannot drift away from the fixture.

Selected by scanning all 874 `.onnx` files in the submodule for a FLOAT16 or
BFLOAT16 graph input or output (**186 models**), applying a conservative screen —
no external-data initializers, no node outside the `ai.onnx` domain, every fed
input carrying a declared shape (**161 survivors**; all 25 rejections were
non-standard op domains) — then actually running 35 of the survivors. This one
was picked because it is a slice of a real shipped model (Microsoft's
Phi-3.5-vision-instruct, exported by `onnxruntime.transformers` 1.20.1), because
its arithmetic is genuinely FLOAT16 rather than a `Cast` sandwich around `f32`
work, and because both dimensions are static with no initializers at all.

The screen is a proxy and was not left as one: the three GQA fixtures it excludes
were loaded directly and **all three load successfully on the CPU execution
provider**. They were passed over because they are 9.5–23 MB — against 257 KB for
the largest fixture here — and because feeding one requires the full
`GroupQueryAttention` calling convention (KV caches, `position_ids`, rank-0
`INT32` `seqlens_k`/`total_sequence_length`), which belongs to a later Tier-2
task rather than to this one.

**There is no expected-output data for it** — its directory contains no
`test_data_set_*`, checked rather than assumed. The numeric oracle is therefore
the operator's own definition recomputed in `f32` from the same input, using the
constants above, against ONNX Runtime's `MLFloat16` CPU kernel
(`onnxruntime/core/providers/cpu/nn/layer_norm_impl.cc:145`-`:181`). No expected
output is invented anywhere.

### `gpt2_past.onnx` — the twelve-layer KV-cache decoder

The fixture `tests/decode.rs` runs a decode loop on. A toy GPT-2 export
(`torch-jit-export`, IR version 6, opset 11, `ai.onnx` domain only, 3 069 nodes,
368 initializers, **no external-data initializers**), read out of the file by
`.scripts/101-D_inspect_vendored_fixtures.py`.

| | Name | Element type | Declared shape |
|---|---|---|---|
| input 0 | `input_ids` | `INT64` | `['batch_size', 1]` |
| inputs 1–12 | `past_0` … `past_11` | `FLOAT` | `[2, 'batch_size', 2, 'seq_len', 2]` |
| output 0 | `last_state` | `FLOAT` | `['batch_size', 'seq_len_plus_1', 4]` |
| outputs 1–12 | `present_0` … `present_11` | `FLOAT` | `[2, 'batch_size', 2, 'seq_len_plus_1', 2]` |

The cache axes are `[key_and_value, batch, heads, sequence, head_size]`; only the
sequence axis moves between a step's `past_N` and its `present_N`. **Twelve
layers is the reason this fixture was chosen** — the loop invariant is asserted
for every one of them, and a one-layer toy could not tell a per-layer bug from a
global one.

Weight shapes that bound the legal inputs, and they bind tightly:

* `wte.weight_resize` is `FLOAT [20, 4]`, so token ids must be in `0..20`.
* `wpe.weight_resize` is `FLOAT [8, 4]`, and the graph's `Gather_31` reads it
  with the current position as the index. **So the fixture accepts exactly eight
  decode steps** — `past_seq_len` 0 through 8 — and refuses the ninth with
  `Non-zero status code returned while running Gather node. Name:'Gather_31'
  Status Message: indices element out of data bounds, idx=8 must be within the
  inclusive range [-8,7]`. `decode::eight_steps_is_this_fixtures_ceiling` runs
  all eight and then asserts that refusal, rather than stopping at eight and
  looking like a loop that gave up early.
* every layer also carries `h.N.attn.bias_resize FLOAT [1, 1, 8, 8]`, a second
  structure capped at 8.

**There is no expected-output data for it**: zero `test_data_set_*` directories
sit beside it, counted by `.scripts/100-D_vendor_gpt2_fixtures.ps1` rather than
assumed. `tests/decode.rs` therefore states **no expected values at all** — it
asserts shapes, growth, carry-forward, acceptance and refusal, plus two
comparisons of the model against itself under different inputs. The numbers in
`last_state` and in every `present_N` are **unverified**.

### `gpt2_past_mask_one_layer.onnx` — mask and position growth

The second decoder in `tests/decode.rs`. One layer, but with the two inputs a
real generation loop has to grow alongside the cache.

| | Name | Element type | Declared shape |
|---|---|---|---|
| input 0 | `input_ids` | `INT64` | `['batch_size', 'seq_len']` |
| input 1 | `past_0` | `FLOAT` | `[2, 'batch_size', 2, 'past_seq_len', 2]` |
| input 2 | `attention_mask` | `FLOAT` | `['batch_size', 'past_seq_len+seq_len']` |
| input 3 | `position_ids` | `INT64` | `['batch_size', 'seq_len']` |
| output 0 | `present_0` | `FLOAT` | `[2, 'batch_size', 2, 'past_seq_len+seq_len', 2]` |
| output 1 | `505` | (undeclared in the file) | — |

Its `input_ids` is `['batch_size', 'seq_len']`, not `[…, 1]`, which is exactly
why it is here: on `gpt2_past.onnx` a step can only ever add one token, so the
invariant `present.shape[3] == past.shape[3] + new_tokens` and the constant
`+ 1` are the same assertion. This fixture prefills **three** tokens, so they are
not.

It is a graph-fusion fixture, so it carries `com.microsoft` nodes as well as
`ai.onnx` ones — 120 nodes, 69 initializers, no external data. Its
`transformer.wpe.weight_resize` is `FLOAT [8, 4]` too, so it has the same
eight-position ceiling, refused by its own `Gather_29` with the same
`[-8,7]` bound.

**The `test_data_set_0` next to it is not its own**, and that was checked rather
than assumed: `input_0.pb` there is a `FLOAT [1, 3, 224, 224]` image tensor and
`output_0.pb` a `FLOAT [1, 802816]`, in a directory shared by **245** `.onnx`
files, while this model's only tensor input is `INT64` token ids.

#### Why not the whisper `*_with_past` decoders

They look like the obvious choice and are the wrong one. `whisper/
hf_fp32_decoder_attention_with_past.onnx` declares `past_key_self` as
`FLOAT [2, 2, 10, 5]` — a **static** sequence extent, not a dynamic axis — so a
second decode step hands it `[2, 2, 11, 5]` and this crate's own input validation
refuses it before the runtime is reached. That is the fixture being unfit for a
decode loop, not a defect in the crate, and choosing one would have made the
correct refusal look like a bug.
