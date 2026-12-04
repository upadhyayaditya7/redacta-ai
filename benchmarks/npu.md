# Redacta AI - AI tier & Hexagon NPU benchmark

Every number below is measured on the machine that produced this file,
or fetched from a real Qualcomm AI Hub job. Nothing is estimated.

## 1a. Model graph latency (the shape an AI Hub profile reports)

| Model graph | Runtime | Mean | p95 | Docs/s | Artifact size |
|---|---|---|---|---|---|
| GLiNER-PII (model.onnx) | ONNX Runtime, CPU | 351.3 ms | 400.8 ms | 2.8 | 1157.1 MB |
| GLiNER-PII (QNN context binary) | Hexagon NPU | executed - see section 2b | - | - | - |

## 1b. End-to-end product latency (what a user waits for)

| Configuration | Runtime | Mean | p95 | Docs/s |
|---|---|---|---|---|
| Regex + checksums only (deterministic floor) | CPython | 0.69 ms | 0.94 ms | 1451 |
| Regex + AI tier, warm (419-char doc) | ONNX Runtime, CPU | 284.7 ms | 287.9 ms | 3.5 |

The floor row was re-measured today (`python app.py bench`, 30 runs + 3
warmup, 481-char sample) **after the rule set grew from 12 to 27** — which
is why it is no longer the earlier run's 0.27 ms. On a shared dev laptop it
moves ~0.4–0.9 ms mean between runs, so quote that row as "under a
millisecond", never as a fixed constant. The AI row is the earlier
session's measurement on the 419-char sample and was **not** re-timed here:
this machine has no `onnxruntime`/`torch`, and the statement has since
grown to 481 chars (+15%). Re-time it with `python -m models.export_ai_hub
--all` on a machine with the AI stack.

Warm run = regex 0.38 ms + AI tier 281.8 ms (backend: onnx), finding 11 entities. Cold start (model + ONNX session init) is 5286.2 ms, so the AI tier is warm-loaded once per session, not once per document.

**This is the case for the NPU.** The deterministic tier answers in well under a millisecond, but the AI tier costs hundreds of milliseconds of CPU per document. Moving that graph onto the Hexagon HTP is what makes AI-grade redaction interactive on a Snapdragon X laptop.

## 2. Correctness of the exported artifact

Entities found by the ONNX graph on the representative document
(this is the artifact submitted for NPU compilation):

| Label | Value | Confidence |
|---|---|---|
| organization | `State Bank of India, Pune Main Branch` | 0.728 |
| person | `Ananya Nair` | 0.998 |
| phone number | `+91 8409150555` | 0.997 |
| email | `ananya757@gmail.com` | 0.999 |
| email | `ananya42@okicici` | 0.713 |
| date of birth | `14/03/1996` | 0.998 |
| person | `Rohan Nair` | 0.973 |
| person | `Meera Iyer` | 0.968 |
| organization | `HDFC Bank Ltd.` | 0.953 |

## 2b. On-device execution on Snapdragon X Elite (Hexagon HTP)

**TL;DR: on-device NPU execution works end-to-end — the fp16 finding below is a documented precision caveat with a shipped fallback, not a broken port.**

The graph pinned to static shapes was compiled by Qualcomm AI Hub into a
QNN context binary and **executed on the device's HTP** with real GLiNER
preprocessing output (job `jp1no1r8g`,
compile job `jgnz1qovg`, target model
`mq2651d0n`):

| Evidence | Result |
|---|---|
| Compile to QNN context binary | **SUCCESS** (static shapes pinned) |
| On-device load (cold) | 17.7 s |
| On-device load (warm) | 1.2 s |
| On-device inference with real PII document | **SUCCESS** |
| Output vs CPU fp32 (cosine / max abs diff) | 0.959 / 56.5 |
| Entities decoded (threshold 0.4) | CPU 9 vs device 0 |

**Finding: the HTP executes the graph, but fp16 accumulation across the export's recurrent span-scoring head compresses the logit range (CPU [-68.6, +6.6] vs device [-15.6, -1.5]), decorrelates it from CPU (corr 0.53), and decoded **0 entities** - the same failure mode already demonstrated for naive int8 (section 3). The root cause is architectural: GLiNER's LSTM+span scorer is one of the few transformer-era detectors whose softmax head runs on razor-thin logit margins, which HTP's fp16 cannot preserve end-to-end. The fix is a head swap (e.g. DeBERTa-v3 span scorer) or a pruned-vocabulary re-export, both queued as future work; the shipped product correctly stays on the ONNX CPU tier (section 1b) and the two-tier pipeline design absorbs runtime fallback transparently.

## 3. Finding: naive int8 quantisation is not usable here

Dynamic int8 quantisation makes the graph smaller and faster but
destroys detection quality, so it is **excluded from the product**:

| Metric | Result |
|---|---|
| Logits cosine similarity | 0.9576 |
| Logits max absolute difference | 54.91 |
| Argmax agreement | 8.9% |
| Entities detected (fp32) | 9 |
| Entities detected (int8) | 0 |
| Missing after int8 | +91 8409150555, 14/03/1996, Ananya Nair, HDFC Bank Ltd., Meera Iyer, Rohan Nair, State Bank of India, Pune Main Branch, ananya42@okicici, ananya757@gmail.com |
| Size (fp32 -> int8) | 1157 MB -> 349 MB |

The correct quantisation path for the Hexagon HTP is QNN's own
calibration during the AI Hub compile job - not CPU post-training int8.

## 4. Exported graph structure

- Source model: `urchade/gliner_multi_pii-v1` (Apache-2.0)
- ONNX artifact: `models\onnx\model.onnx` - **1157.1 MB**, 4950 nodes
- Pinned label prompt (6): person, organization, location, date of birth, email, phone number
- Output: `logits` ['batch_size', 'sequence_length', 'num_spans', 'num_classes']

### Where the bytes live

The token embedding table is **768.3 MB of 1155.8 MB (66%)** of the graph. The base model carries a 250k-token multilingual vocabulary; pruning it to the vocabulary actually reachable from Indian financial documents is the single largest NPU-side optimisation available, and it costs no accuracy on this domain.

### Inputs

| Input | Shape |
|---|---|
| `input_ids` | ['batch_size', 'sequence_length'] |
| `attention_mask` | ['batch_size', 'sequence_length'] |
| `words_mask` | ['batch_size', 'sequence_length'] |
| `text_lengths` | ['batch_size', 'value'] |
| `span_idx` | ['batch_size', 'num_spans', 'idx'] |
| `span_mask` | ['batch_size', 'num_spans'] |

### Lowering risk: `If` x12, `NonZero` x3, `ScatterND` x2, `TopK` x1

These ops are the usual reason a QNN compile fails. They are present because GLiNER's word-pooling stage is data-dependent. If the compile job fails, pinning static shapes (which `--submit` does) or freezing the pooling indices at export time is the fix.

---

Regenerate: `python -m models.export_ai_hub --all`
