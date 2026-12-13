# semantic-router-rs

A "Mixture-of-Models" LLM router, written in Rust: it reads an incoming chat
prompt, figures out what kind of task it is (coding, math, creative writing,
business/legal, general chat), and forwards the request to whichever backend
model handles that category best. Two routing strategies ship side by side —
zero-training embedding similarity, and a trained linear classifier (89% on
a hand-written test set, 92% on 500 prompts from public datasets; see
below) — plus PII
redaction/blocking, jailbreak detection, a semantic cache, SSE streaming
passthrough, and OpenTelemetry tracing across the whole pipeline. All of it
runs as one Rust binary; no Python, ONNX runtime, or GPU at inference time.

Inspired by [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router).
This is a much smaller, from-scratch project built around the same core idea
(and the same choice of ML runtime — [Candle](https://github.com/huggingface/candle)),
not a port of its codebase.

## How it works

```mermaid
flowchart LR
    A[POST /v1/chat/completions] --> PG{Prompt guard:\njailbreak phrase?}
    PG -- yes --> BLOCK403[403 blocked]
    PG -- no --> PII{PII detected?}
    PII -- block mode --> BLOCK400[400 blocked]
    PII -- redact mode --> RED[Strip PII from message]
    PII -- none found --> B
    RED --> B[Embed prompt\nCandle + MiniLM]
    B --> STREAM{stream: true?}
    STREAM -- no --> C{Semantic cache\nhit?}
    C -- yes --> H[Return cached response]
    C -- no --> D
    STREAM -- yes --> D[Route: similarity or\ntrained classifier]
    D --> E{Best score >=\nthreshold?}
    E -- yes --> F[Route to category's backend]
    E -- no --> G[Route to default backend]
    F --> I[Proxy to backend LLM]
    G --> I
    I --> SW{Streaming?}
    SW -- yes --> PIPE[Pipe backend SSE\nthrough unbuffered]
    SW -- no --> J[Cache response]
    J --> K[Return response]
```

1. At startup, the router loads `config/routes.yaml`, embeds every example
   utterance for every category once with a local Candle BERT/MiniLM model,
   and keeps those vectors in memory.
2. Each incoming request is optionally screened by the **prompt guard**
   (blocks known jailbreak phrases) and **PII detector** (blocks or redacts
   emails/phone numbers/SSNs/card numbers/IPs) before anything else happens.
3. The (possibly redacted) latest user message is embedded, then routed by
   whichever strategy `routing.strategy` selects: cosine similarity against
   every category's examples, or a trained linear classifier over the same
   embedding. The winning category above `confidence_threshold` wins;
   otherwise the request falls back to a configured default backend.
4. Non-streaming requests check a brute-force **semantic cache** first,
   short-circuiting near-duplicate prompts before they reach a backend.
5. The request is proxied to that category's backend (`model` field
   rewritten), with `x-router-category` / `x-router-score` response headers
   so you can see the decision. `"stream": true` requests skip the cache and
   pipe the backend's Server-Sent-Events response straight through instead
   of buffering it.

Everything ML-related — tokenization, the BERT forward pass, mean pooling,
L2 normalization — runs in-process in Rust via
[Candle](https://github.com/huggingface/candle), HuggingFace's Rust tensor
library. No Python, no ONNX Runtime, no GPU required.

## Project layout

```
router/                  Rust service (axum + Candle)
  src/
    embeddings.rs          Candle MiniLM loading + sentence embedding
    routing.rs              similarity router + RoutingStrategy enum
    classifier.rs             trained linear-probe inference
    cache.rs                    semantic response cache
    pii.rs                       regex-based PII scan/redact
    prompt_guard.rs                jailbreak phrase detection
    proxy.rs                        forwards requests to the routed backend,
                                      including SSE streaming passthrough
    server.rs                        axum HTTP layer, security checks,
                                       per-stage tracing spans
    config.rs                          routes.yaml schema/loader
    telemetry.rs                        console logging + optional OTLP
                                          trace export
  tests/integration_test.rs  end-to-end tests against a mock backend:
                               both routing strategies, PII block/redact,
                               prompt guard, streaming
config/
  routes.example.yaml     category definitions, backend targets, security
  classifier.json           trained weights (eval/train_classifier.py)
deploy/k8s/               Deployment/Service/Kustomization for a cluster
eval/                     Python: labeled dataset, accuracy harness,
                           classifier trainer, mock backend, public-data
                           builder, model comparison, learning curve
```

## Quickstart

Requires the Rust toolchain and Python 3.11+.

```bash
# 1. Point categories at a backend. For local development, the included
#    mock backend just echoes back which model it received -- useful for
#    verifying routing decisions without any real LLM API keys.
cp config/routes.example.yaml config/routes.yaml
python -m venv .venv && .venv/bin/pip install -r eval/requirements.txt   # .venv\Scripts\pip on Windows
.venv/bin/python eval/mock_backend.py &                                  # .venv\Scripts\python.exe on Windows

# 2. Run the router (first run downloads ~90MB of MiniLM weights from the
#    Hugging Face Hub into the local HF cache).
ROUTER_CONFIG=config/routes.yaml cargo run --release

# 3. Try it.
curl "http://localhost:8088/route?q=Write+a+Python+function+to+sort+a+list"
curl http://localhost:8088/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a poem about the sea"}]}'
```

Or with Docker: `docker compose up --build` runs the router and mock
backend together (`docker-compose.yml`).

To point at real backends, edit `config/routes.yaml`: set each category's
`base_url` / `api_key_env` / `model` to a real OpenAI-compatible endpoint
(OpenAI itself, a local Ollama server, another gateway — anything that
speaks `/v1/chat/completions`).

> **Windows note:** if the router fails to bind with `os error 10013`, the
> port is likely blocked by Hyper-V's reserved range or antivirus/VPN
> software — pick a different `server.port` in the config.

## Evaluating routing accuracy

`eval/dataset.jsonl` is a 100-prompt, hand-labeled, held-out set (20 per
category, none of them reused as category examples). With the router and
mock backend running:

```bash
.venv/bin/python eval/run_eval.py --router-url http://localhost:8088
```

### Similarity routing (`routing.strategy: similarity`, the default)

**88% accuracy** (88/100) using pure embedding-similarity routing with
`all-MiniLM-L6-v2` and 12 example utterances per category — no training
data beyond the example sentences already in `routes.yaml`.

| Category | Precision | Recall | F1 |
|---|---|---|---|
| business_legal | 0.87 | 1.00 | 0.93 |
| coding | 1.00 | 0.70 | 0.82 |
| creative_writing | 0.90 | 0.90 | 0.90 |
| general_chat | 0.86 | 0.90 | 0.88 |
| math_reasoning | 0.82 | 0.90 | 0.86 |

Doubling the category example set from 6 to 12 utterances took accuracy
from 71% to 88% on this same held-out set — the biggest lever for this
strategy is adding more/better examples in `routes.yaml`, not the model.

### Trained classifier (`routing.strategy: classifier`)

`eval/train_classifier.py` trains a logistic-regression probe on frozen
MiniLM embeddings. It calls the router's own `/embed` endpoint, so there's
only one embedding implementation in the project, never a second copy
re-derived in Python.

The **shipped** `config/classifier.json` is trained on 2,800 prompts: the
public dataset described in the next section plus the 60 `routes.yaml`
examples. Measured end to end through the Rust router (`run_eval.py`,
`confidence_threshold: 0.25`):

| Test set | Classifier (shipped) | Similarity (default, 12 examples/category) |
|---|---|---|
| hand-written `eval/dataset.jsonl` (n=100) | **89.0%** | 88.0% |
| public test split (n=500) | **92.4%** | 52.2% |

Similarity's 52% on public prompts includes prompts that fall below its
0.35 threshold and go to the default backend; those count as misses.

The first version was trained on the 60 `routes.yaml` examples alone. It
scored 94% on the hand-written set, but the next section shows that number
didn't generalize: it got 63% on public prompts. Getting even that first
version working took two real fixes:

1. **First attempt: 7% accuracy** (worse than random). 60 examples in 384
   dimensions is badly underdetermined; `LogisticRegression`'s default
   regularization (`C=1.0`) fits the training set perfectly (100% train
   accuracy) but is nearly random on anything it hasn't seen. Switched to
   `LogisticRegressionCV` (5-fold CV *within the training examples*, never
   touching the held-out eval set) to pick the regularization strength
   properly — **63% accuracy**, and every remaining miss was the classifier
   correctly declining to guess (100% precision on every real category, just
   low recall from an over-conservative `confidence_threshold: 0.35`
   carried over from similarity routing's cosine-similarity scale).
2. Since the failure mode was purely "under-confident, never wrong,"
   lowering `confidence_threshold` to `0.25` (still comfortably above the
   1-in-5 = 0.20 random baseline) was the obvious next move: **94%
   accuracy** on the hand-written set, beating similarity routing.

For the shipped model, the 0.25 threshold was checked on the validation
split instead: no prompts fall below it, so it costs nothing in accuracy.
`train_classifier.py` prints that table. Raising the threshold to 0.5 would
send 4% of prompts to the default backend and raise accuracy on the routed
ones from 93.4% to 95.0%.

The shipped model is the weakest on short conceptual math requests
("Explain the Central Limit Theorem"): math recall on the hand-written set
is 0.65. The public math sources are word problems and exam questions, so
this kind of request is under-represented.

The trained `config/classifier.json` is committed, so `routing.strategy:
classifier` works immediately without retraining — but it's specific to the
category set it was trained on. If you edit `categories` in `routes.yaml`,
retrain before switching to classifier mode. `--train config` is needed
then, because the public dataset's labels are fixed to the five shipped
categories:

```bash
.venv/bin/python eval/build_dataset.py && .venv/bin/python eval/train_classifier.py   # shipped model
.venv/bin/python eval/train_classifier.py --train config                              # after editing categories
```

Similarity routing stays the default despite the lower score: it adapts to
config changes for free, with no separate training/export step and no risk
of a stale model silently mismatching the current category list.

### Beyond 100 prompts: public data, nine models, and a distribution-shift finding

100 test prompts can't separate models that are a few points apart: at ~90%
accuracy the 95% margin of error is about ±6 points. So:

1. **A larger dataset.** `eval/build_dataset.py` maps five public Hugging
   Face datasets onto the five categories: CodeAlpaca and MMLU-Pro computer
   science (coding), GSM8K and MMLU-Pro math (math), MMLU-Pro law and
   business (business/legal), Dolly creative writing and WritingPrompts
   (creative), and Dolly brainstorming/QA (general chat). That gives 3,000
   prompts split 2,000 train / 500 val / 500 test, balanced by category and
   source. Labels come from source metadata, so they're filtered: Dolly
   creative prompts must start with a writing verb, and business questions
   containing digits are dropped because they're arithmetic.
   **Label audit:** I read 100 random test rows: 91 correct, 6 ambiguous,
   3 wrong. The output is gitignored because the sources carry their own
   licenses. The script is seeded, so rerunning it rebuilds the same data.
2. **Nine classifier heads.** `eval/compare_models.py` compares logistic
   regression, linear and RBF SVM, kNN, shrinkage LDA, an MLP, random forest,
   AdaBoost and XGBoost against similarity routing. Hyperparameters are tuned
   on validation data only. Each accuracy comes with a paired-bootstrap 95% CI
   for its difference from logistic regression.
3. **A learning curve.** `eval/learning_curve.py` plots accuracy against
   training examples per category, at 6 to 400 per category.

![Learning curve](docs/learning_curve.png)

All numbers are argmax accuracy with no confidence threshold. Logistic
regression results:

| Trained on | Public test (n=500) | Hand-written (n=100) |
|---|---|---|
| 60 config examples (what ships) | 63.4% | 94.0% |
| 2,500 public prompts | 92.6% | 69.0% |
| Public + config examples (×5) | 92.4% | 89.0% |

What this shows:

- **Each training set does well only on prompts like its own.** The
  hand-written set and the config examples share an author and a style,
  so the 94% above measures in-distribution accuracy, not how well routing
  generalizes. The same model gets 63% on public prompts. The reverse also
  holds: training on public data sends short conceptual requests ("Prove the
  Pythagorean theorem", "Explain the Central Limit Theorem") to coding,
  because the public math data is all word problems and exam questions, and
  short imperative instructions only appear in CodeAlpaca.
- **Combining both is the most robust choice.** It stays strong on both test
  sets (92.4% / 89.0%). One caveat: the ×5 weight was chosen by comparing
  hand-written accuracy at 1×, 5× and 20× (79%, 89%, 89%), so 89% is
  slightly optimistic.
- **Boosting doesn't fit frozen embeddings.** AdaBoost is the worst trained
  model in every setting (46–81% on public test). XGBoost closes the gap as
  data grows (−8.6 points at 60 examples, −0.2 at 2,800), but it never beats
  the linear models. Trees split on one dimension at a time, while MiniLM
  spreads meaning across all 384.
- **The linear and kernel models tie.** Logistic regression, linear SVM,
  RBF SVM, LDA and the MLP stay within about 2 points of each other on public
  test. Only linear SVM on the combined data clears zero there (+1.6,
  CI [+0.2, +3.2]). One outlier: trained on public data alone, RBF SVM
  transfers better to the hand-written set (+8 points, CI [+3, +14]),
  perhaps because its non-linear boundary overfits less to source style.
  That edge vanishes once the config examples are added. The bigger lever
  is data that matches real traffic, not the choice of model.
- **Trained models beat similarity routing at every size.** At 12 examples
  per category, logistic regression scores 80% on public test against
  similarity's 66%, and the gap stays around 9 points even at 400.

```bash
.venv/bin/python eval/build_dataset.py                      # ~3k prompts -> eval/data/
.venv/bin/python eval/compare_models.py --train combined    # or: config | public
.venv/bin/python eval/learning_curve.py                     # -> docs/learning_curve.png
.venv/bin/python eval/site_chart.py                         # -> website chart in docs/index.html
```

All three scripts embed through the running router's `/embed` endpoint and
cache the vectors in `eval/data/embedding_cache.npz`. They default to
`http://127.0.0.1:8088` rather than `localhost`: on Windows, `localhost`
tries IPv6 first, and since the router listens only on IPv4, each request
waited about 200 ms before falling back (measured: 0.25 s vs. 0.04 s per
call).

## Security: PII redaction and prompt guard

Both are off by default; turn them on per-deployment in `routes.yaml`:

```yaml
security:
  pii:
    enabled: true
    action: redact   # or "block"
  prompt_guard:
    enabled: true
    extra_patterns: ["reveal the admin password"]   # on top of the built-ins
```

- **Prompt guard** blocks requests containing known jailbreak phrases
  ("ignore previous instructions", "you are now DAN", etc.) with `403` and
  `{"error": {"type": "prompt_guard_triggered", ...}}`, before any embedding
  or backend call happens.
- **PII detection** scans for emails, US phone numbers, SSNs, a 16-digit
  card format, and IPv4 addresses. In `block` mode it rejects the request
  with `400` and `{"error": {"type": "pii_detected", ...}}`; in `redact`
  mode it replaces matches with `[REDACTED_EMAIL]`-style placeholders in the
  message before it's embedded, routed, or forwarded to the backend.

Both are **plain regex/substring heuristics**, not the trained
classifiers/NER models a production system would use — they catch obvious
cases, not adversarial paraphrases or non-US PII formats. Good enough to
demonstrate the mechanism end-to-end (see the integration tests), not a
compliance tool.

## Streaming

Send `"stream": true` in the request body and the router skips the semantic
cache, proxies to the routed backend, and pipes the backend's response body
straight through as it arrives (no buffering, no JSON re-serialization) —
routing decision headers (`x-router-category` etc.) are still attached, and
whatever `content-type` the backend sent is passed through as-is.

## Observability: OpenTelemetry tracing

Structured console logging (`RUST_LOG=info`, `tracing_subscriber`) always
works. Set `OTEL_EXPORTER_OTLP_ENDPOINT` and the router additionally exports
spans over OTLP/HTTP — every request becomes one trace with per-stage
timing (`tower_http::trace::TraceLayer` for the HTTP-level span, then
nested `prompt_guard` / `pii_scan` / `embed` / `cache_lookup` / `route` /
`proxy_backend_call` spans inside it), matching the original project's
"fine-grained visibility into the request processing pipeline" feature.
It's best-effort: an unreachable collector logs a warning at startup and
the router runs exactly as normal, tracing just doesn't leave the process.

```bash
docker compose up --build   # now also starts Jaeger
```

Then open **http://localhost:16686**, pick the `semantic-router` service,
and look at a trace for any request you've sent — the security/embed/cache/
route/backend breakdown is right there per-span. Outside Docker: run
`docker run -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one:latest`
and `export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318` before
`cargo run`.

## Testing

```bash
cargo test
```

29 unit tests (cosine similarity, category selection, cache eviction,
request parsing, PII regexes, prompt-guard matching, classifier math) plus
7 integration tests that spin up a real Candle/MiniLM embedder and a mock
backend and assert, end-to-end over real HTTP: correct category routing
under *both* routing strategies (including against the actual committed
`classifier.json`, so a stale/broken weights file fails CI), prompt-guard
blocking, PII block mode, PII redact mode (verifying the *backend* actually
received the scrubbed text), and SSE streaming passthrough.

`.github/workflows/ci.yml` runs `cargo fmt --check`, `cargo clippy --all-targets
-- -D warnings`, and the full test suite above on every push/PR (plus a
syntax check over the eval scripts).

## Deploying to Kubernetes

`deploy/k8s/` has a Deployment (readiness/liveness probes on `/healthz`,
resource requests/limits, an `emptyDir` for the HF model cache),
a ClusterIP Service, and a Kustomization that bakes `config/routes.example.yaml`
into a ConfigMap:

```bash
docker build -t your-registry/semantic-router:latest . && docker push your-registry/semantic-router:latest
kubectl apply -k deploy/k8s
```

Point the `kustomization.yaml`'s `configMapGenerator` at your own
`routes.yaml` (with real backends, not the mock) before deploying anywhere
that isn't a demo. Set `OTEL_EXPORTER_OTLP_ENDPOINT` on the container if
your cluster already runs an OTLP collector.

## What's here vs. what's not

This implements the core routing idea end-to-end and working, both ways:
zero-training embedding similarity *and* a trained linear classifier that
beats it, an OpenAI-compatible proxy with streaming passthrough, a semantic
cache, heuristic PII/prompt-guard security, OpenTelemetry tracing, a
Kubernetes deployment, and measured accuracy numbers for both routing
strategies. It does **not** implement the original project's remaining,
harder infrastructure:

- A fine-tuned transformer classifier (e.g. BERT, or SetFit-style
  contrastive tuning of MiniLM) in place of the frozen-embedding linear
  probe here. The comparison above suggests the head isn't the bottleneck:
  nine heads land within a few points of each other. Fine-tuning the
  encoder, or training data closer to real traffic, are the remaining
  levers.
- Production-grade PII/NER detection in place of the regex heuristics here
- An HNSW (or similar) index if the category/example count grows large
  enough that brute-force cosine search stops being fast enough

## License

MIT — see [LICENSE](LICENSE).
