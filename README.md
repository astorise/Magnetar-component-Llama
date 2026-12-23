# magnetar-component-llama

## Purpose

A WebAssembly Component implementing the Llama decoder-only model
architecture family for the [Magnetar](https://github.com/astorise/Magnetar)
local AI Runtime. It supplies prefill/decode graph semantics for
Llama-compatible Model Artifacts through the Runtime's Model Component
contract, without ever selecting a Provider, Device, or receiving native
Runtime handles -- per Magnetar's architectural invariants (Components
request Capabilities, not Providers or Devices).

## Status

The Component requires the checkpoint activation to be known and equal to
`silu`. It rejects unknown activations, other activation functions and YaRN.

**Real, configurable Model Component.** Implements the same
`magnetar:model-component-graph@1.21.0` `model-component-graph-producer`
world [`components/qwen`](https://github.com/astorise/Magnetar-component-Qwen)
implements, with structurally identical graph-building logic: Llama (1/2/3)
and Qwen2/2.5 are both real, well-documented instances of the same
pre-norm, RoPE, grouped-query-attention, SwiGLU-gated decoder block --
Qwen2's own architecture is Llama's with an added QKV bias term, not a
different block shape (see `src/lib.rs`'s own module doc comment for the
full reasoning). Every axis that actually differs between the two
families is already expressed generically by `model-config`'s
`architecture-config` record; there is no separate Llama-specific graph
shape to add beyond what that contract already models. The one
Llama-specific semantic, Llama 3's per-frequency RoPE scaling
(`rope_scaling.rope_type = "llama3"`), is read through `model-config`'s
`rope-scaling` (`1.4.0`) and declared by this Component on its `rope`
nodes as the portable `frequency_scaling` attributes; the Runtime only
forwards them. Magnetar's Runtime
still has no interim, Rust-native Llama implementation (unlike Qwen's own
`qwen_model_component.rs` fixture path) -- this WASM Component is Llama's
only graph-production authority.

## Governing contract

Implements `model-component-graph-contract` (`magnetar:model-component-
graph@1.21.0`), the same WIT interface `components/qwen` targets -- see
that Component's README and the main
[Magnetar](https://github.com/astorise/Magnetar) repository's
`openspec/specs/model-component-graph-contract/spec.md` for the full
contract. Llama-specific requirements (real checkpoint compatibility,
tokenizer family, adapter/quantization scope) are tracked in the main
repository's `llama-model-component` capability spec.

## Exported graphs

The Component implements the whole `model-component-graph-producer` world of
contract 1.21.0. The four exports added since 1.8.0:

- `build-prefill-graph-with-history(sequence-length, cached-token-count)`
  (1.19.0): a prefill of the real tokens that follow exactly
  `cached-token-count` committed ones -- the prefill phase at the absolute
  first position the count declares, appending the pass's keys and values to
  the history it reads. The length comes first, the count second.
- `build-prefill-graph-segment-with-history(sequence-length,
  cached-token-count, start-layer, end-layer)` (1.19.0): its layer-segment
  counterpart, with the same `[start-layer, end-layer)` boundaries; a segment
  starting past layer 0 begins from a declared `hidden_states_in` input.
- `build-extend-graph(cached-token-count, sequence-length)` (1.21.0): a
  decode-phase pass of `sequence-length` new positions at the cached boundary,
  for speculative decoding and multi-token prediction. The count comes first,
  the length second -- the opposite order from the history prefill.
  `build-decode-graph(cached-token-count)` delegates to
  `build-extend-graph(cached-token-count, 1)` -- the pair the contract
  requires to be source-identical.
- `expert-priors()` (1.20.0): answers `none`. Llama bundles no expert
  rankings; answering `none` requires no architecture fields, and the Runtime
  records it as "no ranking served". No ranking is fabricated.

Whether a graph appends to the KV history is an explicit input to the graph
builder (`Segment::kv_append` in `src/plan.rs`), not inferred from the phase:
a history prefill appends too, which is why the field exists.

**Evidence, and its limits.** These graphs are pinned by host-side golden
tests (`tests/golden/`) that record every graph-builder call the builder
makes, and the new exports' argument order by native unit tests of the pure
mapping helpers in `src/component.rs`; the crate is also built for
`wasm32-wasip2` and validated as a Component Model artifact (see
`graph-integration.yml`). No Runtime has dispatched the new exports against a
live Model Instance yet -- that qualification waits on the Runtime's
contract-1.21 authorization -- so nothing here claims native Guest
invocation, Runtime dispatch, Wasmtime linking, or GPU/Provider attention
evidence.

The dense-Llama builder does not yet have a declared-configuration refusal
gate for mixture-of-experts, expert routing/normalization, or geodesic-hybrid
forms. That gap predates this contract migration and needs a separate
follow-up; support for those forms is not claimed here.

## Relationship to magnetar-runtime

This Component would be loaded and validated by the Runtime's Component
Engine (Wasmtime-backed on native targets, browser-hosted on `wasm32`) and
never run with direct hardware, filesystem, or network access. The main
[Magnetar](https://github.com/astorise/Magnetar) repository pins it by
commit (`repositories.lock`) and places it at `components/llama`.

## Built on the shared crates

The graph IR (`Phase`, `KvRole`, `Value`, `Attr`, `Kv`, `Node`), the `GraphSink`
the builder writes to and the adapter to the contract's `graph-builder` come from
[`magnetar-component-sdk`](https://github.com/astorise/magnetar-component-sdk),
and the contract itself (the WIT file and its generated bindings, version
1.21.0) from [`magnetar-component-api`](https://github.com/astorise/magnetar-component-api)
with its `v1_21` feature. Both are git dependencies pinned by commit while they
are in development, and published once stable. `src/plan.rs` keeps only what is
specific to Llama: the configuration and the graph; `src/component.rs` reads the
Runtime's `model-config` and calls the builder.

`tests/golden/` holds the graphs the builder emits, recorded before it moved onto
either crate (from the unmodified graph code, run on the host against a recording
stand-in for the Runtime's imports); `tests/golden_graphs.rs` compares every call
against them. Regenerate them deliberately with
`UPDATE_GOLDEN=1 cargo test --test golden_graphs`.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on every push to
`main`. It calls the Module CI workflow that the main
[Magnetar](https://github.com/astorise/Magnetar) repository defines once for
all module repositories
([`submodule-ci.yml`](https://github.com/astorise/Magnetar/blob/main/.github/workflows/submodule-ci.yml)):
formatting and tests with the committed `Cargo.lock`.
`.github/workflows/graph-integration.yml` also runs the tests with the `bindings`
feature (the adapter to the contract, built for the host), builds the Component
for `wasm32-wasip2` and validates it as a Component Model artifact.

The crate is built inside a Magnetar checkout, at `components/llama`, with the Rust
toolchain Magnetar pins. The Magnetar revision is the branch named like this
repository's branch when Magnetar has one, otherwise Magnetar's `main`; the
first step of each run prints which one was used. A change that spans both
repositories is validated by pushing the Magnetar branch first, then a branch
of the same name here.

`.github/workflows/qualification.yml` asks a different question: does the
Magnetar Runtime accept the artifact this Component builds? It calls Magnetar's
reusable
[`component-qualification.yml`](https://github.com/astorise/Magnetar/blob/main/.github/workflows/component-qualification.yml),
which builds this Component for the Component Model inside a Magnetar checkout,
in place of the one Magnetar pins, validates it and runs the Runtime's tests that
consume it (`tools/qualify_component.sh list`, in Magnetar, says which). The
tests stay in Magnetar; this repository only names the Component (`llama`).
`magnetar-component.qualification.yaml` declares the 1.21.0 imports of the
fresh artifact, including the types-only `expert-popularity` interface. The
qualification script injects the artifact's real digest into the template;
Runtime registration still checks that digest and every import against the
executable.

Clippy is not run here: the package name fails the `non_snake_case` lint on
the crate name. `cargo-deny` is not run either: the two shared crates are git
dependencies, which the policy's `sources` check refuses until they are
published.

A test failure that names `Cargo.lock` means the Runtime's dependency set
changed in Magnetar; refresh the lockfile with `cargo update -w` from this
crate's directory inside a Magnetar checkout.

To reproduce the checks locally, from a Magnetar checkout with this
repository at its submodule path:

```bash
cargo fmt --manifest-path components/llama/Cargo.toml -- --check
cargo test --locked --manifest-path components/llama/Cargo.toml
```
