//! Adapt the host-independent Llama graph builder to Magnetar's WIT capability.

use crate::plan::{self, BandedRopeScaling, Config, Phase, RopeScaling, Segment};
use magnetar_component_api::v1_21::{
    Guest, export,
    magnetar::model_component_graph::{
        expert_popularity::ExpertRanking, graph_builder as gb, model_config as mc,
    },
};

struct Host;

// The graph-builder adapter is the SDK's, written once for every Component.
magnetar_component_sdk::wit_graph_sink!(Host, gb);

/// The architecture the Runtime bound to the active Model Instance.
fn config() -> Config {
    let a = mc::model_config();
    Config {
        hidden_size: a.hidden_size,
        intermediate_size: a.intermediate_size,
        num_hidden_layers: a.num_hidden_layers,
        num_attention_heads: a.num_attention_heads,
        num_key_value_heads: a.num_key_value_heads,
        head_dimension: a.head_dimension,
        vocabulary_size: a.vocabulary_size,
        rms_norm_eps: a.rms_norm_eps,
        rope_theta: a.rope_theta,
        tie_word_embeddings: a.tie_word_embeddings,
        attention_bias: a.attention_bias,
        hidden_activation: mc::hidden_activation(),
        rope_scaling: mc::rope_scaling().map(|scaling| match scaling {
            mc::RopeFrequencyScaling::Banded(banded) => RopeScaling::Banded(BandedRopeScaling {
                factor: banded.factor,
                low_freq_factor: banded.low_freq_factor,
                high_freq_factor: banded.high_freq_factor,
                original_max_position_embeddings: banded.original_max_position_embeddings,
            }),
            mc::RopeFrequencyScaling::Yarn(_) => RopeScaling::Yarn,
        }),
    }
}

fn build(
    phase: Phase,
    sequence_length: u64,
    position_offset: u64,
    kv_append: bool,
    range: Option<(u32, u32)>,
) -> String {
    let config = config();
    let (start_layer, end_layer) = range.unwrap_or((0, config.num_hidden_layers));
    plan::build_graph(
        &mut Host,
        &config,
        Segment {
            phase,
            sequence_length,
            position_offset,
            start_layer,
            end_layer,
            kv_append,
        },
    )
    .unwrap_or_else(|reason| panic!("{reason}"))
}

/// The graph arguments a decode-phase pass builds from, as one pure function
/// of the committed cached token count and the pass's own sequence length:
/// the decode phase, the sequence length, the absolute first position (the
/// committed count) and KV append. Pure -- it calls no host import -- so the
/// parameter order (committed count first, sequence length second) is
/// testable on the host. `build_extend_graph` builds from it, and
/// `build_decode_graph` delegates to `build_extend_graph(cached, 1)` -- the
/// pair the contract requires to be source-identical.
fn decode_pass(cached_token_count: u64, sequence_length: u64) -> (Phase, u64, u64, bool) {
    (Phase::Decode, sequence_length, cached_token_count, true)
}

/// The graph arguments a prefill pass over the tokens that follow a
/// committed history builds from: the prefill phase, the sequence length,
/// the absolute first position (the committed count) and KV append -- a
/// history prefill appends the pass's keys and values to the history it
/// reads. Pure -- it calls no host import -- so the parameter order
/// (sequence length first, committed count second, the opposite order from
/// the decode pass) is testable on the host.
fn prefill_pass_with_history(
    sequence_length: u64,
    cached_token_count: u64,
) -> (Phase, u64, u64, bool) {
    (Phase::Prefill, sequence_length, cached_token_count, true)
}

struct Component;

impl Guest for Component {
    fn build_prefill_graph(sequence_length: u64) -> String {
        build(Phase::Prefill, sequence_length, 0, false, None)
    }

    fn build_decode_graph(cached_token_count: u64) -> String {
        // The contract makes `build_extend_graph(cached_token_count, 1)`
        // exactly this graph -- source-identical, not merely
        // output-equivalent -- so this export delegates to it rather than
        // restating the same arguments.
        Self::build_extend_graph(cached_token_count, 1)
    }

    fn build_prefill_graph_segment(
        sequence_length: u64,
        start_layer: u32,
        end_layer: u32,
    ) -> String {
        build(
            Phase::Prefill,
            sequence_length,
            0,
            false,
            Some((start_layer, end_layer)),
        )
    }

    fn build_decode_graph_segment(
        cached_token_count: u64,
        start_layer: u32,
        end_layer: u32,
    ) -> String {
        build(
            Phase::Decode,
            1,
            cached_token_count,
            true,
            Some((start_layer, end_layer)),
        )
    }

    /// Extends the committed cache with `sequence_length` new token
    /// positions, for speculative decoding and multi-token prediction: the
    /// decode phase at the absolute first position `cached_token_count`,
    /// appending the pass's keys and values to the KV cache. The committed
    /// count comes first, the sequence length second; a length of 1 is
    /// `build_decode_graph` exactly (see `decode_pass`).
    fn build_extend_graph(cached_token_count: u64, sequence_length: u64) -> String {
        let (phase, sequence_length, position_offset, kv_append) =
            decode_pass(cached_token_count, sequence_length);
        build(phase, sequence_length, position_offset, kv_append, None)
    }

    /// Prefills `sequence_length` real tokens after exactly
    /// `cached_token_count` previously committed tokens: the prefill phase
    /// at the absolute first position `cached_token_count`, appending the
    /// pass's keys and values to the history it reads. The sequence length
    /// comes first, the committed count second -- the opposite order from
    /// `build_extend_graph` (see `prefill_pass_with_history`).
    fn build_prefill_graph_with_history(sequence_length: u64, cached_token_count: u64) -> String {
        let (phase, sequence_length, position_offset, kv_append) =
            prefill_pass_with_history(sequence_length, cached_token_count);
        build(phase, sequence_length, position_offset, kv_append, None)
    }

    /// The layer-segment counterpart of `build_prefill_graph_with_history`,
    /// with the same `[start_layer, end_layer)` boundaries and the same
    /// absolute committed-token boundary.
    fn build_prefill_graph_segment_with_history(
        sequence_length: u64,
        cached_token_count: u64,
        start_layer: u32,
        end_layer: u32,
    ) -> String {
        let (phase, sequence_length, position_offset, kv_append) =
            prefill_pass_with_history(sequence_length, cached_token_count);
        build(
            phase,
            sequence_length,
            position_offset,
            kv_append,
            Some((start_layer, end_layer)),
        )
    }

    /// The expert ranking this Component serves for the active Model
    /// Instance: `none`, because Llama bundles no rankings. Answering `none`
    /// requires no architecture fields, and the WIT does not require reading
    /// `model-config` for that answer. The Runtime records it as "no ranking
    /// served": no Provider receives a ranking, and none is fabricated.
    fn expert_priors() -> Option<ExpertRanking> {
        None
    }
}

export!(Component);

#[cfg(test)]
mod tests {
    use super::*;

    /// `build_extend_graph(c, 1)` must be `build_decode_graph(c)`: the
    /// decode phase, a one-token pass whose absolute first position is the
    /// committed count, appending to the KV cache. The expected values are
    /// written out independently of the helper's implementation, and no
    /// host import is called (these run natively).
    #[test]
    fn decode_pass_length_one_is_the_decode_graph_pass() {
        let (phase, sequence_length, position_offset, kv_append) = decode_pass(7, 1);
        assert!(matches!(phase, Phase::Decode));
        assert_eq!(sequence_length, 1);
        assert_eq!(position_offset, 7);
        assert!(kv_append);
    }

    /// A multi-token extend keeps the decode phase, takes the committed
    /// count as the absolute first position and the new length second, and
    /// appends -- pinning the parameter order (count first, length second)
    /// against an accidental swap of the two `u64` parameters.
    #[test]
    fn decode_pass_multi_token_extends_the_committed_cache() {
        let (phase, sequence_length, position_offset, kv_append) = decode_pass(41, 4);
        assert!(matches!(phase, Phase::Decode));
        assert_eq!(sequence_length, 4);
        assert_eq!(position_offset, 41);
        assert!(kv_append);
    }

    /// A history prefill takes the sequence length first and the committed
    /// count second -- the opposite order from the decode pass -- at the
    /// absolute first position the count declares, appending to the history
    /// it reads. No host import is called (this runs natively).
    #[test]
    fn prefill_pass_with_history_takes_the_length_first() {
        let (phase, sequence_length, position_offset, kv_append) = prefill_pass_with_history(3, 11);
        assert!(matches!(phase, Phase::Prefill));
        assert_eq!(sequence_length, 3);
        assert_eq!(position_offset, 11);
        assert!(kv_append);
    }
}
