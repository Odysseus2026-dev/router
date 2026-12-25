//! HTTP router implementations

mod completion_output;
mod completion_route;
pub mod dp_utils;
mod epd;
pub mod logprobs_merge;
pub mod openai_router;
mod pd_cached_tokens;
mod pd_decode_bucket;
mod pd_decode_kvbal;
#[cfg(test)]
mod pd_decode_kvbal_sim;
mod pd_decode_prefix;
pub mod pd_frame;
mod pd_intra_engine;
mod pd_kv_state;
mod pd_kv_predict;
mod pd_mm_layout;
mod pd_prefill_admit;
mod pd_prefill_affinity;
mod pd_prefill_cost;
mod pd_program_adapter;
pub mod pd_router;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod pd_sglbal_golden_tests;
pub mod pd_types;
mod pd_warm_remote;
mod program_adapter;
pub mod router;
mod sse;
mod usage_merge;
pub mod vllm_pd_router;
pub mod vllm_service_discovery;
