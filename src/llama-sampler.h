#pragma once

#include "llama.h"

#include <map>
#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

// If the chain's first non-empty backend sampler is top-k, returns its k (> 0); otherwise 0.
int32_t llama_sampler_backend_leading_top_k(const llama_sampler * sampler);

// Apply backend samplers in the chain after a batched top-k pre-filter of size prefiltered_k.
void llama_sampler_backend_apply_prefiltered(
        llama_sampler      * sampler,
        ggml_context       * ctx,
        ggml_cgraph        * gf,
        llama_sampler_data * data,
        int32_t              prefiltered_k);

struct llama_sampler_batched_op {
    enum kind_t {
        TOP_K,
        TOP_P,
        MIN_P,
        TEMP,
        DIST,
        GREEDY,
    } kind;
    int32_t k = 0;
    float   p = 0.0f;
    float   t = 1.0f;

    bool operator==(const llama_sampler_batched_op & o) const {
        return kind == o.kind && k == o.k && p == o.p && t == o.t;
    }
    bool operator!=(const llama_sampler_batched_op & o) const {
        return !(*this == o);
    }
};

struct llama_sampler_batched_plan {
    std::vector<llama_sampler_batched_op> ops;
    bool has_dist    = false;
    bool has_sampled = false;

    bool operator==(const llama_sampler_batched_plan & o) const {
        return ops == o.ops && has_dist == o.has_dist && has_sampled == o.has_sampled;
    }
    bool operator!=(const llama_sampler_batched_plan & o) const {
        return !(*this == o);
    }
};

// Extract a 2D-batchable backend sampling plan if all samplers in the map are homogeneous
// and terminate in a backend dist or greedy sampler.
bool llama_samplers_get_batched_plan(
        const std::map<llama_seq_id, llama_sampler *> & samplers,
        llama_sampler_batched_plan & out);

// Draw one uniform [0, 1) sample from a sampler chain's backend dist sampler,
// advancing its transactional RNG state identically to backend_set_input.
float llama_sampler_backend_dist_draw(llama_sampler * sampler);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
