#pragma once
// Scheduler adapter for eager model execution and token selection.
// The caller supplies pick callbacks for its world: a full-vocabulary pick
// at world 1 or a distributed pick over rank-local logits. Distributed
// picks are collectives, so every rank must call them in the same order.
//
// An optional Sample callback enables stochastic sampling. Each request
// slot retains its parameters, counter RNG and token context for penalties.
// configure_sampling() initializes that state before the prefill pick.
// Nonpositive temperature uses the greedy callback; an adapter without a
// Sample callback reports that it supports greedy decoding only.
//
// Allocate pick buffers before decoding. Allocating device-related memory
// inside a pick can synchronize with another rank's spinning collective.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <span>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/dtypes.hpp"
#include "common/log.hpp"
#include "engine/decode_outputs.hpp"
#include "engine/image_prefill.hpp"
#include "engine/nvme_tier.hpp"
#include "engine/prefix_arena.hpp"
#include "engine/prefill_task.hpp"
#include "engine/mixed_prefill.hpp"
#include "sample/sampler.hpp"
#include "sched/scheduler.hpp"
#include "text/tool_grammar.hpp"
#include "engine/speculative.hpp"
#include "engine/verify_schedule.hpp"

namespace dgpp {

// CONSTRAINED DECODING (M6 6g): an adapter built with a GrammarVocab keeps
// a grammar state per slot (configure_constraint), hands the next
// position's mask to the sampler closure with every decision — a
// constrained slot decides through the closure whatever its temperature,
// the masked argmax at 0 — and advances the state with the committed
// token. The mask is null for unconstrained slots, so nothing changes for
// them.
template <class Model>
class EagerEngineAdapter : public sched::SchedulerEngine {
 public:
  using Pick = DecodePick;
  // `mask` is null when the position is unconstrained; `bias`
  // is the request's dense logit_bias row over [0, this rank's slice end),
  // null when the request has none.
  using Sample = DecodeSample;
  static constexpr bool kEagerMtp = [] {
    if constexpr (requires { Model::kEagerMtp; }) return Model::kEagerMtp;
    return false;
  }();

  // `prefix_slots` (M7): snapshot slots of the prefix cache's arena this
  // engine holds (0: no cache; the scheduler then never calls the prefix
  // ops and the op stream is the pre-cache one).
  EagerEngineAdapter(Model* model, int max_requests, Pick pick,
                   Sample sample = nullptr,
                   const text::GrammarVocab* grammar_vocab = nullptr,
                   int prefix_slots = 0)
      : model_(model),
        slots_(max_requests),
        pick_(std::move(pick)),
        sample_(std::move(sample)),
        grammar_vocab_(grammar_vocab),
        pending_(static_cast<size_t>(max_requests), -1),
        state_(static_cast<size_t>(max_requests)),
        arena_(model, prefix_slots) {
    spec_.resize(static_cast<size_t>(max_requests));
    mtp_drafts_.resize(static_cast<size_t>(max_requests));
    mtp_slot_attempts_.resize(static_cast<size_t>(max_requests));
    mtp_slot_accepts_.resize(static_cast<size_t>(max_requests));
    prefills_.resize(static_cast<size_t>(max_requests));
    if constexpr (requires { model_->set_prefill_monitor(prefill_monitor()); })
      model_->set_prefill_monitor(prefill_monitor());
  }

  ~EagerEngineAdapter() override {
    for (size_t slots = 2; slots < sampled_tool_depth_.size(); ++slots) {
      const auto& counts = sampled_tool_depth_[slots];
      if (counts.considered)
        DGPP_LOG_INFO("DSpark sampled tool depth: slots={} optional proposals={} dropped={}",
                      slots, counts.considered, counts.dropped);
    }
    if (batch_draft_early_rows_)
      DGPP_LOG_INFO("DSpark optional draft score: pruned {} groups and skipped {} complete calls",
                    batch_draft_early_rows_, batch_draft_early_calls_);
  }

  int max_concurrent_requests() const override { return slots_; }
  void configure_eager_mtp(int depth, SpecPickRows pick_rows, bool schedule = false,
      float row_ms = 8, float base_ms = 28, float lambda = 0, int min_depth = 1, bool adapt = true) override {
    if constexpr (kEagerMtp) {
      if (!model_->mtp_enabled() || depth < 1 || depth >= kSpecRows ||
          depth + 1 > model_->max_decode_rows() || !pick_rows)
        throw std::invalid_argument("eager MTP: invalid model, depth or row picker");
      mtp_depth_ = depth;
      if constexpr (requires { model_->set_eager_draft_outputs(depth, schedule, batched_neural_depth_); }) {
        // Batched redrafting and the single-request confidence/lookup path
        // have different cost curves. Cap only the batched neural walk.
        const char* batch_cap = std::getenv("DGPP_DSV41_BATCH_DRAFT_DEPTH");
        batched_neural_depth_ = depth;
        if (batch_cap && std::string_view(batch_cap) != "0") {
          const std::string_view cap(batch_cap);
          if (cap.size() != 1 || cap.front() < '1' || cap.front() > '5')
            throw std::invalid_argument("DGPP_DSV41_BATCH_DRAFT_DEPTH requires 0 or a depth from 1 to 5");
          batched_neural_depth_ = std::min(depth, cap.front() - '0');
        }
        if constexpr (requires { model_->host_confidence(); }) {
          const char* mode = std::getenv("DGPP_DSV41_BATCH_DRAFT_CONFIDENCE");
          batched_draft_confidence_ = mode && std::string_view(mode) == "1" && model_->host_confidence();
          if (batched_draft_confidence_) {
            const char* minimum = std::getenv("DGPP_DSV41_BATCH_DRAFT_MIN_DEPTH");
            if (minimum && std::string_view(minimum) == "1") batched_draft_min_depth_ = 1;
            else if (minimum && std::string_view(minimum) != "2")
              throw std::invalid_argument("DGPP_DSV41_BATCH_DRAFT_MIN_DEPTH requires 1 or 2");
          }
        }
        const char* adaptive = std::getenv("DGPP_DSV41_ADAPT_NEURAL_DEPTH");
        adaptive_neural_depth_ = 0;
        if (adaptive && depth == 5 && !schedule) {
          if (std::string_view(adaptive) == "1") adaptive_neural_depth_ = 1;
          if (std::string_view(adaptive) == "2") adaptive_neural_depth_ = 2;
          if (std::string_view(adaptive) == "3") adaptive_neural_depth_ = 3;
          if (std::string_view(adaptive) == "4") adaptive_neural_depth_ = 4;
          if (std::string_view(adaptive) == "5") adaptive_neural_depth_ = 5;
        }
      }
      mtp_pick_rows_ = std::move(pick_rows);
      if (!(row_ms > 0) || !(base_ms >= 0) || !(lambda >= 0) || min_depth < 1 || min_depth > depth)
        throw std::invalid_argument("eager MTP: invalid depth scheduler");
      if constexpr (requires { model_->set_eager_draft_outputs(depth, schedule, batched_neural_depth_); })
        model_->set_eager_draft_outputs(depth, schedule || adaptive_neural_depth_ >= 3 || batched_draft_confidence_,
                                        batched_neural_depth_);
      mtp_schedule_ = schedule;
      if (batched_draft_confidence_ && !schedule) {
        const int capacity = decode_batch_capacity();
        sampled_tool_depth_.resize(static_cast<size_t>(capacity) + 1);
        if (capacity >= 2)
          DGPP_LOG_INFO("DSpark sampled tool depth: free-text confidence enabled for 2..{} drafting slots, "
                        "minimum {} proposals, cap {}", capacity, batched_draft_min_depth_, batched_neural_depth_);
      }
      mtp_row_ms_ = row_ms; mtp_base_ms_ = base_ms; mtp_min_depth_ = min_depth;
      mtp_lambda_floor_ = lambda > 0 ? lambda : verify_reservation_lambda(base_ms, row_ms);
      mtp_lambda_ = mtp_lambda_floor_; mtp_adapt_ = adapt;
      mtp_confidence_.resize(static_cast<size_t>(model_->confidence_rows()));
    } else {
      throw std::invalid_argument("eager MTP is not supported by this model");
    }
  }
  void configure_eager_lookup(int nmin, int nstrong, int agree, int tail) override {
    if (mtp_depth_ == 0 || nmin < 0 || nmin > 64 || nstrong < nmin || nstrong > 64 || agree < 0 ||
        tail < 0 || tail > eager_verify_rows(*model_) - 1 - mtp_depth_)
      throw std::invalid_argument("eager lookup requires MTP and valid match thresholds");
    if (tail && mtp_schedule_) throw std::invalid_argument("eager lookup tail requires fixed MTP depth");
    if constexpr (kEagerMtp)
      if (mtp_depth_ + tail + 1 > model_->max_decode_rows())
        throw std::invalid_argument("eager lookup exceeds decode row capacity");
    lookup_tail_ = tail;
    const char* confirmation = std::getenv("DGPP_DSV41_CONFIRMED_COPY");
    confirm_long_copy_ = mtp_depth_ + tail > 31 && confirmation && std::string_view(confirmation) == "1";
    lookup_min_ = nmin;
    const char* direct = std::getenv("DGPP_DSV41_LOOKUP_PROPOSALS");
    direct_history_proposals_ = nmin > 0 && direct && direct[0] == '1';
    lookup_strong_ = nstrong;
    lookup_agree_ = agree;
  }
  std::optional<expert::CacheTelemetry> expert_paging_metrics() const override {
    if constexpr (requires { model_->expert_cache(); }) {
      if (const auto* cache = model_->expert_cache()) return cache->telemetry();
    }
    return std::nullopt;
  }
  void release_execution_thread() override {
    if constexpr (requires { model_->release_execution_thread(); }) model_->release_execution_thread();
  }
  void bind_execution_thread() override {
    if constexpr (requires { model_->bind_execution_thread(); }) model_->bind_execution_thread();
  }
  int64_t pool_blocks_total() const override {
    return model_->kv_blocks_total();
  }
  int64_t pool_blocks_in_use() const override {
    return model_->kv_blocks_in_use();
  }
  int64_t blocks_for_tokens(int64_t tokens) const override {
    return model_->kv_blocks_for_tokens(tokens);
  }

  bool supports_sampling() const override {
    return static_cast<bool>(sample_);
  }
  bool supports_logprobs() const override {
    return static_cast<bool>(sample_);
  }
  void configure_sampling(int req, const sample::Params& sampling,
                          uint64_t seed) override {
    sample::validate_params(sampling);
    if (sampling.temperature > 0.0f && !sample_)
      throw std::logic_error(
          "generation engine: no sampler bound — this engine is greedy-only");
    SlotState& s = state_.at(static_cast<size_t>(req));
    s.params = sampling;
    s.rng = sample::Rng{seed, 0};
    s.reset_lookup();
    s.context.clear();
    s.logprobs.clear();
  }
  void configure_logprobs(int req, int logprobs) override {
    if (logprobs >= 0 && !sample_)
      throw std::logic_error(
          "generation engine: no sampler bound — no logprobs either");
    SlotState& s = state_.at(static_cast<size_t>(req));
    s.report_logprobs = logprobs >= 0;
    s.logprobs.clear();
  }
  std::vector<sample::Result> take_logprobs(int req) override {
    SlotState& s = state_.at(static_cast<size_t>(req));
    std::vector<sample::Result> out;
    out.swap(s.logprobs);
    return out;
  }
  bool supports_constraints() const override {
    return grammar_vocab_ != nullptr && grammar_vocab_->usable() &&
           static_cast<bool>(sample_);
  }
  void configure_constraint(int req, const text::GrammarSpec& grammar) override {
    SlotState& s = state_.at(static_cast<size_t>(req));
    s.grammar.reset();
    if (!grammar.active()) return;
    if (!supports_constraints())
      throw std::logic_error(
          "generation engine: no grammar vocabulary — this engine cannot "
          "constrain the pick");
    s.grammar = std::make_unique<text::GrammarState>(
        grammar_vocab_, grammar, /*prompt_opens_thinking=*/true);
  }

  int32_t prefill(int req, const std::vector<int64_t>& prompt) override {
    return open_slot(req, prompt, [&] { return model_->session_prefill(req, prompt); });
  }
  void set_prefill_group(bool on) override { prefill_group_ = on; }
  int64_t prefill_group_span_limit() const override {
    if (!prefill_group_) return 0;
    if constexpr (requires { model_->prefill_group_span_limit(); })
      return model_->prefill_group_span_limit();
    return 0;
  }
  int64_t prefill_group_total_limit() const override {
    if constexpr (requires { model_->max_tokens(); }) return model_->max_tokens();
    return 0;
  }
  std::vector<int32_t> prefill_group(const std::vector<int>& reqs,
      const std::vector<const std::vector<int64_t>*>& prompts) override {
    if (reqs.empty() || reqs.size() != prompts.size())
      throw std::invalid_argument("eager engine: prefill_group takes one prompt per request");
    if constexpr (requires { model_->session_prefill_group(reqs, prompts); }) {
      if (reqs.size() > 1 && prefill_group_span_limit() > 0) {
        for (size_t i = 0; i < reqs.size(); ++i) {
          const size_t req = static_cast<size_t>(reqs[i]);
          if (!prompts[i]) throw std::invalid_argument("eager engine: null group prompt");
          if (pending_.at(req) >= 0 || prefills_.at(req))
            throw std::logic_error("eager engine: prefill on an open request");
          if (std::find(reqs.begin(), reqs.begin() + i, reqs[i]) != reqs.begin() + i)
            throw std::invalid_argument("eager engine: duplicate group request");
        }
        try {
          const auto outputs = model_->session_prefill_group(reqs, prompts);
          if (outputs.size() != reqs.size())
            throw std::runtime_error("eager engine: group prefill output count mismatch");
          std::vector<int32_t> firsts;
          firsts.reserve(reqs.size());
          for (size_t i = 0; i < reqs.size(); ++i)
            firsts.push_back(open_slot_finish(reqs[i], *prompts[i], outputs[i]));
          return firsts;
        } catch (...) {
          for (int req : reqs) close(req);
          throw;
        }
      }
    }
    return sched::SchedulerEngine::prefill_group(reqs, prompts);
  }
  bool supports_video() const override {
    if constexpr (requires { model_->supports_video(); }) return model_->supports_video();
    return false;
  }
  bool supports_images() const override {
    if constexpr (requires { model_->supports_images(); }) return model_->supports_images();
    return false;
  }
  ImageTokens image_token_ids() const override {
    if constexpr (requires { model_->image_tokens(); }) return model_->image_tokens();
    return {};
  }
  bool supports_image_prefix_cache() const override {
    return supports_images() && kImagePrefixCache<Model>;
  }
  int32_t prefill_images(int req, const std::vector<int64_t>& prompt,
                         const std::vector<ImageInput>& images) override {
    if constexpr (requires { model_->session_prefill_images(req, prompt, images); })
      return open_slot(req, prompt,
                       [&] { return model_->session_prefill_images(req, prompt, images); });
    return sched::SchedulerEngine::prefill_images(req, prompt, images);
  }

  int64_t prefill_chunk_alignment() const override {
    if constexpr (requires { Model::kResumablePrefill; })
      if constexpr (Model::kResumablePrefill) return model_->session_snapshot_align();
    return 0;
  }
  int64_t prefill_wave_rows() const override {
    if constexpr (requires { model_->prefill_wave_rows(); }) return model_->prefill_wave_rows();
    return 0;
  }
  int64_t prefill_chunk_limit() const override {
    return prefill_chunk_alignment() ? model_->max_tokens() : 0;
  }
  bool supports_image_chunked_prefill() const override {
    if constexpr (requires(int req, const std::vector<int64_t>& prompt,
                            const std::vector<ImageInput>* images) {
      model_->session_prefill_begin(req, prompt, int64_t{}, int64_t{}, prompt,
                                    nullptr, int64_t{}, images);
    }) return supports_images() && prefill_chunk_alignment() > 0;
    return false;
  }
  void begin_prefill(int req, const std::vector<int64_t>& prompt, int64_t reserve_tokens,
      int64_t chunk_tokens, const sched::SchedulerEngine::PrefixPrefill& plan) override {
    if constexpr (requires { typename Model::PrefillCursor; }) {
      if (!prefill_chunk_alignment()) throw std::logic_error("eager engine: prefill cannot yield");
      auto& task = prefills_.at(static_cast<size_t>(req));
      if (task || pending_.at(static_cast<size_t>(req)) >= 0)
        throw std::logic_error("eager engine: prefill on an open request");
      try {
        task = PrefillTask<Model>::begin(*model_, arena_, req, prompt, reserve_tokens, chunk_tokens, plan,
            [this, req](const auto& ids, const auto& out) { return open_slot_finish(req, ids, out); });
      } catch (...) {
        close(req);
        throw;
      }
    } else {
      throw std::logic_error("eager engine: prefill cannot yield");
    }
  }
  sched::SchedulerEngine::PrefillProgress advance_prefill(int req, int64_t budget = 0) override {
    auto& task = prefills_.at(static_cast<size_t>(req));
    if (!task) throw std::logic_error("eager engine: no pending prefill");
    try {
      auto progress = task->advance(budget);
      if (progress.first_token >= 0) task.reset();
      return progress;
    } catch (...) {
      task->commit(arena_);
      close(req);
      throw;
    }
  }
  bool supports_mixed_prefill() const override {
    return MixedPrefillModel<Model> && prefill_chunk_alignment() > 0;
  }
  bool prefill_budget_per_reader() const override { return !MixedPrefillModel<Model>; }
  bool mixed_step_can_hop() const override {
    if constexpr (requires { model_->dflash2_enabled(); }) return model_->dflash2_enabled();
    return false;
  }
  bool can_mix_prefill(int req, const std::vector<int>& decoders) const override {
    return can_mix_prefill_group({req}, decoders);
  }
  bool can_mix_prefill_group(const std::vector<int>& readers, const std::vector<int>& decoders) const override {
    if constexpr (MixedPrefillModel<Model>) {
      if (readers.empty() || decoders.empty()) return false;
      std::vector<int> seen;
      for (const int req : readers) {
        if (req < 0 || req >= slots_ || !prefills_[req] || !prefills_[req]->images.empty() ||
            std::find(seen.begin(), seen.end(), req) != seen.end()) return false;
        seen.push_back(req);
      }
      int rows = 1;
      if constexpr (requires { model_->dflash2_enabled(); })
        if (model_->dflash2_enabled()) rows = model_->dflash2_drafts() + 1;
      for (const int req : decoders) {
        if (req < 0 || req >= slots_ || pending_[req] < 0 ||
            std::find(seen.begin(), seen.end(), req) != seen.end() ||
            model_->session_position(req) + rows > model_->max_context()) return false;
        seen.push_back(req);
      }
      if constexpr (requires { model_->max_mixed_prefill_readers(0); })
        if (readers.size() > static_cast<size_t>(model_->max_mixed_prefill_readers(rows * decoders.size()))) return false;
      return rows * decoders.size() <= static_cast<size_t>(model_->max_decode_rows()) &&
             rows * decoders.size() + readers.size() * prefill_chunk_alignment() <=
                 static_cast<size_t>(model_->max_tokens());
    }
    return false;
  }
  sched::SchedulerEngine::MixedProgress advance_prefill_and_step(
      int req, int64_t budget, const std::vector<int>& decoders) override {
    auto result = advance_prefill_group_and_step({req}, {budget}, decoders);
    return {result.prefills.front(), std::move(result.decoded)};
  }
  sched::SchedulerEngine::MixedGroupProgress advance_prefill_group_and_step(
      const std::vector<int>& readers, const std::vector<int64_t>& budgets,
      const std::vector<int>& decoders) override {
    if constexpr (MixedPrefillModel<Model>) {
      if (readers.size() != budgets.size() || !can_mix_prefill_group(readers, decoders))
        throw std::invalid_argument("eager engine: unsupported mixed walk");
      std::vector<typename Model::PrefillCursor*> cursors;
      std::vector<int64_t> starts;
      for (const int req : readers) {
        cursors.push_back(static_cast<typename Model::PrefillCursor*>(prefills_[req]->cursor.get()));
        starts.push_back(cursors.back()->next);
      }
      try {
        std::vector<std::vector<int64_t>> feeds(decoders.size());
        std::vector<char> speculative(decoders.size(), false);
        std::vector<int> offsets(decoders.size());
        int row = 0;
        for (size_t i = 0; i < decoders.size(); ++i) {
          if constexpr (requires { model_->dflash2_enabled(); }) {
            if (model_->dflash2_enabled()) feeds[i] = dflash_fed(decoders[i]);
            speculative[i] = !feeds[i].empty();
          }
          if (feeds[i].empty()) feeds[i].push_back(pending_[decoders[i]]);
          offsets[i] = row;
          row += static_cast<int>(feeds[i].size());
        }
        if constexpr (requires { model_->session_advance_draft(0, feeds.front()); }) {
          if (mtp_depth_ > 0) {
            for (size_t i = 0; i < decoders.size(); ++i) {
              const int req = decoders[i];
              // A newly prefilled slot still needs its pending token to append
              // the final prompt hidden row. A redrafted slot already appended
              // it. A mixed tick consumes that pending token in the target.
              if (model_->session_draft_position(req) + 1 == model_->session_position(req))
                model_->session_advance_draft(req, feeds[i]);
              mtp_drafts_[req].clear();
              state_[req].confirmed_copy = false;
            }
          }
        }
        const auto outputs = model_->session_prefill_verify_group(cursors, budgets, decoders, feeds);
        sched::SchedulerEngine::MixedGroupProgress result;
        result.decoded = finish_verifications(decoders, feeds, outputs, offsets, speculative, [] {});
        for (size_t i = 0; i < readers.size(); ++i)
          result.prefills.push_back(prefills_[readers[i]]->after(starts[i], cursors[i]->next == cursors[i]->end));
        for (size_t i = 0; i < readers.size(); ++i)
          if (result.prefills[i].first_token >= 0) prefills_[readers[i]].reset();
        return result;
      } catch (...) {
        for (const int req : readers) { prefills_[req]->commit(arena_); close(req); }
        throw;
      }
    }
    throw std::logic_error("eager engine: this executor has no mixed walk");
  }

  bool prefill_group_advance() const override {
    if constexpr (requires { Model::kPrefillGroupAdvance; })
      if constexpr (Model::kPrefillGroupAdvance) return prefill_chunk_alignment() > 0;
    return false;
  }
  std::vector<sched::SchedulerEngine::PrefillProgress> advance_prefill_group(
      const std::vector<int>& reqs, const std::vector<int64_t>& budgets) override {
    if (reqs.size() != budgets.size()) throw std::invalid_argument("prefill: one budget per request");
    if constexpr (requires { Model::kPrefillGroupAdvance; }) {
      if constexpr (Model::kPrefillGroupAdvance) {
        if (reqs.size() > 1) {
          std::vector<typename Model::PrefillCursor*> cursors;
          std::vector<int64_t> starts;
          for (const int req : reqs) {
            auto& task = prefills_.at(static_cast<size_t>(req));
            if (!task) throw std::logic_error("eager engine: no pending prefill");
            cursors.push_back(static_cast<typename Model::PrefillCursor*>(task->cursor.get()));
            starts.push_back(cursors.back()->next);
          }
          try {
            const auto done = model_->session_prefill_advance_group(cursors, budgets);
            std::vector<sched::SchedulerEngine::PrefillProgress> out;
            for (size_t i = 0; i < reqs.size(); ++i)
              out.push_back(prefills_[reqs[i]]->after(starts[i], done[i]));
            for (size_t i = 0; i < reqs.size(); ++i)
              if (out[i].first_token >= 0) prefills_[reqs[i]].reset();
            return out;
          } catch (...) {
            for (const int req : reqs) { prefills_[req]->commit(arena_); close(req); }
            throw;
          }
        }
      }
    }
    return SchedulerEngine::advance_prefill_group(reqs, budgets);
  }

  // ---- prefix cache (M7) --------------------------------------------------
  sched::SchedulerEngine::PrefixInfo prefix_info() const override {
    sched::SchedulerEngine::PrefixInfo info;
    info.arena_slots = arena_.slots();
    info.align = model_->session_snapshot_align();
    if constexpr (kEagerMtp)
      if (mtp_depth_) info.max_hop_distance = max_tokens_per_step() - 1;
    info.block_tokens = model_->kv_block_tokens();
    info.chunk_tokens = Model::prefill_chunk_tokens();
    if constexpr (requires { model_->mtp_enabled(); })
      info.prefill_lookahead = model_->mtp_enabled();
    // The DFlash2 planes at position p are functions of token p too.
    if constexpr (requires { model_->dflash2_enabled(); })
      info.prefill_lookahead = info.prefill_lookahead || model_->dflash2_enabled();
    if constexpr (requires { model_->prefill_bounded(); })
      info.body_snapshots = !model_->prefill_bounded();
    if constexpr (requires { model_->attaches_within_snapshot(); })
      info.attach_within = model_->attaches_within_snapshot() && info.block_tokens > 0;
    return info;
  }
  int32_t prefill_cached(int req, const std::vector<int64_t>& prompt,
                         sched::SchedulerEngine::PrefixPrefill* plan) override {
    if (plan == nullptr || plan->boundaries == nullptr)
      throw std::invalid_argument("generation engine: prefill_cached without a plan");
    return open_slot(req, prompt, [&] {
      typename Model::SnapshotRequest snap, body_snap, head_snap;
      typename Model::SnapshotRequest* snap_ptr = nullptr;
      if (plan->snap_slot >= 0) {
        snap = arena_.request(plan->snap_slot, plan->snap_position);
        snap_ptr = &snap;
      }
      if (plan->body_snap_slot >= 0) {
        body_snap = arena_.request(plan->body_snap_slot, plan->body_snap_position);
        body_snap.next = snap_ptr;
        snap_ptr = &body_snap;
      }
      if (plan->head_snap_slot >= 0) {
        head_snap = arena_.request(plan->head_snap_slot, plan->head_snap_position);
        head_snap.next = snap_ptr;
        snap_ptr = &head_snap;
      }
      const auto commit = [&] {
        if (plan->snap_slot >= 0) {
          arena_.commit(plan->snap_slot, snap);
          plan->snap_taken = snap.taken;
        }
        if (plan->body_snap_slot >= 0) {
          arena_.commit(plan->body_snap_slot, body_snap);
          plan->body_snap_taken = body_snap.taken;
        }
        if (plan->head_snap_slot >= 0) {
          arena_.commit(plan->head_snap_slot, head_snap);
          plan->head_snap_taken = head_snap.taken;
        }
      };
      typename Model::Outputs out;
      try {
        if (plan->attach_slot >= 0) {
          arena_.attach(req, plan->attach_slot, plan->attach_position);
          try {
            const std::vector<int64_t> suffix(prompt.begin() + plan->attach_position, prompt.end());
            out = cached_model_prefill(model_, req, suffix, *plan->boundaries, snap_ptr,
                                       plan->images, true);
          } catch (...) {
            model_->session_close(req);  // the attach opened it
            throw;
          }
        } else {
          out = cached_model_prefill(model_, req, prompt, *plan->boundaries, snap_ptr, plan->images,
                                     false);
        }
      } catch (...) {
        commit();  // a completed earlier snapshot still owns its pinned blocks
        throw;
      }
      commit();
      return out;
    });
  }
  bool prefix_snapshot_ready(int req) const override {
    if constexpr (requires { model_->mtp_enabled(); model_->session_position(req);
                             model_->session_draft_position(req); }) {
      if (model_->mtp_enabled()) {
        const auto pos = model_->session_position(req);
        const auto draft = model_->session_draft_position(req);
        return draft == pos || draft == pos - 1;
      }
    }
    return true;
  }
  void prefix_arm_hop(int req, int slot, int64_t position) override {
    state_.at(req).hop = {PrefixHopStatus::kNone, slot, position};
  }
  PrefixHopResult take_prefix_hop_result(int req) override {
    return std::exchange(state_.at(req).hop, PrefixHopResult{});
  }
  void prefix_snapshot(int req, int slot, int64_t position) override {
    arena_.snapshot(req, slot, position);
  }
  void prefix_release(int slot) override { arena_.release(slot); }
  int64_t prefix_position(int slot) const override {
    return arena_.filled(slot) ? arena_.position(slot) : -1;
  }
  sched::SchedulerEngine::PrefixEngineStats prefix_engine_stats() const override {
    sched::SchedulerEngine::PrefixEngineStats st;
    st.snapshots = arena_.snapshots();
    st.snapshot_ms = arena_.snapshot_ms();
    st.attaches = arena_.attaches();
    st.attach_ms = arena_.attach_ms();
    st.snapshot_bytes = static_cast<int64_t>(arena_.bytes());
    return st;
  }

  // ---- the NVMe cold tier (issue #26) --------------------------------------
  void disk_enable(const sched::SchedulerEngine::DiskEnable& enable) override {
    if (tier_) throw std::logic_error("generation engine: the cold tier is already open");
    if (arena_.slots() <= 0) throw std::invalid_argument("generation engine: the cold tier needs a prefix arena");
    tier_ = std::make_unique<NvmeTier<Model>>(model_, &arena_, enable, this->prefix_token_store());
  }
  sched::SchedulerEngine::DiskInfo disk_info() const override {
    return tier_ ? tier_->info() : sched::SchedulerEngine::DiskInfo{};
  }
  sched::SchedulerEngine::DiskBlocks disk_entry_blocks(int slot) const override {
    if (!tier_) throw std::logic_error("generation engine: no cold tier");
    return tier_->entry_blocks(slot);
  }
  void disk_spill_begin(const sched::SchedulerEngine::DiskSpill& spill) override {
    if (!tier_) throw std::logic_error("generation engine: no cold tier");
    tier_->spill_begin(spill);
  }
  sched::SchedulerEngine::DiskBlocks disk_restore_begin(const sched::SchedulerEngine::DiskRestore& restore) override {
    if (!tier_) throw std::logic_error("generation engine: no cold tier");
    return tier_->restore_begin(restore);
  }
  void disk_pump() override {
    if (tier_) tier_->pump();
  }
  std::vector<sched::SchedulerEngine::DiskCompletion> disk_poll() override {
    return tier_ ? tier_->poll() : std::vector<sched::SchedulerEngine::DiskCompletion>{};
  }
  sched::SchedulerEngine::DiskEngineStats disk_engine_stats() const override {
    return tier_ ? tier_->stats() : sched::SchedulerEngine::DiskEngineStats{};
  }
  std::optional<sched::DiskCache::Adopted> disk_restore_index(sched::DiskCache& disk) override {
    return tier_ ? tier_->restore_index(disk) : std::nullopt;
  }
  void disk_persist_index(std::vector<uint8_t> bytes, std::vector<uint64_t> digests,
                          std::optional<sched::PrefixTokenCheckpoint> ids) override {
    if (tier_) tier_->persist_index(std::move(bytes), std::move(digests), std::move(ids));
  }
  uint64_t disk_pages_digest(const std::vector<int64_t>& pages, uint64_t position) const override {
    return tier_ ? tier_->pages_digest(pages, position) : 0;
  }
  std::string disk_candidate_digest() const override { return tier_ ? tier_->candidate_digest() : "0"; }
  std::span<const std::string> disk_candidate_keys() const override {
    return tier_ ? std::span<const std::string>(tier_->candidate_keys()) : std::span<const std::string>{};
  }
  void disk_select_candidate(const std::vector<size_t>& ordered) override {
    if (!tier_) throw std::logic_error("engine has no persistent prefix candidate");
    tier_->select_candidate(ordered);
  }
  void disk_adopt(bool keep) override {
    if (tier_) tier_->adopt(keep);
  }
  bool supports_parking() const override {
    if constexpr (requires { Model::kLiveKvParking; }) return Model::kLiveKvParking && tier_ != nullptr;
    return false;
  }
  void transfer_live_blocks(uint64_t op, int req, const std::vector<int64_t>& pages, bool restore) override {
    if constexpr (requires { Model::kLiveKvParking; }) {
      auto& pool = model_->pool();
      if (static_cast<int64_t>(pages.size()) != pool.block_count_for_tokens(model_->session_position(req)) ||
          static_cast<int64_t>(pages.size()) > pool.request_blocks(req))
        throw std::logic_error("live KV transfer does not cover committed position");
      tier_->transfer_live_blocks(op, pool.request_table_row(req), pages, restore);
    } else SchedulerEngine::transfer_live_blocks(op, req, pages, restore);
  }
  void release_live_blocks(int req) override {
    if constexpr (requires { Model::kLiveKvParking; }) model_->pool().release_request_blocks(req, model_->stream());
    else SchedulerEngine::release_live_blocks(req);
  }
  void reserve(int req, int64_t tokens) override {
    model_->session_reserve_blocks(req, tokens);
  }
  std::vector<int32_t> step(int req) override {
    if constexpr (kEagerMtp)
      if (mtp_depth_) return mtp_step_batch({req}).front();
    int64_t& pending = pending_.at(static_cast<size_t>(req));
    if (pending < 0)
      throw std::logic_error("generation step on a slot without a pending "
                             "token");
    SlotState& s = state_.at(static_cast<size_t>(req));
    if constexpr (requires { model_->dflash2_enabled(); }) {
      if (model_->dflash2_enabled()) {
        // Keep a live speculation only while the slot stays plain greedy and
        // one full block of verify rows fits the context; anything else
        // runs the exact plain step (and retries later).
        const std::vector<int64_t> fed = dflash_fed(req);
        if (!fed.empty()) {
          auto& sp = spec_.at(static_cast<size_t>(req));
          const int T = static_cast<int>(fed.size());
          const auto out = model_->session_verify(req, fed);
          const std::vector<int32_t> winners = dflash_winners(s, out, fed, T);
          const std::vector<int32_t> committed = sp->commit(fed, winners, 0);
          pending = sp->next();
          // The tokens decided this step: the accepted drafts (committed[0]
          // is the pending token, emitted when it was decided) and the
          // verify's next token, which becomes the pending one — the plain
          // step's contract (it returns the token it decided).
          std::vector<int32_t> fresh(committed.begin() + 1, committed.end());
          fresh.push_back(static_cast<int32_t>(pending));
          for (int32_t t : fresh) s.context.push_back(t);
          return fresh;
        }
      }
    }
    const int32_t next = decide(s, model_->session_step(req, pending));
    s.context.push_back(next);
    pending = next;
    return {next};
  }
  // The batched speculative pass (plan §7's concurrency gate): every
  // arriving slot's verify rows ride ONE physical target pass (slot-major,
  // <= max_decode_rows() rows). Drafts stay per-slot — the block is a few
  // % of the target's step. Per-slot decisions, rollbacks, publishes and
  // the eligibility rule are exactly the scalar step()'s; a single-slot
  // batch takes the scalar path, so a C1 transcript keeps the scalar
  // kernel sequence bit-for-bit.
  std::vector<std::vector<int32_t>> step_batch(const std::vector<int>& reqs) override {
    if constexpr (kEagerMtp)
      if (mtp_depth_) return mtp_step_batch(reqs);
    if constexpr (requires { model_->eager_plain_decode_batch_capacity(); }) {
      const int capacity = std::min(slots_, model_->eager_plain_decode_batch_capacity());
      if (reqs.size() > 1 && capacity > 1) {
        if (reqs.size() > static_cast<size_t>(capacity))
          throw std::invalid_argument("eager engine: plain decode batch exceeds capacity");
        std::vector<std::vector<int64_t>> feeds;
        std::vector<int> seen;
        for (const int req : reqs) {
          if (req < 0 || req >= slots_ ||
              std::find(seen.begin(), seen.end(), req) != seen.end())
            throw std::invalid_argument("eager engine: invalid or duplicate plain decode slot");
          if (pending_[req] < 0)
            throw std::logic_error("eager engine: plain decode slot has no pending token");
          seen.push_back(req);
          feeds.push_back({pending_[req]});
        }
        std::vector<int> offsets;
        const auto outputs = model_->session_verify_batch(reqs, feeds, &offsets);
        return finish_verifications(reqs, feeds, outputs, offsets,
                                    std::vector<char>(reqs.size(), false), [] {});
      }
    }
    if constexpr (requires { model_->dflash2_enabled(); }) {
      if (!model_->dflash2_enabled() || reqs.size() < 2)
        return SchedulerEngine::step_batch(reqs);
      const bool ph = dflash_phases();
      const auto ns_now = [] {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                    .count();
      };
      const long long ph0 = ph ? ns_now() : 0;
      std::vector<std::vector<int64_t>> feds(reqs.size());
      std::vector<char> is_spec(reqs.size(), 0);
      for (size_t i = 0; i < reqs.size(); ++i) {
        if (pending_.at(static_cast<size_t>(reqs[i])) < 0)
          throw std::logic_error("generation step on a slot without a pending "
                                 "token");
        feds[i] = dflash_fed(reqs[i]);
        if (!feds[i].empty()) {
          is_spec[i] = 1;
        } else {
          // Ineligible slot: feeds its pending token, decided through the
          // sampler closure like the scalar plain step.
          feds[i].push_back(pending_.at(static_cast<size_t>(reqs[i])));
        }
      }
      const long long ph1 = ph ? ns_now() : 0;
      std::vector<int> offs;
      // The verify: multi-slot batches replay the captured static verify
      // (engine.dflash_verify_graph, the measured best: ~5–8 % over the
      // eager batch at short context, a tie at 8K); a lone slot is the
      // scalar path (the 2-slot gate above), so a C1 transcript keeps the
      // scalar kernel sequence. Drafts, judge, rollback and redrafts are
      // unchanged around it; a capture breakage falls back to the eager
      // batch inside the model call.
      auto outs = [&] {
        // Families without the captured static verify (no re-hosted block
        // graph) take the eager batch; the graph call only instantiates
        // where the model has session_verify_batch_graph (QwenModel has no
        // such member, so its block drafts stay on the eager batch).
        if constexpr (requires { model_->session_verify_batch_graph(reqs, feds, &offs); }) {
          const bool want_graph =
              model_->dflash_verify_graph() && model_->dflash_graph_verify_available();
          return want_graph ? model_->session_verify_batch_graph(reqs, feds, &offs)
                            : model_->session_verify_batch(reqs, feds, &offs);
        } else {
          return model_->session_verify_batch(reqs, feds, &offs);
        }
      }();
      const long long ph2 = ph ? ns_now() : 0;
      long long ph3 = 0;
      auto out = finish_verifications(reqs, feds, outs, offs, is_spec, [&] { ph3 = ph ? ns_now() : 0; });
      if (ph) {
        const long long ph4 = ns_now();
        PhaseAcc& a = dfph_acc();
        a.fed_ns += ph1 - ph0;
        a.verify_ns += ph2 - ph1;
        a.commit_ns += ph3 - ph2;
        a.draft_ns += ph4 - ph3;
        a.total_ns += ph4 - ph0;
        ++a.steps;
        if (a.steps % 25 == 0) {
          const int n = a.steps;
          DGPP_LOG_INFO("dflash phases ({} steps): fed {:.1f} us, verify {:.2f} ms, "
                        "commit {:.1f} us, draft {:.2f} ms, total {:.2f} ms/pass; "
                        "slots this step {}",
                        n, a.fed_ns * 1e-3 / n, a.verify_ns * 1e-6 / n,
                        a.commit_ns * 1e-3 / n, a.draft_ns * 1e-6 / n,
                        a.total_ns * 1e-6 / n, static_cast<int>(reqs.size()));
        }
      }
      return out;
    } else {
      return SchedulerEngine::step_batch(reqs);
    }
  }
  // One physical pass advances every arriving spec slot; the row budget
  // (max_decode_rows verify rows, a full block per spec slot) bounds it.
  int decode_batch_capacity() const override {
    if constexpr (kEagerMtp) {
      // A batch must fit both the bidirectional draft block and the target
      // with its neural proposals. History tails can use any remaining rows.
      if (mtp_depth_) {
        const int rows = std::max(mtp_depth_ + 1, model_->confidence_rows());
        return std::min(slots_, model_->max_decode_rows() / rows);
      }
    }
    if constexpr (requires { model_->eager_plain_decode_batch_capacity(); })
      if (model_->eager_plain_decode_batch_capacity() > 1)
        return std::min(slots_, model_->eager_plain_decode_batch_capacity());
    if constexpr (requires { model_->dflash2_enabled(); model_->max_decode_rows(); })
      if (model_->dflash2_enabled()) {
        const int cap = model_->max_decode_rows() / kSpecRows;
        return cap < 1 ? 1 : (cap > slots_ ? slots_ : cap);
      }
    return 1;
  }
  // A spec step writes up to a full block of positions (the scheduler's
  // reservation window grows accordingly); plain engines keep 1.
  int max_tokens_per_step() const override {
    if (mtp_depth_) return mtp_depth_ + lookup_tail_ + 1;
    if constexpr (requires { model_->dflash2_enabled(); })
      if (model_->dflash2_enabled()) return kSpecRows;
    return 1;
  }
  // The logit bias (OpenAI's logit_bias, 2026-09-06): a dense row per slot
  // over [0, this rank's slice end) — the sampler closure adds it after the
  // penalties; a biased slot decides through the closure whatever its
  // temperature (the biased argmax at 0). An id past this rank's slice is
  // another rank's to apply.
  bool supports_logit_bias() const override { return sample_ != nullptr; }
  void configure_logit_bias(int req,
                            const std::vector<sched::LogitBias>& bias) override {
    SlotState& s = state_.at(static_cast<size_t>(req));
    s.bias.clear();
    if (bias.empty()) return;
    if (!sample_)
      throw std::logic_error(
          "gen engine: no sampler — this engine cannot bias the pick");
    const size_t cover = static_cast<size_t>(model_->lm_vocab_begin()) +
                         static_cast<size_t>(model_->lm_vocab_count());
    s.bias.assign(cover, 0.0f);
    for (const sched::LogitBias& b : bias) {
      if (b.token < 0)
        throw std::invalid_argument("gen engine: logit_bias token below 0");
      if (static_cast<size_t>(b.token) < cover)
        s.bias[static_cast<size_t>(b.token)] = b.bias;
    }
  }
  void close(int req) override {
    if (trace_batch_draft_confidence())
      DGPP_LOG_INFO("draft confidence close: slot={}", req);
    state_.at(req).report_lookup_trials();
    state_.at(req).hop = {};
    mtp_drafts_.at(static_cast<size_t>(req)).clear();
    mtp_slot_attempts_.at(static_cast<size_t>(req)) = {};
    mtp_slot_accepts_.at(static_cast<size_t>(req)) = {};
    prefills_.at(static_cast<size_t>(req)).reset();
    pending_.at(static_cast<size_t>(req)) = -1;
    if constexpr (requires { model_->dflash2_enabled(); }) retire_spec(spec_.at(static_cast<size_t>(req)));
    // A reopened slot is greedy until the scheduler arms it again.
    state_.at(static_cast<size_t>(req)) = SlotState{};
    model_->session_close(req);
  }

  // The slot's RNG state (seed, counter) — the journal/audit view of how
  // many draws the request has consumed.
  const sample::Rng& rng(int req) const {
    return state_.at(static_cast<size_t>(req)).rng;
  }

 private:
  // An allowed unmasked maximum is already the exact masked maximum.
  // Most prose rows take this path; constrained tool syntax scans a mask
  // only when the local winner is forbidden. The row collective is shared
  // with the other verify/draft rows, without a per-token collective.
  sample::Candidate mtp_row_max(const DecodeOutputs& out, int row,
                                const text::GrammarState* grammar, int batch_offset = 0) const {
    const bool compact = !out.local_candidates.empty();
    const float* logits = compact ? nullptr : out.logits.data() + static_cast<size_t>(row) * out.lm_vocab_count;
    const auto best = compact ? out.local_candidates.at(row)
        : sample::local_max(logits, out.lm_vocab_count, out.lm_vocab_begin);
    if (!grammar || grammar->allows(best.id)) return best;
    text::TokenMask mask;
    grammar->mask(&mask);
    std::vector<float> downloaded;
    if (compact) {
      if constexpr (requires { model_->verification_sparse_max(row, mask.words.data(), mask.vocab, mask.allowed); }) {
        if (auto winner = model_->verification_sparse_max(batch_offset + row, mask.words.data(), mask.vocab, mask.allowed))
          return *winner;
      }
      if constexpr (requires { model_->verification_logits_row(row); }) {
        downloaded = model_->verification_logits_row(batch_offset + row);
        logits = downloaded.data();
      } else throw std::logic_error("compact verification requires grammar row fallback");
    }
    return sample::local_masked_max(logits, out.lm_vocab_count, out.lm_vocab_begin,
                                    mask.constrained() ? mask.words.data() : nullptr, mask.vocab);
  }

  static bool trace_batch_draft_confidence() {
    static const bool enabled = [] {
      const char* value = std::getenv("DGPP_EAGER_DRAFT_CONFIDENCE_TRACE");
      return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
  }

  // All target rows share one forward and one distributed row pick. Restore
  // every request's target state before any draft can reuse model scratch.
  std::vector<std::vector<int32_t>> mtp_step_batch(const std::vector<int>& reqs) {
    if constexpr (kEagerMtp) {
      if (reqs.empty() || reqs.size() > static_cast<size_t>(decode_batch_capacity()))
        throw std::invalid_argument("eager MTP: invalid batch size");
      for (size_t i = 0; i < reqs.size(); ++i) {
        const size_t req = static_cast<size_t>(reqs[i]);
        if (req >= pending_.size() || pending_[req] < 0 ||
            std::find(reqs.begin(), reqs.begin() + i, reqs[i]) != reqs.begin() + i)
          throw std::invalid_argument("eager MTP: invalid, duplicate or unopened request");
      }
      static const bool timing = [] {
        const char* value = std::getenv("DGPP_EAGER_MTP_TIMING");
        return value && value[0] == '1';
      }();
      using Clock = std::chrono::steady_clock;
      const auto stamp = [] { return timing ? Clock::now() : Clock::time_point{}; };
      const auto begin = stamp();
      std::vector<std::vector<int64_t>> feeds, draft_rows;
      std::vector<int> draft_reqs;
      std::vector<bool> eligible;
      for (int req : reqs) {
        auto& s = state_[req];
        const int reasons = (s.report_logprobs ? 2 : 0) | (!s.bias.empty() ? 4 : 0) |
            (s.params.repetition_penalty != 1 ? 8 : 0) |
            (s.params.frequency_penalty != 0 ? 16 : 0) |
            (s.params.presence_penalty != 0 ? 32 : 0) |
            (model_->session_position(req) + mtp_depth_ + 1 > model_->max_context() ? 64 : 0);
        eligible.push_back(reasons == 0);
        if (s.mtp_eligibility_reasons != reasons) {
          std::string why;
          for (const auto& [bit, name] : {std::pair{2, "logprobs"},
               {4, "logit_bias"}, {8, "repetition_penalty"}, {16, "frequency_penalty"},
               {32, "presence_penalty"}, {64, "context_limit"}})
            if (reasons & bit) { if (!why.empty()) why += ','; why += name; }
          DGPP_LOG_INFO("eager-mtp-eligibility: slot={} eligible={} reason={} depth={} temperature={} grammar={}",
              req, reasons == 0, why.empty() ? "eligible" : why, mtp_depth_, s.params.temperature,
              s.grammar != nullptr);
          s.mtp_eligibility_reasons = reasons;
        }
        if (eligible.back() && mtp_drafts_[req].empty()) {
          draft_reqs.push_back(req); draft_rows.push_back({pending_[req]});
        }
      }
      mtp_redraft_batch(draft_reqs, draft_rows);
      const size_t max_drafts = static_cast<size_t>(model_->max_decode_rows()) / reqs.size() - 1;
      for (size_t i = 0; i < reqs.size(); ++i) {
        const int req = reqs[i];
        feeds.push_back({pending_[req]});
        if (!eligible[i]) continue;
        auto& drafts = mtp_drafts_[req];
        if (lookup_min_ && drafts.size() <= static_cast<size_t>(mtp_depth_)) {
          auto& slot = state_[req];
          const size_t lookup_width = adaptive_neural_depth_ && lookup_tail_ && reqs.size() == 1
                                          ? static_cast<size_t>(mtp_depth_ + lookup_tail_)
                                          : drafts.size() + lookup_tail_;
          const int width = static_cast<int>(std::min<int64_t>(
              copy_limit(req, static_cast<int>(lookup_width)), model_->max_context() - model_->session_position(req) - 1));
          auto copy = slot.lookup.propose(slot.context, width, lookup_min_, lookup_strong_);
          if (lookup_tail_) {
            const size_t prefix = drafts.size();
            lookup_extend(drafts, copy);
            if (drafts.size() == prefix)
              slot.try_alternate_tail(drafts, std::min(width, static_cast<int>(max_drafts)), lookup_strong_);
          } else if (!copy.drafts.empty())
            drafts = lookup_fuse(drafts, copy, lookup_strong_, lookup_agree_).drafts;
        }
        // Request membership can change between ticks. A copy or grammar
        // block prepared for a smaller batch can now exceed its row share.
        if (drafts.size() > max_drafts) drafts.resize(max_drafts);
        feeds.back().insert(feeds.back().end(), drafts.begin(), drafts.end());
      }
      std::vector<int64_t> trace_positions;
      if (trace_batch_draft_confidence())
        for (const int req : reqs) trace_positions.push_back(model_->session_position(req));
      const auto verify_begin = stamp();
      std::vector<int> offsets;
      std::vector<typename Model::Outputs> outputs;
      // The sampler needs probabilities across the rank's vocabulary. A
      // tile's argmax is sufficient only when every slot is greedy.
      const bool need_logits = std::any_of(reqs.begin(), reqs.end(),
          [&](int req) { return state_[req].params.temperature > 0; });
      if (reqs.size() == 1) {
        offsets.push_back(0);
        if constexpr (requires { model_->session_verify_candidates(reqs[0], feeds[0], need_logits); }) {
          if (eligible[0] && feeds[0].size() > 1)
            outputs.push_back(model_->session_verify_candidates(reqs[0], feeds[0], need_logits));
          else outputs.push_back(model_->session_verify(reqs[0], feeds[0]));
        } else outputs.push_back(model_->session_verify(reqs[0], feeds[0]));
      } else if constexpr (requires { model_->session_verify_batch_candidates(reqs, feeds, &offsets); }) {
        outputs = need_logits ? model_->session_verify_batch(reqs, feeds, &offsets)
                              : model_->session_verify_batch_candidates(reqs, feeds, &offsets);
      } else outputs = model_->session_verify_batch(reqs, feeds, &offsets);
      const auto verify_end = stamp();
      std::vector<sample::Candidate> local;
      for (size_t i = 0; i < reqs.size(); ++i)
        if (feeds[i].size() > 1 && state_[reqs[i]].params.temperature == 0) {
          if (state_[reqs[i]].grammar) {
            // Only the copy follows proposals. A forbidden proposal kills
            // that copy; the judge rejects it before any later row stands.
            auto after = *state_[reqs[i]].grammar;
            for (size_t r = 0; r < feeds[i].size(); ++r) {
              local.push_back(mtp_row_max(outputs[i], static_cast<int>(r), &after, offsets[i]));
              if (r + 1 < feeds[i].size()) after.advance(feeds[i][r + 1]);
            }
          } else {
            const auto rows = local_row_maxes(outputs[i], static_cast<int>(feeds[i].size()));
            local.insert(local.end(), rows.begin(), rows.end());
          }
        }
      const auto winners = local.empty() ? std::vector<int32_t>{} : mtp_pick_rows_(local);
      if (winners.size() != local.size()) throw std::runtime_error("eager MTP: row picker count mismatch");
      const auto pick_end = stamp();
      Clock::duration additional_pick_time{};
      std::vector<SpecVerdict> verdicts(reqs.size());
      size_t at = 0;
      for (size_t i = 0; i < reqs.size(); ++i) {
        auto& slot = state_[reqs[i]];
        if (feeds[i].size() > 1 && slot.params.temperature > 0) {
          const auto started = stamp();
          verdicts[i] = judge_sampled_rows(outputs[i], feeds[i], [&](const DecodeOutputs& row) {
            return decide(slot, row);
          });
          additional_pick_time += stamp() - started;
        } else if (feeds[i].size() > 1) {
          std::vector<int32_t> rows(winners.begin() + at, winners.begin() + at + feeds[i].size());
          verdicts[i] = judge_verify(feeds[i], rows);
          at += feeds[i].size();
        } else verdicts[i].accepted = 1;
        if (!trace_positions.empty())
          DGPP_LOG_INFO("draft confidence verdict: slot={} pos={} slots={} fed={} accepted={}",
                        reqs[i], trace_positions[i], reqs.size(), feeds[i].size() - 1, verdicts[i].accepted - 1);
        model_->session_rollback(reqs[i], verdicts[i].accepted, static_cast<int>(feeds[i].size()), offsets[i]);
      }
      std::vector<std::vector<int32_t>> fresh(reqs.size());
      for (size_t i = 0; i < reqs.size(); ++i) {
        const int req = reqs[i];
        auto& s = state_[req];
        // A long prefix accepted by the target supplies evidence for the next
        // history offer on this slot. A short or rejected run loses that credit.
        s.confirmed_copy = verdicts[i].accepted > 16;
        if (feeds[i].size() > 1) {
          const auto& v = verdicts[i];
          if (adaptive_neural_depth_ == 4 && reqs.size() == 1 && s.neural_offered &&
              feeds[i].size() == static_cast<size_t>(1 + s.neural_offered)) {
            // Only learn from complete neural offers. A copied or forced tail
            // changes the cost and acceptance of this round.
            s.recent_neural_tokens = s.recent_neural_tokens * (31.0 / 32) + v.accepted;
            const double cost = 1 + (s.neural_offered - 3) * kExtraVerifyRowCost;
            s.recent_neural_cost = s.recent_neural_cost * (31.0 / 32) + cost;
          } else if (adaptive_neural_depth_ < 3 && reqs.size() == 1 && s.neural_offered &&
                     feeds[i].size() > static_cast<size_t>(s.neural_offered)) {
            const bool useful = v.accepted - 1 >= (s.neural_offered == 3 ? 3 : 4);
            s.depth_credit = std::clamp(s.depth_credit + (useful ? 1 : -2), 0, 4);
            if (adaptive_neural_depth_ == 2) {
              const int accepted = std::min(s.neural_offered, v.accepted - 1);
              s.neural_history[s.neural_cursor] = static_cast<uint8_t>(1 + accepted + (s.neural_offered == 5 ? 8 : 0));
              s.neural_cursor = (s.neural_cursor + 1) % s.neural_history.size();
            }
          }
          fresh[i].assign(v.committed.begin() + 1, v.committed.end());
          fresh[i].push_back(v.next);
          // Sampled positions already advanced the grammar in decide().
          if (s.grammar && s.params.temperature == 0)
            for (const auto token : fresh[i]) s.grammar->advance(token);
          for (size_t p = 0; p + 1 < feeds[i].size() && p < static_cast<size_t>(v.accepted); ++p) {
            ++spec_att_[p]; ++mtp_slot_attempts_[req][p];
            if (p + 1 < static_cast<size_t>(v.accepted)) { ++spec_acc_[p]; ++mtp_slot_accepts_[req][p]; }
          }
        } else {
          const auto started = stamp();
          fresh[i].push_back(decide(s, outputs[i]));
          additional_pick_time += stamp() - started;
        }
        pending_[req] = fresh[i].back();
        s.context.insert(s.context.end(), fresh[i].begin(), fresh[i].end());
      }
      for (int req : reqs) state_[req].neural_offered = 0;
      if (mtp_schedule_ && mtp_adapt_) {
        int committed = 0, rows = 0;
        for (size_t i = 0; i < reqs.size(); ++i) { committed += fresh[i].size(); rows += feeds[i].size(); }
        mtp_lambda_ = verify_lambda_update(mtp_lambda_, committed, rows, mtp_base_ms_, mtp_row_ms_, 1.0 / 64.0);
      }
      draft_reqs.clear(); draft_rows.clear();
      for (size_t i = 0; i < reqs.size(); ++i) {
        const int req = reqs[i];
        if (feeds[i].size() > 1 && model_->session_position(req) + mtp_depth_ + 1 <= model_->max_context()) {
          draft_reqs.push_back(req); draft_rows.emplace_back(fresh[i].begin(), fresh[i].end());
        } else mtp_drafts_[req].clear();
      }
      const auto redraft_begin = stamp();
      mtp_redraft_batch(draft_reqs, draft_rows);
      // The target's per-row rollback state survives the DSpark draft walk.
      // The accepted draft rows have now populated its attention rings too.
      for (size_t i = 0; i < reqs.size(); ++i) {
        const int req = reqs[i];
        auto& hop = state_[req].hop;
        if (hop.slot < 0) continue;
        hop.status = PrefixHopStatus::kNotTaken;
        const int64_t pos = model_->session_position(req);
        const int64_t after = pos - hop.position;
        const int accepted = verdicts[i].accepted;
        if (after <= 0 || after >= accepted || model_->session_draft_position(req) != pos) continue;
        // A chain that stages future hidden rows must not wrap around and
        // overwrite the target hidden row at hop.position - 1.
        if (after + mtp_depth_ - 1 >= model_->max_decode_rows()) continue;
        const int row = offsets[i] + accepted - 1 - static_cast<int>(after);
        const bool saved = arena_.snapshot_post_row0(req, hop.slot, hop.position, row, static_cast<int>(after));
        hop.status = saved ? PrefixHopStatus::kStored : PrefixHopStatus::kNoBlock;
      }
      const auto end = stamp();
      if (timing) {
        const auto ms = [](auto elapsed) { return std::chrono::duration<double, std::milli>(elapsed).count(); };
        size_t fed = 0, committed = 0;
        for (size_t q = 0; q < reqs.size(); ++q) { fed += feeds[q].size(); committed += fresh[q].size(); }
        DGPP_LOG_INFO("eager-mtp-cost: slots={} rows={} proposed={} committed={} accepted_predictions={} "
                      "draft_ms={:.3f} verify_ms={:.3f} pick_ms={:.3f} state_ms={:.3f} total_ms={:.3f}",
            reqs.size(), fed, fed - reqs.size(), committed, committed - reqs.size(),
            ms(verify_begin - begin) + ms(end - redraft_begin), ms(verify_end - verify_begin),
            ms(pick_end - verify_end + additional_pick_time),
            ms(redraft_begin - pick_end - additional_pick_time), ms(end - begin));
      }
      return fresh;
    }
    throw std::logic_error("eager MTP unavailable");
  }
  void mtp_redraft_batch(const std::vector<int>& reqs,
                         const std::vector<std::vector<int64_t>>& rows) {
    if constexpr (kEagerMtp) {
      if (reqs.empty()) return;
      if (reqs.size() == 1) { mtp_redraft(reqs[0], rows[0]); return; }
      const int block = model_->confidence_rows();
      std::vector<float> confidence(reqs.size() * static_cast<size_t>(block));
      std::vector<bool> active(reqs.size(), true);
      std::vector<std::unique_ptr<text::GrammarState>> grammars(reqs.size());
      for (size_t q = 0; q < reqs.size(); ++q)
        if (state_[reqs[q]].grammar)
          grammars[q] = std::make_unique<text::GrammarState>(*state_[reqs[q]].grammar);
      [[maybe_unused]] auto draft_output = [&] {
        if constexpr (requires { model_->draft_candidate_scope(static_cast<int>(reqs.size())); })
          return model_->draft_candidate_scope(static_cast<int>(reqs.size()));
        else return false;
      }();
      auto out = model_->session_draft_batch(reqs, rows);
      const float* mapped_confidence = nullptr;
      if constexpr (requires { model_->host_confidence(); })
        if (batched_draft_confidence_ && !mtp_schedule_) mapped_confidence = model_->host_confidence();
      std::vector<int> depth_vote(reqs.size(), -1);
      const int depth = batched_neural_depth_ ? batched_neural_depth_ : mtp_depth_;
      // At C4/C8 a target row costs roughly 3 ms and aggregate decode
      // delivers roughly 0.1 tokens/ms.
      constexpr float kBatchRowValue = 0.30f;
      static const bool soft_second = [] {
        const char* value = std::getenv("DGPP_DSV41_BATCH_SOFT_SECOND");
        return value && value[0] == '1' && value[1] == '\0';
      }();
      static const bool confidence_first = [] {
        const char* value = std::getenv("DGPP_DSV41_MARKOV_CONFIDENCE_FIRST");
        return value && value[0] == '1' && value[1] == '\0';
      }();
      static const bool early_stop = [] {
        const char* value = std::getenv("DGPP_DSV41_BATCH_DRAFT_EARLY_STOP");
        return value && value[0] == '1' && value[1] == '\0';
      }();
      for (int c = 0; c < depth; ++c) {
        // Keep the default threshold for deeper rows. The optional
        // second row needs the same cutoff at each of its three gates.
        const float row_value = c == 1 && soft_second ? 0.225f : kBatchRowValue;
        if (c > 0) {
          std::vector<int64_t> tokens(reqs.size(), -1);
          bool any = false;
          const bool optional = mapped_confidence && c == batched_draft_min_depth_ &&
                                (c == 1 || early_stop);
          bool stopped = false;
          for (size_t q = 0; q < reqs.size(); ++q) if (active[q]) {
            // The minimum depth kept this prefix even if its survival
            // missed the cutoff. An extension can only lower survival.
            if (optional && !grammars[q] &&
                scheduled_verify_depth(mapped_confidence + q * block, c, 1.0f, row_value) < c) {
              active[q] = false;
              stopped = true;
              if (early_stop) ++batch_draft_early_rows_;
              continue;
            }
            tokens[q] = mtp_drafts_[reqs[q]].back(); any = true;
          }
          if (!any) {
            if (early_stop && stopped) ++batch_draft_early_calls_;
            break;
          }
          if constexpr (requires { model_->session_draft_chain_batch(tokens, std::span<const float>{}); }) {
            if (confidence_first && mapped_confidence && c >= batched_draft_min_depth_ &&
                reqs.size() <= Model::draft_score_gate_capacity) {
              std::array<float, Model::draft_score_gate_capacity> rejected;
              rejected.fill(std::numeric_limits<float>::quiet_NaN());
              for (size_t q = 0; q < reqs.size(); ++q)
                if (active[q] && !grammars[q])
                  rejected[q] = conservative_rejected_logit(mapped_confidence + q * block, c, row_value);
              out = model_->session_draft_chain_batch(tokens, std::span(rejected).first(reqs.size()));
            } else
              out = model_->session_draft_chain_batch(tokens);
          } else
            out = model_->session_draft_chain_batch(tokens);
        }
        if (mtp_schedule_) {
          DGPP_CUDA_OK(cudaMemcpyAsync(confidence.data(), model_->device_confidence(),
              confidence.size() * sizeof(float), cudaMemcpyDeviceToHost, model_->stream()));
          DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
          for (size_t q = 0; q < reqs.size(); ++q)
            if (active[q] && c >= mtp_min_depth_ &&
                scheduled_verify_depth(confidence.data() + q * block, c + 1, mtp_row_ms_,
                    static_cast<float>(std::max<double>(mtp_lambda_floor_, mtp_lambda_))) < c + 1)
              active[q] = false;
        } else if (mapped_confidence && c >= batched_draft_min_depth_) {
          // The draft call has already synchronized the mapped logits.
          for (size_t q = 0; q < reqs.size(); ++q)
            if (active[q] && !grammars[q] &&
                scheduled_verify_depth(mapped_confidence + q * block, c + 1, 1.0f, row_value) < c + 1)
              active[q] = false;
        }
        std::vector<sample::Candidate> local;
        for (size_t q = 0; q < reqs.size(); ++q)
          if (active[q]) local.push_back(mtp_row_max(out, static_cast<int>(q), grammars[q].get()));
        if (c == 0) for (int req : reqs) mtp_drafts_[req].clear();
        if (local.empty()) break;
        // A tool-enabled request usually spends most of its time in free
        // reasoning. Decide whether to keep this optional proposal just as
        // for unmasked text. Fold the decision with the token picks so a
        // threshold tie on TP cannot give the ranks different feed shapes.
        if (mapped_confidence && c >= batched_draft_min_depth_) {
          for (size_t q = 0; q < reqs.size(); ++q) {
            depth_vote[q] = -1;
            if (!active[q] || state_[reqs[q]].params.temperature <= 0 ||
                !grammars[q] || !grammars[q]->drafting_free_text()) continue;
            const int kept = scheduled_verify_depth(mapped_confidence + q * block, c + 1, 1.0f, row_value);
            depth_vote[q] = static_cast<int>(local.size());
            local.push_back({int(kept == c + 1), 0.f});
          }
        }
        const auto picks = mtp_pick_rows_(local);
        if (picks.size() != local.size()) throw std::runtime_error("eager DSpark batch: picker count mismatch");
        size_t at = 0;
        for (size_t q = 0; q < reqs.size(); ++q) if (active[q]) {
          const auto token = picks[at++];
          if (depth_vote[q] >= 0) {
            auto& counts = sampled_tool_depth_[reqs.size()];
            ++counts.considered;
            if (!picks[depth_vote[q]]) {
              ++counts.dropped;
              active[q] = false;
              continue;
            }
          }
          mtp_drafts_[reqs[q]].push_back(token);
          if (trace_batch_draft_confidence() && mapped_confidence && !grammars[q])
            DGPP_LOG_INFO("draft confidence offer: slot={} pos={} index={} logit={:.9g}",
                          reqs[q], model_->session_position(reqs[q]), c + 1, mapped_confidence[q * block + c]);
          if (grammars[q]) grammars[q]->advance(token);
        }
      }
    }
  }
  int copy_limit(int req, int width) const {
    return confirm_long_copy_ && !state_[req].confirmed_copy ? std::min(width, 31) : width;
  }

  void mtp_redraft(int req, const std::vector<int64_t>& rows) {
    if constexpr (kEagerMtp) {
      auto& drafts = mtp_drafts_[req];
      auto& slot_state = state_[req];
      slot_state.neural_offered = 0;
      // Only neural drafts supply evidence for the next neural depth. A full
      // prompt-history or grammar proposal still uses the entire verify block.
      const bool adapt = adaptive_neural_depth_ && (!lookup_min_ || lookup_tail_ > 0);
      const bool use_confidence = adapt && adaptive_neural_depth_ >= 3;
      const bool wide = use_confidence || (adapt && (adaptive_neural_depth_ == 2 ?
          slot_state.wide_has_value() : slot_state.depth_credit >= 3));
      const int neural_depth = adapt && !wide ? 3 : mtp_depth_;
      if constexpr (requires { model_->session_advance_draft(req, rows); }) {
        const int width = copy_limit(req, mtp_depth_ + lookup_tail_);
        if (direct_history_proposals_ && lookup_tail_ && model_->max_context() - model_->session_position(req) > width) {
          auto& slot = state_[req];
          const int threshold = std::max(16, lookup_strong_);
          auto copy = slot.lookup.propose(slot.context, width, threshold, threshold);
          if (copy.drafts.size() == static_cast<size_t>(width)) {
            model_->session_advance_draft(req, rows);
            drafts = std::move(copy.drafts);
            return;
          }
        }
      }
      std::unique_ptr<text::GrammarState> grammar;
      if (state_[req].grammar) grammar = std::make_unique<text::GrammarState>(*state_[req].grammar);
      static const bool grammar_proposals = [] {
        const char* option = std::getenv("DGPP_DSV41_GRAMMAR_PROPOSALS");
        return option && option[0] == '1';
      }();
      const int proposal_limit = static_cast<int>(std::min<int64_t>(mtp_depth_ + lookup_tail_,
          model_->max_context() - model_->session_position(req) - 1));
      const bool extend_literal = grammar_proposals && grammar && !mtp_schedule_ && lookup_tail_ > 0;
      const auto append_literal = [&](text::GrammarState& cursor, std::vector<int32_t>& block) {
        while (int(block.size()) < proposal_limit) {
          const int32_t token = cursor.literal_proposal();
          if (token < 0) break;
          block.push_back(token);
          cursor.advance(token);
        }
      };
      if constexpr (requires { model_->session_advance_draft(req, rows); }) {
        if (extend_literal && grammar->literal_proposal() >= 0) {
          auto cursor = *grammar;
          std::vector<int32_t> literal;
          append_literal(cursor, literal);
          if (int(literal.size()) >= neural_depth) {
            model_->session_advance_draft(req, rows);
            drafts = std::move(literal);
            return;
          }
        }
      }
      int drafted_rows = 0, verify_depth = neural_depth;
      const float* mapped = nullptr;
      if constexpr (requires { model_->host_confidence(); })
        if (use_confidence && model_->host_confidence())
          mapped = model_->host_confidence() + static_cast<size_t>(req) * model_->confidence_rows();
      const bool early_width = adaptive_neural_depth_ == 5 && mapped &&
                               model_->session_draft_chain_fits(req, neural_depth - 2);
      bool width_final = false;
      const auto pick_draft = [&](const DecodeOutputs& out) {
        const auto best = mtp_row_max(out, 0, grammar.get());
        int32_t token;
        ++drafted_rows;
        if (use_confidence && (drafted_rows == neural_depth || (early_width && drafted_rows >= 3))) {
          const auto offset = static_cast<size_t>(req) * model_->confidence_rows();
          const float* confidence = mapped;
          // The eager draft output has already synchronized this stream to
          // return its candidate. Mapped confidence is visible at that point.
          if (!confidence) {
            DGPP_CUDA_OK(cudaMemcpyAsync(mtp_confidence_.data(), model_->device_confidence() + offset,
                                         neural_depth * sizeof(float), cudaMemcpyDeviceToHost, model_->stream()));
            DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
            confidence = mtp_confidence_.data();
          }
          if (adaptive_neural_depth_ == 4) {
            const auto rate = slot_state.recent_neural_tokens / slot_state.recent_neural_cost;
            verify_depth = std::max(1, scheduled_verify_depth(confidence, neural_depth,
                                                             kExtraVerifyRowCost, static_cast<float>(rate)));
          } else {
            verify_depth = confidence_rate_depth(confidence, drafted_rows, neural_depth, kExtraVerifyRowCost);
          }
          // Piggyback the selected width on the final proposal pick so both
          // ranks submit identical verification shapes even at a threshold.
          const auto picks = mtp_pick_rows_({best, {verify_depth, 0.f}});
          token = picks.at(0);
          verify_depth = picks.at(1);
          // Ties in the row pick choose the smaller ID. Any rank returning
          // zero requires another proposal. Otherwise every rank is finished.
          width_final = verify_depth > 0;
          if (adaptive_neural_depth_ == 4) slot_state.neural_offered = verify_depth;
        } else token = mtp_pick_rows_({best}).at(0);
        if (grammar) grammar->advance(token);
        return token;
      };
      // A compact row is consumed by pick_draft before the next chain row
      // overwrites logits. A rejected local winner still needs the grammar mask.
      [[maybe_unused]] auto draft_output = [&] {
        if constexpr (requires { model_->draft_candidate_scope(); }) return model_->draft_candidate_scope();
        else return false;
      }();
      const auto first = model_->session_draft(req, rows);
      if (!mtp_schedule_) {
        drafts.assign(static_cast<size_t>(neural_depth), -1);
        drafts[0] = pick_draft(first);
        if (early_width) {
          for (int c = 1; c < neural_depth && !width_final; ++c) {
            const auto out = model_->session_draft_chain(req, drafts[c - 1], c - 1, c == 1, c + 1 == neural_depth);
            drafts[c] = pick_draft(out);
            if (width_final && c + 1 < neural_depth) model_->restore_chain_state(req);
          }
        } else {
          chain_drafts(*model_, req, neural_depth, &drafts, pick_draft);
        }
        if (use_confidence) {
          // The draft grammar advanced over all proposals. Rebuild the
          // cursor at the retained prefix before extending a forced literal.
          if (grammar && verify_depth < neural_depth) {
            *grammar = *state_[req].grammar;
            for (int i = 0; i < verify_depth; ++i) grammar->advance(drafts[i]);
          }
          drafts.resize(verify_depth);
        } else if (adapt && int(drafts.size()) == neural_depth) slot_state.neural_offered = neural_depth;
        if (extend_literal) append_literal(*grammar, drafts);
        return;
      }
      // DSpark writes confidence row c only when chain row c executes.
      // Never inspect later rows left over from a preceding block/slot.
      auto keep = [&](int c) {
        DGPP_CUDA_OK(cudaMemcpyAsync(mtp_confidence_.data() + c,
            model_->device_confidence() + static_cast<size_t>(req) * model_->confidence_rows() + c,
            sizeof(float), cudaMemcpyDeviceToHost, model_->stream()));
        DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
        return c < mtp_min_depth_ || scheduled_verify_depth(mtp_confidence_.data(), c + 1, mtp_row_ms_,
            static_cast<float>(std::max<double>(mtp_lambda_floor_, mtp_lambda_))) == c + 1;
      };
      drafts.clear();
      (void)keep(0);  // The configured minimum always includes the first draft.
      drafts.push_back(pick_draft(first));
      for (int c = 1; c < mtp_depth_; ++c) {
        if (!model_->session_draft_chain_fits(req, c - 1)) break;
        const auto out = model_->session_draft_chain(req, drafts.back(), c - 1, c == 1, false);
        if (!keep(c)) break;
        drafts.push_back(pick_draft(out));
      }
      // Eager DSpark chain heads only read the block state. Keep the session
      // restoration contract even when confidence stops the chain early.
      model_->restore_chain_state(req);
    }
  }
  // Normalized to one four-row TP2 pass, with two extra target rows
  // costing about 21% in the fixed-width serving comparison.
  static constexpr double kExtraVerifyRowCost = 0.105;
  struct SlotState {
    // Start with eight four-row rounds at 2.8 committed tokens per round.
    double recent_neural_tokens = 22.4, recent_neural_cost = 8;
    int depth_credit = 0, neural_offered = 0;
    bool confirmed_copy = false;
    std::array<uint8_t, 24> neural_history{};
    size_t neural_cursor = 0;
    bool wide_has_value() const {
      int rounds = 0, first_three = 0, two = 0, three = 0, wide_three = 0, four = 0, five = 0;
      for (const uint8_t entry : neural_history) {
        if (!entry) continue;
        const int accepted = (entry & 7) - 1;
        ++rounds;
        first_three += std::min(3, accepted);
        two += accepted >= 2;
        three += accepted >= 3;
        wide_three += entry >= 8 && accepted >= 3;
        four += accepted >= 4;
        five += accepted >= 5;
      }
      if (rounds < 8) return false;
      // A wider pass costs about 21% more on TP2 GB10. Estimate its two
      // extra accepted positions conditional on reaching each one. Before
      // observing a wider position, use the preceding position's hit rate.
      const double p3 = double(three + 1) / (two + 2);
      const double p4 = (four + 3 * p3) / (wide_three + 3);
      const double p5 = (five + 3 * p4) / (four + 3);
      return three * p4 * (1 + p5) > 0.21 * (rounds + first_three);
    }
    LookupHistoryIndex lookup;
    struct LookupTrial {
      size_t position, prefix;
      std::vector<int32_t> tokens;
    };
    std::vector<LookupTrial> lookup_trials;
    uint64_t alternate_searches = 0, alternate_search_ns = 0;
    void reset_lookup() {
      lookup = {};
      lookup_trials.clear();
      alternate_searches = alternate_search_ns = 0;
    }
    void try_alternate_tail(std::vector<int32_t>& drafts, int width, int strong) {
      enum class Mode { Off, Shadow, Apply };
      static const Mode mode = [] {
        const char* value = std::getenv("DGPP_DSV41_LOOKUP_ALTERNATE");
        if (!value || std::string_view(value) == "0") return Mode::Off;
        if (std::string_view(value) == "shadow") return Mode::Shadow;
        if (std::string_view(value) == "1") return Mode::Apply;
        throw std::invalid_argument("invalid DGPP_DSV41_LOOKUP_ALTERNATE");
      }();
      if (mode == Mode::Off || drafts.empty() || width <= static_cast<int>(drafts.size())) return;
      // The neural prefix also corroborates the earlier continuation. Require
      // four committed history tokens even when the neural prefix is long.
      const int required = std::max(4, strong - static_cast<int>(drafts.size()));
      using Clock = std::chrono::steady_clock;
      const auto start = mode == Mode::Shadow ? Clock::now() : Clock::time_point{};
      const auto tail = lookup.alternate_tail(context, drafts, width, required);
      if (mode == Mode::Apply) {
        if (!tail.empty()) drafts.insert(drafts.end(), tail.begin(), tail.end());
        return;
      }
      ++alternate_searches;
      alternate_search_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
      if (!tail.empty()) {
        auto& trial = lookup_trials.emplace_back(context.size(), drafts.size(), drafts);
        trial.tokens.insert(trial.tokens.end(), tail.begin(), tail.end());
      }
    }
    void report_lookup_trials() const {
      if (alternate_searches) {
        size_t proposed = 0, matched = 0, unresolved = 0;
        for (const auto& trial : lookup_trials) {
          const auto actual = std::span<const int32_t>(context).subspan(trial.position);
          const size_t checked = std::min(actual.size(), trial.tokens.size());
          const size_t same = std::mismatch(trial.tokens.begin(), trial.tokens.begin() + checked,
                                            actual.begin()).first - trial.tokens.begin();
          proposed += trial.tokens.size() - trial.prefix;
          if (same > trial.prefix) matched += same - trial.prefix;
          if (same == checked)
            unresolved += trial.tokens.size() - std::max(checked, trial.prefix);
        }
        DGPP_LOG_INFO("lookup alternate: searches={} ns={} extensions={} extra_rows={} matched_extra={} unresolved_extra={}",
            alternate_searches, alternate_search_ns, lookup_trials.size(), proposed, matched, unresolved);
      }
    }
    PrefixHopResult hop;
    int mtp_eligibility_reasons = -1;  // Log once per request and on eligibility changes.
    sample::Params params = sample::greedy_params();
    sample::Rng rng;
    std::vector<int32_t> context;  // prompt + generated: the count table
    std::vector<sample::Result> logprobs;  // the last op's, when asked
    bool report_logprobs = false;
    std::unique_ptr<text::GrammarState> grammar;  // constrained decoding
    text::TokenMask mask;                          // the next position's
    std::vector<float> bias;  // the logit_bias row (empty: none)
  };

  // The prefill's slot-side work around the model call that produces the
  // last row's logits (a cold prefill, or an attach + resume): the context
  // for the penalties, the grammar's opening state, the decision.
  template <typename Run>
  int32_t open_slot(int req, const std::vector<int64_t>& prompt, Run&& run) {
    if (pending_.at(static_cast<size_t>(req)) >= 0 || prefills_.at(static_cast<size_t>(req)))
      throw std::logic_error("eager engine: prefill on an open request");
    try {
      return open_slot_finish(req, prompt, run());
    } catch (...) {
      close(req);
      throw;
    }
  }
  int32_t open_slot_finish(int req, const std::vector<int64_t>& prompt, const typename Model::Outputs& out) {
    SlotState& s = state_.at(static_cast<size_t>(req));
    s.reset_lookup();
    s.context.clear();
    s.context.reserve(prompt.size() + 64);
    for (int64_t id : prompt) s.context.push_back(static_cast<int32_t>(id));
    // The grammar's opening state: thinking iff the prompt ends in <think>.
    if (s.grammar) {
      const text::ChatMarkers& m = grammar_vocab_->markers();
      const bool opens = m.prompt_opens_thinking(prompt);
      s.grammar = std::make_unique<text::GrammarState>(
          grammar_vocab_, s.grammar->spec(), opens, m.prompt_leaves_thinking_to_model(prompt));
    }
    const int32_t token = decide(s, out);
    s.context.push_back(token);
    pending_.at(static_cast<size_t>(req)) = token;
    return token;
  }

  // Ordinary and mixed batches share commit and draft batching. Admitting
  // a reader must not turn a stacked block draft into one forward per slot.
  template <class AfterCommit>
  std::vector<std::vector<int32_t>> finish_verifications(const std::vector<int>& reqs,
      const std::vector<std::vector<int64_t>>& feeds, const std::vector<typename Model::Outputs>& outputs,
      const std::vector<int>& offsets, const std::vector<char>& speculative, AfterCommit after_commit) {
    std::vector<size_t> batch;
    if constexpr (requires { model_->dflash_draft_batch(); }) {
      if (model_->dflash_draft_batch())
        for (size_t i = 0; i < reqs.size(); ++i)
          if (speculative[i]) batch.push_back(i);
    }
    const bool together = batch.size() >= 2;
    std::vector<std::vector<int32_t>> out(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i)
      out[i] = finish_verification(reqs[i], feeds[i], outputs[i], offsets[i], speculative[i], together);
    after_commit();
    if constexpr (requires { model_->dflash_draft_batch(); }) {
      if (together) {
        std::vector<int> requests;
        std::vector<int64_t> bonuses;
        for (size_t i : batch) {
          requests.push_back(reqs[i]);
          bonuses.push_back(spec_[reqs[i]]->next());
        }
        std::vector<std::vector<int32_t>> drafts;
        model_->dflash2_draft_batch(requests, bonuses, &drafts);
        for (size_t i = 0; i < batch.size(); ++i)
          spec_[reqs[batch[i]]]->set_drafts(std::move(drafts[i]));
      }
    }
    return out;
  }

  std::vector<int32_t> finish_verification(int req, const std::vector<int64_t>& feed,
      const typename Model::Outputs& output, int row, bool speculative, bool defer_draft = false) {
    auto& state = state_.at(static_cast<size_t>(req));
    auto& pending = pending_.at(static_cast<size_t>(req));
    if constexpr (requires { model_->dflash2_enabled(); }) {
      if (speculative) {
        auto& spec = spec_.at(static_cast<size_t>(req));
        const auto winners = dflash_winners(state, output, feed, static_cast<int>(feed.size()));
        const auto committed = defer_draft ? spec->commit_verify(feed, winners, row)
                                          : spec->commit(feed, winners, row);
        pending = spec->next();
        std::vector<int32_t> fresh(committed.begin() + 1, committed.end());
        fresh.push_back(static_cast<int32_t>(pending));
        state.context.insert(state.context.end(), fresh.begin(), fresh.end());
        return fresh;
      }
    }
    if constexpr (requires { model_->session_rollback(req, 1, 1, row); })
      model_->session_rollback(req, 1, 1, row);
    const int32_t next = decide(state, output);
    state.context.push_back(next);
    pending = next;
    return {next};
  }

  // The plain greedy pick serves temperature 0 with neither logprobs nor
  // penalties nor a grammar (zero cost, the exact op stream every gate
  // pins); anything else goes through the sampler closure, which handles
  // temperature 0 as the greedy decision under the raw distribution — the
  // masked argmax when a grammar constrains the position.
  int32_t decide(SlotState& s, const DecodeOutputs& out) {
    const bool penalized = s.params.repetition_penalty != 1.0f ||
                           s.params.frequency_penalty != 0.0f ||
                           s.params.presence_penalty != 0.0f;
    const text::TokenMask* mask = nullptr;
    if (s.grammar && s.grammar->active()) {
      s.grammar->mask(&s.mask);
      if (s.mask.constrained()) mask = &s.mask;
    }
    const float* bias = s.bias.empty() ? nullptr : s.bias.data();
    int32_t token = -1;
    if (s.params.temperature <= 0.0f && !s.report_logprobs && !penalized &&
        mask == nullptr && bias == nullptr) {
      token = pick_(out);
    } else {
      const sample::Result r =
          sample_(out, s.params, s.rng, s.context, mask, bias);
      if (s.report_logprobs) s.logprobs.push_back(r);
      token = r.token;
    }
    if (s.grammar) s.grammar->advance(token);
    return token;
  }

  std::vector<std::unique_ptr<PrefillTask<Model>>> prefills_;
  int mtp_depth_ = 0;
  int adaptive_neural_depth_ = 0, batched_neural_depth_ = 0;
  bool batched_draft_confidence_ = false;
  struct DepthCounts { uint64_t considered = 0, dropped = 0; };
  std::vector<DepthCounts> sampled_tool_depth_;
  int batched_draft_min_depth_ = 2;
  uint64_t batch_draft_early_rows_ = 0, batch_draft_early_calls_ = 0;
  bool mtp_schedule_ = false, mtp_adapt_ = true;
  int mtp_min_depth_ = 1;
  float mtp_row_ms_ = 8, mtp_base_ms_ = 28, mtp_lambda_floor_ = 0;
  double mtp_lambda_ = 0;
  std::vector<float> mtp_confidence_;
  SpecPickRows mtp_pick_rows_;
  bool confirm_long_copy_ = false;
  bool direct_history_proposals_ = false;
  int lookup_min_ = 0, lookup_strong_ = 8, lookup_agree_ = 2, lookup_tail_ = 0;
  std::vector<std::vector<int32_t>> mtp_drafts_;
  std::vector<std::array<uint64_t, kMaxEagerVerifyRows - 1>> mtp_slot_attempts_, mtp_slot_accepts_;
  Model* model_;
  int slots_;
  bool prefill_group_ = false;  // serving explicitly enables supported grouped walks
  Pick pick_;
  Sample sample_;
  const text::GrammarVocab* grammar_vocab_ = nullptr;
  std::vector<int64_t> pending_;
  std::vector<SlotState> state_;
  PrefixArena<Model> arena_;  // the prefix cache's snapshot slots (M7)
  std::unique_ptr<NvmeTier<Model>> tier_;  // the NVMe cold tier (issue #26); after the arena
  // DFlash2 drafter drivers, one per slot (only used when the model has a
  // drafter; eager greedy semantics, exact under greedy verify).
  std::vector<std::unique_ptr<DFlash2Speculator<Model>>> spec_;
  // The drafter's per-position acceptance counters, engine-wide: retired
  // drivers fold in here, live ones read on top (the MTP stats group).
  uint64_t spec_att_[kMaxEagerVerifyRows - 1] = {}, spec_acc_[kMaxEagerVerifyRows - 1] = {};

  // The eligibility rule of step()'s spec branch, shared with step_batch:
  // the slot's verify-fed rows when it rides speculation this step (plain
  // greedy, one full block fits the context; the speculator is created and
  // started as needed), empty when it runs the exact plain step instead
  // (retiring any live speculation, retried next step).
  // The verify's winners for a drafter slot: the argmax rows for a greedy
  // slot, the sampled verify for a sampled one (the slot's parameters, RNG
  // and context; the drafts are point-mass proposals).
  std::vector<int32_t> dflash_winners(SlotState& s, const DecodeOutputs& out,
                                      const std::vector<int64_t>& fed, int T) {
    if (s.params.temperature <= 0.0f) return rows_pick()(local_row_maxes(out, T));
    return spec_sampled_winners(out, fed, s.params, s.rng, s.context, sample_);
  }
  std::vector<int64_t> dflash_fed(int req) {
    SlotState& s = state_.at(static_cast<size_t>(req));
    auto& sp = spec_.at(static_cast<size_t>(req));
    // A greedy slot's drafts are judged by the argmax rows; a sampled slot's
    // by the sampled verify (spec_sampled_winners: each draft stands with its
    // exact probability, the penalties included). Logprobs, a logit bias
    // and a grammar keep a slot plain, as does a greedy slot with
    // penalties (its full-path pick).
    const bool penalized = s.params.repetition_penalty != 1.0f || s.params.frequency_penalty != 0.0f ||
                           s.params.presence_penalty != 0.0f;
    const bool eligible = !s.report_logprobs && s.bias.empty() && !s.grammar &&
                          (s.params.temperature > 0.0f || !penalized);
    const bool fits = model_->session_position(req) + 1 + model_->dflash2_drafts() <=
                      model_->max_context();
    if (sp && (!eligible || !fits)) retire_spec(sp);
    if (!(eligible && fits)) {
      // DGPP_DFLASH2_TRACE=1 logs why a slot runs plain (one line per
      // slot-step): the engagement split that sizes every spec-side
      // investment. Default off: zero behavior change.
      if (dflash_trace()) {
        logf(LogLevel::Info, "dflash: slot {} runs plain (temp={} logprobs={} bias={} grammar={} reppen={} freqpen={} prespen={})",
             req, s.params.temperature, s.report_logprobs ? 1 : 0, s.bias.empty() ? 0 : 1,
             s.grammar ? 1 : 0, s.params.repetition_penalty, s.params.frequency_penalty,
             s.params.presence_penalty);
      }
      return {};
    }
    if (!sp) {
      sp = std::make_unique<DFlash2Speculator<Model>>(*model_, req, rows_pick());
      // engine.dflash_depth = k verifies only the first k drafts per step
      // (exact transcripts — unverified drafts re-draft next step); 0, the
      // default, verifies the whole block.
      const int depth_cap = model_->dflash_depth();
      if (depth_cap > 0) {
        const int D = model_->dflash2_drafts();
        int k = depth_cap < D ? depth_cap : D;
        sp->set_depth_policy([k](const std::vector<int32_t>& d) {
          const int n = static_cast<int>(d.size());
          return k < n ? k : n;
        });
      }
      sp->start(static_cast<int32_t>(pending_.at(static_cast<size_t>(req))));
    }
    return sp->fed_rows();
  }

  static bool dflash_trace() {
    static const bool v = [] {
      const char* e = std::getenv("DGPP_DFLASH2_TRACE");
      return e && *e && *e != '0';
    }();
    return v;
  }
  // DGPP_DFLASH2_PHASES=1: accumulate step_batch's phase wall times and
  // log a rolling average every 25 steps (the 8K profiling split:
  // fed / verify / commit / draft per pass).
  static bool dflash_phases() {
    static const bool v = [] {
      const char* e = std::getenv("DGPP_DFLASH2_PHASES");
      return e && *e && *e != '0';
    }();
    return v;
  }
  struct PhaseAcc {
    long long verify_ns = 0, draft_ns = 0, commit_ns = 0, fed_ns = 0, total_ns = 0;
    int steps = 0;
  };
  static PhaseAcc& dfph_acc() {
    static PhaseAcc a;
    return a;
  }

  template <class S>
  void retire_spec(S& sp) {
    if constexpr (requires { sp->attempts(0); }) {
      if (sp) {
        for (int p = 0; p < 8; ++p) {
          spec_att_[p] += sp->attempts(p);
          spec_acc_[p] += sp->accepts(p);
        }
        sp.reset();
      }
    }
  }

  sched::SchedulerEngine::MtpAcceptance mtp_acceptance() const override {
    sched::SchedulerEngine::MtpAcceptance a;
    if (mtp_depth_) {
      a.depth = mtp_depth_ + lookup_tail_;
      for (int p = 0; p < a.depth; ++p) { a.attempts[p] = spec_att_[p]; a.accepts[p] = spec_acc_[p]; }
      return a;
    }
    if constexpr (requires { model_->dflash2_drafts(); }) {
      if (model_->dflash2_enabled()) a.depth = model_->dflash2_drafts();
      for (int p = 0; p < 8; ++p) {
        a.attempts[p] = spec_att_[p];
        a.accepts[p] = spec_acc_[p];
        for (const auto& sp : spec_)
          if (sp) {
            a.attempts[p] += sp->attempts(p);
            a.accepts[p] += sp->accepts(p);
          }
      }
    }
    return a;
  }

  sched::SchedulerEngine::MtpAcceptance mtp_acceptance(int req) const override {
    sched::SchedulerEngine::MtpAcceptance a;
    if (mtp_depth_) {
      a.depth = mtp_depth_ + lookup_tail_;
      for (int p = 0; p < a.depth; ++p) {
        a.attempts[p] = mtp_slot_attempts_.at(req)[p]; a.accepts[p] = mtp_slot_accepts_.at(req)[p];
      }
      return a;
    }
    if constexpr (requires { model_->dflash2_drafts(); }) {
      const auto& sp = spec_.at(static_cast<size_t>(req));
      if (sp) {
        a.depth = model_->dflash2_drafts();
        for (int p = 0; p < 8; ++p) {
          a.attempts[p] = sp->attempts(p);
          a.accepts[p] = sp->accepts(p);
        }
      }
    }
    (void)req;
    return a;
  }


  // The world-1 rows pick: each row's local max is already the winner.
  static SpecPickRows rows_pick() {
    return [](const std::vector<sample::Candidate>& locals) {
      std::vector<int32_t> w;
      w.reserve(locals.size());
      for (const auto& c : locals) w.push_back(c.id);
      return w;
    };
  }
};

// The world-1 pick: full-vocab argmax over the fp32 logits row. The closure
// keeps the decode path allocation-free.
inline DecodePick make_w1_pick(int64_t vocab) {
  return [vocab](const DecodeOutputs& out) -> int32_t {
    const int32_t t =
        sample::local_max(out.logits.data(),
                              static_cast<int>(out.lm_vocab_count),
                              /*vocab_begin=*/0)
            .id;
    if (t < 0 || t >= vocab)
      throw std::runtime_error("w1 pick out of range: " + std::to_string(t));
    return t;
  };
}

// The world-1 sampler: the complete distribution is on this host, so the
// decision is sample_full_logits at the one-slice layout — bitwise the
// sharded reference at world 1.
inline DecodeSample make_w1_sample(int64_t vocab) {
  const std::vector<sample::VocabSlice> layout =
      sample::vocab_layout(static_cast<int>(vocab), 1);
  return [vocab, layout](const DecodeOutputs& out,
                         const sample::Params& p, sample::Rng& rng,
                         const std::vector<int32_t>& context,
                         const text::TokenMask* mask,
                         const float* bias) -> sample::Result {
    if (out.lm_vocab_begin != 0 || out.lm_vocab_count != vocab)
      throw std::runtime_error("w1 sample: the head is not the full vocab");
    const uint32_t* words =
        mask != nullptr && mask->constrained() ? mask->words.data() : nullptr;
    if (p.temperature <= 0.0f) {
      // The greedy decision with logprobs, penalties or a mask: penalties,
      // the mask, the raw normalizer, the canonical argmax under it.
      std::vector<float> v(out.logits.begin(), out.logits.begin() + vocab);
      sample::apply_context_penalties(v.data(), static_cast<int>(vocab), 0, p, context);
      sample::apply_bias(v.data(), static_cast<int>(vocab), 0, bias);
      sample::apply_mask(v.data(), static_cast<int>(vocab), 0, words,
                             static_cast<int>(vocab));
      const double lse =
          sample::sharded_scaled_logsumexp(v.data(), layout, 1.0f);
      const int n = std::max(1, p.logprobs);
      const std::vector<sample::Candidate> top =
          sample::local_topk(v.data(), static_cast<int>(vocab), 0, n);
      return sample::greedy_from_prefix(top, lse, p.logprobs);
    }
    sample::Result r = sample::sample_full_logits(
        out.logits.data(), static_cast<int>(vocab), layout, p, rng, context,
        words, bias);
    if (r.token < 0 || r.token >= vocab)
      throw std::runtime_error("w1 sample out of range: " +
                               std::to_string(r.token));
    return r;
  };
}

}  // namespace dgpp
