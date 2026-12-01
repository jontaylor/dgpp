#pragma once
// The prefix cache's NVMe cold tier (issue #26): a preallocated slab file
// per rank holding evicted entries' state — the snapshot blob and the
// cache blocks the entry's metadata pins — a pump that moves that state
// between the device and pinned staging on the MODEL stream, and a file
// worker that moves it between pinned staging and the slab.
//
// The slab is `pages` records of `page_bytes`, one cache block's planes
// (engine/cache_planes.hpp) rounded up to 4 KiB; a blob spans blob_pages
// contiguous pages. Which entry sits where is the scheduler's DiskCache
// (sched/disk_cache.hpp): identical on every rank, while this file's
// bytes are this rank's shard. The tier runs the ops it is handed:
//
//   spill   per tick, the pump gathers the next chunk of blocks (every
//           plane of each block into one contiguous record) into device
//           staging and copies it to a pinned buffer; the worker writes
//           the records to their pages (direct I/O — no page cache on the
//           GB10's unified memory) once the copy has landed. The blob
//           follows in page runs.
//   restore the worker reads pages into a pinned buffer; the pump copies
//           the buffer to the device and scatters each record's planes
//           into the fresh block the restore acquired; the blob into the
//           arena slot.
//
// Every byte of device work is enqueued by the engine thread on the model
// stream at a tick's top, in bounded slices (two staging chunks per
// tick), exactly as the prefix arena's own copies interleave with the
// decode replays; the worker never calls into CUDA. A second stream
// beside the fabric's device-side spin loops (the graph replays' stage
// gate and collectives) stalled them for their whole timeout (2026-09-25:
// the spill took 30 s on two ranks and those ranks died), which is why
// nothing here runs concurrently with the model stream.
//
// An op's outcome (ok, or a short read/write, a device error, a checksum
// mismatch on a page's CRC-32C) is reported through poll() once every
// slice of its device work has completed, so a released restore never
// has a scatter in flight; rank 0 journals every rank's verdict as one
// commit, so a failure on any rank is the same cold miss everywhere.
//
// Persistent entries bind their page mapping to the rank-local CRC table.
// A crash can leave an old index naming pages reused by a newer spill.
// At startup each rank removes stale records and the world retains the
// common fingerprints. V3 holds the exact IDs in an indexed dictionary.
// V2 requires one checksummed slab read of each legacy ID run to migrate.
// The actual KV pages are read and checksum-verified on restore.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "common/crc32c.hpp"
#include "common/cache_storage.hpp"
#include "common/slab_owner.hpp"
#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "engine/cache_planes.hpp"
#include "engine/pool_exhausted.hpp"
#include "engine/prefix_arena.hpp"
#include "kernels/segment_copy.hpp"
#include "sched/scheduler.hpp"
#include "sched/nvme_index.hpp"
#include "adapters/sha256.hpp"

namespace dgpp {

// The host and device bytes the tier allocates for a chunk size (the
// memory plan): two device and two pinned staging buffers plus the
// segment tables.
inline size_t nvme_tier_staging_bytes(size_t chunk_bytes) { return 4 * chunk_bytes + (size_t{8} << 20); }

template <class Model>
class NvmeTier {
 public:
  using Config = sched::SchedulerEngine::DiskEnable;
  static constexpr size_t kAlign = 4096;
  static constexpr int kBuffers = 2;
  static size_t staging_bytes(size_t chunk_bytes) { return nvme_tier_staging_bytes(chunk_bytes); }

  NvmeTier(Model* model, PrefixArena<Model>* arena, const Config& cfg, sched::PrefixTokenStore tokens = {})
      : model_(model), arena_(arena), cfg_(cfg), tokens_(std::move(tokens)) {
    if (model_ == nullptr || arena_ == nullptr) throw std::invalid_argument("NvmeTier: null model or arena");
    if (arena_->slots() <= 0) throw std::invalid_argument("NvmeTier: the prefix arena has no slots");
    if (cfg_.chunk_bytes < kAlign || cfg_.chunk_bytes % kAlign != 0)
      throw std::invalid_argument("NvmeTier: the chunk must be a positive 4 KiB multiple");
    if (cfg_.require_existing && (!cfg_.persist || cfg_.binding.empty()))
      throw std::invalid_argument("NvmeTier: explicit reuse requires persistence and a binding");
    const auto parent = std::filesystem::path(cfg_.slab_path).parent_path();
    const auto storage = inspect_cache_directory(parent.empty() ? "." : parent.string());
    if (const auto error = check_cache_storage(storage, cfg_.required_mount, cfg_.allow_buffered); !error.empty())
      throw std::runtime_error("NvmeTier: " + error);
    planes_ = model_->cache_planes();
    size_t off = 0;
    for (const CachePlane& p : planes_) {
      if (p.base == nullptr || p.block_bytes == 0) throw std::invalid_argument("NvmeTier: an empty cache plane");
      plane_off_.push_back(off);
      off += p.block_bytes;
    }
    block_bytes_ = off;
    page_bytes_ = std::max<size_t>(kAlign, (block_bytes_ + kAlign - 1) / kAlign * kAlign);
    if (page_bytes_ > cfg_.chunk_bytes)
      throw std::invalid_argument("NvmeTier: one cache block (" + std::to_string(page_bytes_) +
                                  " bytes) exceeds the staging chunk");
    blob_bytes_ = arena_->bytes();
    blob_pages_ = static_cast<int64_t>((blob_bytes_ + page_bytes_ - 1) / page_bytes_);
    if (blob_pages_ < 1) blob_pages_ = 1;
    pages_ = static_cast<int64_t>(cfg_.capacity_bytes / page_bytes_);
    if (pages_ < blob_pages_ + 1)
      throw std::invalid_argument("NvmeTier: a capacity of " + std::to_string(cfg_.capacity_bytes) +
                                  " bytes holds fewer than one blob (" + std::to_string(blob_pages_) +
                                  " pages of " + std::to_string(page_bytes_) + " bytes) and one block");
    per_chunk_ = static_cast<int64_t>(cfg_.chunk_bytes / page_bytes_);
    owner_.acquire(cfg_.slab_path);
    DGPP_LOG_INFO("rank {}: NVMe cache local PID file {}", cfg_.rank, owner_.pid_file());
    try {
      open_slab();
    } catch (...) {
      // A rejected existing cache can fail after taking the slab lock.
      if (fd_ >= 0) ::close(fd_);
      if (crc_fd_ >= 0) ::close(crc_fd_);
      throw;
    }
    // Every CUDA object now, before the world's collectives (the fabric's
    // rule: nothing creates or frees one between them).
    const size_t max_segments = static_cast<size_t>(per_chunk_) * std::max<size_t>(1, planes_.size());
    for (int b = 0; b < kBuffers; ++b) {
      Buffer& buf = buffers_[b];
      DGPP_CUDA_OK(cudaMalloc(&buf.device, cfg_.chunk_bytes));
      DGPP_CUDA_OK(cudaHostAlloc(&buf.pinned, cfg_.chunk_bytes, cudaHostAllocDefault));
      DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&buf.d_segs), max_segments * sizeof(CopySegment)));
      DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&buf.h_segs), max_segments * sizeof(CopySegment),
                                 cudaHostAllocDefault));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&buf.done, cudaEventDisableTiming));
    }
    worker_ = std::thread([this] { worker(); });
    DGPP_LOG_INFO(
        "rank {}: NVMe cache open — {} ({:.2f} GiB): {} pages of {} bytes ({} bytes of cache block in {} planes), "
        "{} pages per snapshot blob ({:.1f} MiB), {} MiB staging chunks, {} I/O",
        cfg_.rank, cfg_.slab_path, static_cast<double>(cfg_.capacity_bytes) / (1024.0 * 1024.0 * 1024.0), pages_,
        page_bytes_, block_bytes_, planes_.size(), blob_pages_, static_cast<double>(blob_bytes_) / (1024.0 * 1024.0),
        cfg_.chunk_bytes >> 20, direct_ ? "direct" : "buffered");
    if (cfg_.persist)
      DGPP_LOG_INFO("rank {}: NVMe cache: the slab outlives this process ({}, binding {}); {}", cfg_.rank,
                    index_path_, cfg_.binding,
                    candidate_.empty() ? "no previous index for this binding" : "a previous index is the candidate");
  }
  ~NvmeTier() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    // Device work still in flight for a job settles before the buffers go.
    for (Buffer& buf : buffers_)
      if (buf.done) cudaEventSynchronize(buf.done);
    for (Buffer& buf : buffers_) {
      if (buf.done) cudaEventDestroy(buf.done);
      if (buf.device) cudaFree(buf.device);
      if (buf.pinned) cudaFreeHost(buf.pinned);
      if (buf.d_segs) cudaFree(buf.d_segs);
      if (buf.h_segs) cudaFreeHost(buf.h_segs);
    }
    if (crc_fd_ >= 0) ::close(crc_fd_);
    if (fd_ >= 0) {
      ::close(fd_);
      // A slab that outlives the process stays, with its index and CRC
      // table beside it; otherwise nothing is left behind.
      if (!cfg_.persist) {
        ::unlink(cfg_.slab_path.c_str());
        ::unlink(crc_path_.c_str());
        ::unlink(index_path_.c_str());
      }
    }
  }
  NvmeTier(const NvmeTier&) = delete;
  NvmeTier& operator=(const NvmeTier&) = delete;

  int64_t pages() const { return pages_; }
  size_t page_bytes() const { return page_bytes_; }
  int64_t blob_pages() const { return blob_pages_; }
  size_t block_bytes() const { return block_bytes_; }

  // ---- across restarts ------------------------------------------------------
  // The index a previous run left for this binding (empty: none), and its
  // digest for the world's agreement ("0": none).
  const std::vector<uint8_t>& candidate_index() const { return candidate_; }
  std::string candidate_digest() const {
    if (candidate_.empty()) return "0";
    adapters::Sha256 hash;
    for (const auto& key : candidate_keys_) hash.update(key);
    return candidate_domain_ + ":" + hash.finish();
  }
  const std::vector<std::string>& candidate_keys() const { return candidate_keys_; }
  void select_candidate(const std::vector<size_t>& ordered) {
    const size_t before = candidate_keys_.size();
    sched::DiskCache::select_records(candidate_, adopted_digests_, ordered);
    std::vector<std::string> selected;
    selected.reserve(ordered.size());
    std::vector<sched::PrefixTokens> selected_ids;
    selected_ids.reserve(ordered.size());
    for (const size_t i : ordered) {
      selected.push_back(std::move(candidate_keys_[i]));
      selected_ids.push_back(std::move(adopted_ids_[i]));
    }
    adopted_ids_ = std::move(selected_ids);
    candidate_keys_ = std::move(selected);
    // Before the scheduler or any disk job starts. The existing atomic index
    // writer preserves the old file if interrupted; the next boot can reconcile again.
    write_candidate();
    DGPP_LOG_INFO("rank {}: NVMe cache: retained {} common prefix entries, dropped {} local entries",
                  cfg_.rank, ordered.size(), before - ordered.size());
  }
  // The world's verdict: keep the candidate for the scheduler to adopt, or
  // start fresh (the slab recreated, the files gone). Before any op.
  void adopt(bool keep) {
    if (candidate_.empty()) return;
    if (keep) {
      if (candidate_pruned_ || !packed_candidate_) write_candidate();
      return;
    }
    clear_candidate();
    recreate_slab();
    DGPP_LOG_INFO("rank {}: NVMe cache: the world did not agree on the previous index; the slab starts fresh",
                  cfg_.rank);
  }
  std::optional<sched::DiskCache::Adopted> restore_index(sched::DiskCache& disk) {
    if (candidate_.empty()) return std::nullopt;
    // Consume the validated IDs in the reconciled record order. Destroy
    // unselected entries and every startup buffer before the scheduler trims.
    auto adopted = disk.restore_tokens(candidate_, [this](size_t index, const sched::DiskCache::Record&) {
      return std::move(adopted_ids_.at(index));
    }, &adopted_digests_);
    clear_candidate();
    return adopted;
  }

  // The committed index with its entries' content digests, for the worker
  // to write beside the slab (the newest bytes win; a write in progress is
  // followed by another).
  void persist_index(std::vector<uint8_t> bytes, std::vector<uint64_t> digests,
                     std::optional<sched::PrefixTokenCheckpoint> ids = std::nullopt) {
    if (!cfg_.persist) return;
    std::lock_guard<std::mutex> lock(mutex_);
    pending_tokens_ = std::move(ids);
    pending_index_ = std::move(bytes);
    pending_digests_ = std::move(digests);
    has_pending_index_ = true;
    cv_.notify_one();
  }
  // The adopted index's content digests, in its order.
  const std::vector<uint64_t>& adopted_digests() const { return adopted_digests_; }
  // This rank's digest of the pages' CRCs as the table stands: the index
  // binds an entry to the bytes its spill wrote with it. Distinct pages
  // are distinct elements of the table, so the worker's writes of other
  // pages race nothing here.
  uint64_t pages_digest(const std::vector<int64_t>& pages, uint64_t salt) const {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < 8; ++i) {
      h ^= (salt >> (8 * i)) & 0xffu;
      h *= 0x100000001b3ull;
    }
    for (const int64_t p : pages) {
      const uint32_t crc = p >= 0 && p < pages_ ? crc_[static_cast<size_t>(p)] : 0;
      for (int i = 0; i < 4; ++i) {
        h ^= (crc >> (8 * i)) & 0xffu;
        h *= 0x100000001b3ull;
      }
    }
    return h;
  }

  sched::SchedulerEngine::DiskInfo info() const {
    sched::SchedulerEngine::DiskInfo i;
    i.enabled = true;
    i.pages = pages_;
    i.page_bytes = page_bytes_;
    i.blob_pages = blob_pages_;
    i.min_tokens = cfg_.min_tokens;
    i.max_ops = cfg_.max_ops;
    i.persist = cfg_.persist;
    i.packed_ids = cfg_.persist;
    i.op_timeout_s = cfg_.op_timeout_s;
    return i;
  }

  sched::SchedulerEngine::DiskBlocks entry_blocks(int slot) const {
    const auto& meta = arena_->meta(slot);
    if (!arena_->filled(slot)) throw std::logic_error("NvmeTier: the arena slot is empty");
    sched::SchedulerEngine::DiskBlocks out;
    out.identities.reserve(meta.full_blocks.size());
    for (const int32_t b : meta.full_blocks) out.identities.push_back(model_->cache_block_identity(b));
    out.partial_identity = meta.partial_block >= 0 ? model_->cache_block_identity(meta.partial_block) : 0;
    out.mtp_position = meta.mtp_position;
    return out;
  }

  void transfer_live_blocks(uint64_t op, const int32_t* blocks, const std::vector<int64_t>& pages, bool restore) {
    Job job;
    job.op = op;
    job.restore = restore;
    for (size_t i = 0; i < pages.size(); ++i) {
      if (blocks[i] < 0 || pages[i] < 0 || pages[i] >= pages_)
        throw std::logic_error("live transfer outside the pool or slab");
      job.blocks.emplace_back(blocks[i], pages[i]);
    }
    jobs_.push_front(std::move(job));
  }

  void spill_begin(const sched::SchedulerEngine::DiskSpill& spill) {
    if (!arena_->filled(spill.slot)) throw std::logic_error("NvmeTier: spilling an empty arena slot");
    const auto& meta = arena_->meta(spill.slot);
    if (spill.pages.size() != meta.full_blocks.size())
      throw std::invalid_argument("NvmeTier: the spill's pages do not cover the entry's blocks");
    if ((spill.partial_page >= 0) != (meta.partial_block >= 0))
      throw std::invalid_argument("NvmeTier: the spill's partial page does not match the entry");
    // Only the legacy spill layout transfers token IDs through the slab.
    const int64_t ids_bytes = static_cast<int64_t>(spill.ids.size()) * static_cast<int64_t>(sizeof(int64_t));
    const int64_t ids_pages = (ids_bytes + static_cast<int64_t>(page_bytes_) - 1) / static_cast<int64_t>(page_bytes_);
    if (ids_pages != spill.ids_pages || (ids_pages > 0 && (spill.ids_page < 0 || spill.ids_page + ids_pages > pages_)))
      throw std::invalid_argument("NvmeTier: the spill's ids run does not cover its token ids");
    Job job;
    job.op = spill.op;
    job.restore = false;
    job.slot = spill.slot;
    job.blob_page = spill.blob_page;
    job.ids = spill.ids;
    job.ids_page = spill.ids_page;
    job.ids_pages = ids_pages;
    for (size_t i = 0; i < spill.pages.size(); ++i)
      if (spill.pages[i] >= 0) job.blocks.emplace_back(meta.full_blocks[i], spill.pages[i]);
    if (spill.partial_page >= 0) job.blocks.emplace_back(meta.partial_block, spill.partial_page);
    check_pages(job);
    jobs_.push_back(std::move(job));
  }

  sched::SchedulerEngine::DiskBlocks restore_begin(const sched::SchedulerEngine::DiskRestore& restore) {
    if (restore.position <= 0) throw std::invalid_argument("NvmeTier: restore at position 0");
    // A stuck file worker is rank-local. start_job reports that failure
    // through the collective commit after every rank starts the same op.
    const int64_t bt = model_->kv_block_tokens();
    const int64_t n_full = bt > 0 ? restore.position / bt : 0;
    if (static_cast<int64_t>(restore.pages.size()) != n_full)
      throw std::invalid_argument("NvmeTier: the restore's pages do not cover the position's blocks");
    const bool partial = bt > 0 && restore.position % bt != 0;
    if (partial != (restore.partial_page >= 0))
      throw std::invalid_argument("NvmeTier: the restore's partial page does not match the position");
    // The pages first: a plan outside the slab is the scheduler's error and
    // must not leave pool blocks taken.
    check_pages(restore.blob_page, restore.pages, restore.partial_page);
    typename Model::SessionSnapshotMeta meta;
    meta.position = restore.position;
    meta.mtp_position = restore.mtp_position;
    std::vector<int32_t> taken;
    const auto take = [&]() -> int32_t {
      const int32_t b = model_->cache_acquire_block();
      if (b < 0) {
        model_->cache_release_blocks(taken.data(), static_cast<int64_t>(taken.size()));
        throw CachePoolExhausted("NvmeTier: the pool has no free block for the restore");
      }
      taken.push_back(b);
      return b;
    };
    Job job;
    job.op = restore.op;
    job.restore = true;
    job.slot = restore.slot;
    job.blob_page = restore.blob_page;
    sched::SchedulerEngine::DiskBlocks out;
    for (int64_t i = 0; i < n_full; ++i) {
      const int32_t b = take();
      meta.full_blocks.push_back(b);
      job.blocks.emplace_back(b, restore.pages[static_cast<size_t>(i)]);
      out.identities.push_back(model_->cache_block_identity(b));
    }
    if (partial) {
      const int32_t b = take();
      meta.partial_block = b;
      job.blocks.emplace_back(b, restore.partial_page);
      out.partial_identity = model_->cache_block_identity(b);
    }
    out.mtp_position = restore.mtp_position;
    // The slot owns the blocks from here: a release (a failed restore, an
    // eviction) returns them exactly as it returns a snapshot's.
    arena_->adopt(restore.slot, std::move(meta));
    jobs_.push_back(std::move(job));
    return out;
  }

  // The per-tick pump (the engine thread): finished device slices go to
  // the worker (spill) or free their buffer (restore); the next slices of
  // the running job are enqueued on the model stream; a finished job
  // reports.
  void pump() {
    if (!active_ && !jobs_.empty()) start_job();
    if (!active_) return;
    Job& job = *active_;
    // An op that makes no progress (a stuck write, a device that never
    // signals): the scheduler holds the requests waiting on it and its
    // deadlock diagnosis stands aside while ops pend, so a stall is said
    // out loud — 30 s without a slice issued or returned, then every
    // minute. Age alone is not the signal: two slices move per tick, and
    // a long prefill's ticks are chunk-long, so a 1.75 GiB spill beside a
    // 31K-token prefill legitimately runs for half a minute.
    const auto now = std::chrono::steady_clock::now();
    const double stall_s = std::chrono::duration<double>(now - job.progressed).count();
    if (stall_s >= job.next_stall_note_s) {
      DGPP_LOG_WARN("rank {}: NVMe cache {} op {} has made no progress for {:.0f} s ({} of {} slices issued, "
                    "{:.0f} s old)",
                    cfg_.rank, job.restore ? "restore" : "spill", job.op, stall_s, job.next_slice, job.slices,
                    std::chrono::duration<double>(now - job.started).count());
      job.next_stall_note_s = stall_s + 60.0;
    }
    // The bound: an op without progress for op_timeout_s fails, and the
    // buffers a stuck read or write holds are abandoned to the worker —
    // it frees them when the call returns (they belong to no job by then)
    // — so the requests waiting on the op admit cold instead of never.
    if (cfg_.op_timeout_s > 0 && stall_s >= cfg_.op_timeout_s && !job.failed) {
      std::lock_guard<std::mutex> lock(mutex_);
      job.failed = true;
      job.abandoned = true;
      if (job.why.empty())
        job.why = "no progress for " + std::to_string(static_cast<int64_t>(stall_s)) + " s (nvme_cache.op_timeout_s " +
                  std::to_string(cfg_.op_timeout_s) + ")";
    }
    bool progressed = false;
    // Slices whose device work landed (kDevice is the pump's own state to
    // set and clear, so the read needs no lock).
    for (Buffer& buf : buffers_) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (buf.state != Buffer::kDevice) continue;
      }
      const cudaError_t q = cudaEventQuery(buf.done);
      if (q == cudaErrorNotReady) continue;
      progressed = true;
      if (q != cudaSuccess) {
        (void)cudaGetLastError();
        // The note is shared with the worker (it writes its own under the
        // mutex when a read or write fails): take the lock for ours too.
        std::lock_guard<std::mutex> lock(mutex_);
        job.failed = true;
        if (job.why.empty()) job.why = "the model stream failed on a slice";
      }
      if (job.restore || job.failed) {
        release_buffer(buf);
      } else {
        std::lock_guard<std::mutex> lock(mutex_);
        buf.state = Buffer::kWorker;
        cv_.notify_one();
      }
    }
    // Slices the worker finished (a restore's reads, a spill's writes). A
    // read an abandoned op's worker finished late belongs to no job.
    std::vector<Buffer*> ready;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!job.why.empty() && !job.failed) job.failed = true;
      for (Buffer& buf : buffers_)
        if (buf.state == Buffer::kReady) ready.push_back(&buf);
    }
    for (Buffer* buf : ready) {
      progressed = true;
      if (job.restore && !job.failed && buf->job_seq == job.seq) {
        issue_restore_slice(job, *buf);
      } else {
        release_buffer(*buf);
      }
    }
    // The next slices: a spill gathers into free buffers; a restore hands
    // free buffers to the worker to read into.
    if (!job.failed) {
      for (Buffer& buf : buffers_) {
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (buf.state != Buffer::kFree || job.next_slice >= job.slices) continue;
        }
        progressed = true;
        if (job.restore) {
          std::lock_guard<std::mutex> lock(mutex_);
          buf.slice = job.next_slice++;
          buf.job_seq = job.seq;
          buf.state = Buffer::kWorker;
          cv_.notify_one();
        } else {
          issue_spill_slice(job, buf, job.next_slice++);
        }
      }
    }
    if (progressed) {
      job.progressed = now;
      job.next_stall_note_s = 30.0;
    }
    // Done: every slice issued and every buffer back, or failed with the
    // buffers quiet (no device work in flight, no worker on them) — an
    // abandoned op's buffers with the worker count as quiet: the job is
    // over for them, the worker frees them when its call returns.
    bool quiet = true;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (const Buffer& buf : buffers_)
        quiet = quiet && (buf.state == Buffer::kFree ||
                          (buf.state == Buffer::kWorker && (job.abandoned || buf.job_seq != job.seq)));
    }
    if (!quiet) return;
    if (!job.failed && job.next_slice < job.slices) return;
    finish_job();
  }

  std::vector<sched::SchedulerEngine::DiskCompletion> poll() {
    std::vector<sched::SchedulerEngine::DiskCompletion> out;
    out.swap(completions_);
    return out;
  }

  sched::SchedulerEngine::DiskEngineStats stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    sched::SchedulerEngine::DiskEngineStats s = stats_;
    s.pending = static_cast<int64_t>(jobs_.size()) + (active_ ? 1 : 0);
    return s;
  }

 private:
  struct Job {
    uint64_t op = 0;
    bool restore = false;
    int slot = -1;
    int64_t blob_page = -1;
    std::vector<std::pair<int32_t, int64_t>> blocks;  // (physical block, page)
    sched::PrefixTokens ids;  // spill: the entry's token ids, written behind the blob
    int64_t ids_page = -1;
    int64_t ids_pages = 0;
    int64_t block_slices = 0;  // ceil(blocks / per_chunk)
    int64_t blob_slices = 0;
    int64_t slices = 0;        // block slices + blob slices (+ ids slices on a spill)
    int64_t next_slice = 0;
    bool failed = false;
    bool abandoned = false;  // failed by the timeout: its buffers with the worker are the worker's to free
    uint64_t seq = 0;        // the job's number: a buffer carries the one it serves
    std::string why;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point progressed;  // the last slice issued or returned
    double next_stall_note_s = 30.0;  // the next stall length the pump reports at
  };
  // A staging buffer's state machine. Spill: kFree -> kDevice (gather +
  // D2H on the model stream) -> kWorker (writing) -> kFree. Restore: kFree
  // -> kWorker (reading) -> kReady -> kDevice (H2D + scatter) -> kFree.
  struct Buffer {
    enum State { kFree, kDevice, kWorker, kReady };
    State state = kFree;
    int64_t slice = -1;
    uint64_t job_seq = 0;  // the job the slice belongs to (the worker returns a stale one unused)
    void* device = nullptr;
    void* pinned = nullptr;
    CopySegment* d_segs = nullptr;
    CopySegment* h_segs = nullptr;
    cudaEvent_t done = nullptr;
  };

  // A slice's records: block slices first, then the blob's page runs,
  // then (a spill) the token ids' pages, host bytes with no device work.
  struct Slice {
    enum Kind { kBlock, kBlob, kIds };
    Kind kind = kBlock;
    int64_t first = 0;   // first block index, or first page offset in the run
    int64_t count = 0;   // records in the slice
  };
  Slice slice_of(const Job& job, int64_t s) const {
    Slice out;
    if (s < job.block_slices) {
      out.kind = Slice::kBlock;
      out.first = s * per_chunk_;
      out.count = std::min<int64_t>(per_chunk_, static_cast<int64_t>(job.blocks.size()) - out.first);
    } else if (s < job.block_slices + job.blob_slices) {
      out.kind = Slice::kBlob;
      out.first = (s - job.block_slices) * per_chunk_;
      out.count = std::min<int64_t>(per_chunk_, blob_pages_ - out.first);
    } else {
      out.kind = Slice::kIds;
      out.first = (s - job.block_slices - job.blob_slices) * per_chunk_;
      out.count = std::min<int64_t>(per_chunk_, job.ids_pages - out.first);
    }
    return out;
  }

  void check_pages(int64_t blob_page, const std::vector<int64_t>& pages, int64_t partial_page) const {
    const auto bad = [&](int64_t page) { return page < 0 || page >= pages_; };
    if (bad(blob_page) || blob_page + blob_pages_ > pages_)
      throw std::invalid_argument("NvmeTier: the blob's pages are outside the slab");
    for (const int64_t page : pages)
      if (page >= 0 && bad(page)) throw std::invalid_argument("NvmeTier: a block's page is outside the slab");
    if (partial_page >= 0 && bad(partial_page))
      throw std::invalid_argument("NvmeTier: the partial block's page is outside the slab");
  }
  void check_pages(const Job& job) const {
    std::vector<int64_t> pages;
    pages.reserve(job.blocks.size());
    for (const auto& [block, page] : job.blocks) {
      (void)block;
      pages.push_back(page);
    }
    check_pages(job.blob_page, pages, -1);
  }

  void open_slab() {
    namespace fs = std::filesystem;
    const fs::path slab(cfg_.slab_path);
    const fs::path dir = slab.parent_path();
    crc_path_ = (dir / ("rank" + std::to_string(cfg_.rank) + ".crc")).string();
    // This rank's: the scheduler's bytes are the world's, the digests
    // behind them this rank's, so ranks sharing a directory (one host, a
    // shared filesystem) never overwrite each other's.
    index_path_ = (dir / ("rank" + std::to_string(cfg_.rank) + ".index")).string();
    // Other ranks' slabs beside this one, and other bindings' directories
    // beside this one (another model or configuration served from this
    // node) — nobody's to reclaim now; name them and their size so the
    // operator can.
    {
      std::error_code ec;
      const std::string own = slab.filename().string();
      size_t stale_bytes = 0;
      std::string stale;
      for (const auto& entry : fs::directory_iterator(dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (name == own || name.rfind("rank", 0) != 0 || entry.path().extension() != ".slab") continue;
        if (!entry.is_regular_file(ec)) continue;
        stale_bytes += static_cast<size_t>(entry.file_size(ec));
        stale += (stale.empty() ? "" : ", ") + name;
      }
      for (const auto& sibling : fs::directory_iterator(dir.parent_path(), ec)) {
        if (!sibling.is_directory(ec) || sibling.path() == dir) continue;
        size_t bytes = 0;
        for (const auto& entry : fs::directory_iterator(sibling.path(), ec))
          if (entry.is_regular_file(ec) && entry.path().extension() == ".slab") bytes += static_cast<size_t>(entry.file_size(ec));
        if (bytes == 0) continue;
        stale_bytes += bytes;
        stale += (stale.empty() ? "" : ", ") + sibling.path().filename().string() + "/";
      }
      if (!stale.empty())
        DGPP_LOG_WARN("rank {}: NVMe cache: {} ({:.1f} GiB) beside {} belong to no rank of this deployment — "
                      "another binding's slabs or a crash's leftovers; remove them to free the disk",
                      cfg_.rank, stale, static_cast<double>(stale_bytes) / (1024.0 * 1024.0 * 1024.0), own);
    }
    // A previous run's slab for this binding: the slab of the right size,
    // its CRC table of the right size and an index written for the same
    // binding — the index becomes the candidate; the slab opens as it is.
    bool adopt = false;
    if (cfg_.persist) {
      std::error_code ec;
      const uintmax_t slab_size = fs::is_regular_file(slab, ec) ? fs::file_size(slab, ec) : 0;
      const uintmax_t crc_size = fs::is_regular_file(crc_path_, ec) ? fs::file_size(crc_path_, ec) : 0;
      if (slab_size == static_cast<uintmax_t>(pages_) * page_bytes_ &&
          crc_size == static_cast<uintmax_t>(pages_) * sizeof(uint32_t) && fs::is_regular_file(index_path_, ec)) {
        const std::vector<uint8_t> file = read_file(index_path_);
        std::vector<uint8_t> packed;
        adopt = sched::parse_nvme_index(file, cfg_.binding, &candidate_, &adopted_digests_, &packed);
        packed_candidate_ = adopt && !packed.empty();
        if (packed_candidate_) adopt = tokens_.read_checkpoint(packed, adopted_digests_.size(), adopted_ids_);
        if (!adopt) clear_candidate();
      }
    }
    if (!adopt && cfg_.require_existing)
      throw std::runtime_error("NvmeTier: explicitly selected cache is missing or its index, binding or size "
                               "does not match; existing cache left untouched: " + cfg_.slab_path);
    open_fd(adopt);
    if (adopt) {
      crc_.assign(static_cast<size_t>(pages_), 0);
      const int fd = ::open(crc_path_.c_str(), O_RDONLY | O_CLOEXEC);
      bool ok = fd >= 0;
      size_t done = 0;
      const size_t want = static_cast<size_t>(pages_) * sizeof(uint32_t);
      while (ok && done < want) {
        const ssize_t n = ::pread(fd, reinterpret_cast<uint8_t*>(crc_.data()) + done, want - done,
                                  static_cast<off_t>(done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) ok = false;
        else done += static_cast<size_t>(n);
      }
      if (fd >= 0) ::close(fd);
      if (!ok) {
        DGPP_LOG_WARN("rank {}: NVMe cache: the CRC table beside {} is unreadable; {}",
                      cfg_.rank, cfg_.slab_path, cfg_.require_existing ? "explicit reuse refused" : "the slab starts fresh");
        clear_candidate();
        recreate_slab();
      } else {
        (void)validate_candidate();  // a candidate that does not describe the slab recreates it
      }
    } else {
      fresh_files();
    }
    if (cfg_.persist) {
      crc_fd_ = ::open(crc_path_.c_str(), O_RDWR | O_CLOEXEC | (cfg_.require_existing ? 0 : O_CREAT), 0600);
      if (crc_fd_ < 0)
        throw std::runtime_error("NvmeTier: cannot open " + crc_path_ + ": " + std::strerror(errno));
    }
  }

  void write_candidate() {
    auto ids = tokens_.checkpoint(adopted_ids_);
    if (write_index_file(candidate_, adopted_digests_, &ids)) {
      candidate_pruned_ = false;
      packed_candidate_ = true;
    }
  }

  void clear_candidate() {
    packed_candidate_ = false;
    std::vector<uint8_t>().swap(candidate_);
    std::vector<uint64_t>().swap(adopted_digests_);
    std::vector<std::string>().swap(candidate_keys_);
    std::vector<sched::PrefixTokens>().swap(adopted_ids_);
  }

  // The candidate against the slab as it stands: an entry stays only when
  // its pages' CRCs still fold to the digest its commit recorded and its
  // token row is available (from the dictionary or a checked legacy run);
  // the rest are pruned. False when nothing parses: the slab starts fresh.
  bool validate_candidate() {
    sched::DiskCache::Header header;
    std::vector<sched::DiskCache::Record> records;
    if (!sched::DiskCache::parse(candidate_, &header, &records) || records.size() != adopted_digests_.size() ||
        header.pages != static_cast<uint64_t>(pages_) || header.page_bytes != page_bytes_ ||
        header.blob_pages != static_cast<uint64_t>(blob_pages_) ||
        header.block_tokens != static_cast<uint64_t>(model_->kv_block_tokens())) {
      DGPP_LOG_WARN("rank {}: NVMe cache: the index beside {} does not describe this slab; {}",
                    cfg_.rank, cfg_.slab_path, cfg_.require_existing ? "explicit reuse refused" : "the slab starts fresh");
      clear_candidate();
      recreate_slab();
      return false;
    }
    void* page = nullptr;
    if (!packed_candidate_ && ::posix_memalign(&page, kAlign, cfg_.chunk_bytes) != 0) throw std::bad_alloc();
    std::unique_ptr<void, decltype(&std::free)> aligned_page(page, &std::free);
    auto checked_rows = std::move(adopted_ids_);
    adopted_ids_.clear();
    std::vector<int64_t> ids;  // one reusable contiguous prefix for CRC-checked slab reads
    const auto geometry = sched::DiskCache::write(header, {});
    adapters::Sha256 domain;
    domain.update(cfg_.binding);
    domain.update(geometry.data(), geometry.size());
    candidate_domain_ = domain.finish();
    std::vector<sched::DiskCache::Record> kept;
    std::vector<uint64_t> kept_digests;
    int stale = 0, unreadable = 0, invalid = 0;
    for (size_t i = 0; i < records.size(); ++i) {
      const sched::DiskCache::Record& rec = records[i];
      // The record's counts against the slab before any list is built from
      // them: a corrupted ids_pages must prune the entry, not allocate.
      bool ok = rec.position > 0 &&
                ((packed_candidate_ && header.block_tokens > 0 && rec.ids_pages == 0) ||
                 1 + (static_cast<uint64_t>(rec.position) - 1) / (page_bytes_ / sizeof(int64_t)) == rec.ids_pages) &&
                rec.blob_page >= 0 && rec.blob_page < pages_ &&
                static_cast<int64_t>(rec.ids_pages) <= pages_ &&
                rec.blob_page + blob_pages_ + static_cast<int64_t>(rec.ids_pages) <= pages_ &&
                static_cast<int64_t>(rec.block_pages.size()) <= pages_ && rec.partial_page < pages_;
      std::vector<int64_t> pages;
      if (ok) pages = sched::DiskCache::record_pages(rec, blob_pages_);
      for (const int64_t p : pages) ok = ok && p >= 0 && p < pages_;
      if (!ok) ++invalid;
      if (ok && pages_digest(pages, static_cast<uint64_t>(rec.position)) != adopted_digests_[i]) {
        ok = false;
        ++stale;
      }
      ids.clear();
      if (ok && packed_candidate_) {
        ok = checked_rows[i].size() == static_cast<size_t>(rec.position);
        if (!ok) ++unreadable;
      } else if (ok) {
        const size_t want = static_cast<size_t>(rec.position);
        for (int64_t q = 0; q < rec.ids_pages && ok;) {
          const int64_t count = std::min<int64_t>(per_chunk_, rec.ids_pages - q);
          std::string why;
          ok = transfer_pages(true, rec.blob_page + blob_pages_ + q, count,
                              static_cast<uint8_t*>(aligned_page.get()), &why);
          if (ok) {
            const auto* first = static_cast<const int64_t*>(aligned_page.get());
            const size_t n = std::min(count * page_bytes_ / sizeof(int64_t), want - ids.size());
            ids.insert(ids.end(), first, first + n);
          }
          q += count;
        }
        if (ok && ids.size() < want) ok = false;
        if (!ok) ++unreadable;
      }
      if (!ok) continue;
      auto tokens = packed_candidate_ ? std::move(checked_rows[i]) : tokens_.intern(ids);
      candidate_keys_.push_back(sched::DiskCache::entry_fingerprint(header, rec, tokens));
      adopted_ids_.push_back(std::move(tokens));
      kept.push_back(std::move(records[i]));
      kept_digests.push_back(adopted_digests_[i]);
    }
    candidate_pruned_ = kept.size() != records.size();
    if (candidate_pruned_) candidate_ = sched::DiskCache::write(header, kept);
    adopted_digests_ = std::move(kept_digests);
    DGPP_LOG_INFO("rank {}: NVMe cache: a previous run's index for this binding is the candidate — {} entries kept, "
                  "{} pruned (their pages hold other bytes now), {} unreadable, {} outside the slab",
                  cfg_.rank, kept.size(), stale, unreadable, invalid);
    return true;
  }

  static std::vector<uint8_t> read_file(const std::string& path) {
    std::vector<uint8_t> out;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return out;
    uint8_t buf[65536];
    for (;;) {
      const ssize_t n = ::read(fd, buf, sizeof buf);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) break;
      out.insert(out.end(), buf, buf + n);
    }
    ::close(fd);
    return out;
  }

  // The slab's descriptor: direct I/O first (the page cache would grow
  // into the memory the model plans on); RAM-backed storage and filesystems
  // that refuse it require the explicit test allowance. A fresh slab is
  // truncated and its whole capacity claimed now (unwritten extents): a
  // full disk is a startup error, never a torn write later.
  void open_fd(bool keep_contents) {
    if (fd_ >= 0 && !keep_contents) {
      // A recreation on the descriptor already held: the contents go, the
      // lock stays — a duplicate deployment finds no gap to take it in.
      if (::ftruncate(fd_, 0) != 0)
        throw std::runtime_error("NvmeTier: cannot truncate " + cfg_.slab_path + ": " + std::strerror(errno));
      size_slab();
      return;
    }
    if (fd_ >= 0) ::close(fd_);
    const int flags = O_RDWR | O_CLOEXEC | (cfg_.require_existing ? 0 : O_CREAT);
    fd_ = ::open(cfg_.slab_path.c_str(), flags | O_DIRECT, 0600);
    direct_ = fd_ >= 0;
    if (fd_ < 0 && errno == EINVAL) fd_ = ::open(cfg_.slab_path.c_str(), flags, 0600);
    if (fd_ < 0)
      throw std::runtime_error("NvmeTier: cannot create " + cfg_.slab_path + ": " + std::strerror(errno));
    const auto storage = inspect_cache_storage_fd(fd_);
    if (const auto error = check_cache_storage(storage, cfg_.required_mount, cfg_.allow_buffered); !error.empty()) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("NvmeTier: " + error);
    }
    // Modern tmpfs can accept O_DIRECT while still keeping all bytes in RAM.
    if (storage.ram_backed) direct_ = false;
    if (!direct_ && !cfg_.allow_buffered) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("NvmeTier: " + cfg_.slab_path +
                               " refuses direct I/O (the filesystem buffers it, and the page cache would grow into "
                               "the memory the model plans on): put nvme_cache.path on a local filesystem, or set "
                               "nvme_cache.allow_buffered");
    }
    if (keep_contents) return;
    // Opening with O_TRUNC would destroy another world's slab before the
    // advisory lock can refuse us. Clear it only after acquiring ownership.
    if (::ftruncate(fd_, 0) != 0) {
      const int err = errno;
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("NvmeTier: cannot truncate " + cfg_.slab_path + ": " +
                               std::strerror(err));
    }
    size_slab();
  }
  // The whole capacity claimed now (unwritten extents): a full disk is a
  // startup error, never a torn write later.
  void size_slab() {
    const off_t bytes = static_cast<off_t>(static_cast<size_t>(pages_) * page_bytes_);
    // posix_fallocate can emulate unsupported NFS allocation by writing one
    // byte per block. Only attempt native allocation on the serving path.
    if (::fallocate(fd_, 0, 0, bytes) != 0) {
      const int err = errno;
      const bool unsupported = err == EOPNOTSUPP || err == ENOSYS;
      if (!unsupported || ::ftruncate(fd_, bytes) != 0) {
        const int failure = unsupported ? errno : err;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("NvmeTier: cannot size " + cfg_.slab_path + " to " + std::to_string(bytes) +
                                 " bytes: " + std::strerror(failure));
      }
      DGPP_LOG_WARN("rank {}: NVMe cache: the filesystem cannot preallocate {} ({}); the slab is sparse and a "
                    "full disk would fail a spill instead",
                    cfg_.rank, cfg_.slab_path, std::strerror(err));
    }
  }
  // A fresh slab's files: no index, a zeroed CRC table (sparse).
  void fresh_files() {
    crc_.assign(static_cast<size_t>(pages_), 0);
    ::unlink(index_path_.c_str());
    ::unlink((index_path_ + ".tmp").c_str());
    if (!cfg_.persist) {
      ::unlink(crc_path_.c_str());
      return;
    }
    const int fd = ::open(crc_path_.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0 || ::ftruncate(fd, static_cast<off_t>(static_cast<size_t>(pages_) * sizeof(uint32_t))) != 0)
      throw std::runtime_error("NvmeTier: cannot create " + crc_path_ + ": " + std::strerror(errno));
    ::close(fd);
  }
  void recreate_slab() {
    if (cfg_.require_existing)
      throw std::runtime_error("NvmeTier: explicitly selected cache failed validation or world agreement; "
                               "existing cache left untouched: " + cfg_.slab_path);
    open_fd(/*keep_contents=*/false);
    fresh_files();
  }

  void start_job() {
    // The job is whole before the worker can see it: a buffer abandoned to
    // the worker by an earlier op keeps the worker reading `active_` under
    // the lock at any time, so the publication is under the lock too.
    Job job = std::move(jobs_.front());
    jobs_.pop_front();
    job.seq = ++job_seq_;
    job.block_slices = (static_cast<int64_t>(job.blocks.size()) + per_chunk_ - 1) / per_chunk_;
    job.blob_slices = job.blob_page < 0 ? 0 : (blob_pages_ + per_chunk_ - 1) / per_chunk_;
    const int64_t ids_slices = job.restore ? 0 : (job.ids_pages + per_chunk_ - 1) / per_chunk_;
    job.slices = job.block_slices + job.blob_slices + ids_slices;
    job.next_slice = 0;
    job.started = std::chrono::steady_clock::now();
    job.progressed = job.started;
    std::lock_guard<std::mutex> lock(mutex_);
    // A buffer with the worker on an abandoned op: the worker is inside
    // that call and nothing can move until it returns, which may be never
    // — the op fails now (a spill's entry stays in memory; a restore
    // queued before the stall is a cold miss) instead of waiting out the
    // timeout too.
    bool stuck = false;
    for (const Buffer& buf : buffers_) stuck = stuck || buf.state == Buffer::kWorker;
    if (stuck) {
      job.failed = true;
      job.abandoned = true;
      job.why = "the file worker is stuck in an earlier op's I/O";
    }
    active_ = std::move(job);
  }

  void finish_job() {
    Job& job = *active_;
    const bool ok = !job.failed;
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job.started).count();
    if (!ok)
      DGPP_LOG_ERROR("rank {}: NVMe cache {} op {} failed: {}", cfg_.rank, job.restore ? "restore" : "spill", job.op,
                     job.why);
    else
      DGPP_LOG_INFO("rank {}: NVMe cache {} op {} done in {:.1f} ms ({} blocks, {:.1f} MiB)", cfg_.rank,
                    job.restore ? "restore" : "spill", job.op, ms, job.blocks.size(),
                    static_cast<double>((job.blocks.size() + static_cast<size_t>(job.blob_page < 0 ? 0 : blob_pages_) +
                                         static_cast<size_t>(job.ids_pages)) * page_bytes_) /
                        (1024.0 * 1024.0));
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (job.restore) {
        ++stats_.restores;
        stats_.restore_ms += ms;
      } else {
        ++stats_.spills;
        stats_.spill_ms += ms;
      }
      if (!ok) ++stats_.failures;
    }
    completions_.push_back({job.op, ok});
    std::lock_guard<std::mutex> lock(mutex_);
    active_.reset();
  }

  void release_buffer(Buffer& buf) {
    std::lock_guard<std::mutex> lock(mutex_);
    buf.state = Buffer::kFree;
    buf.slice = -1;
  }

  // A spill slice: the blocks' planes gathered into the device buffer as
  // contiguous records (or the blob's run copied), then to the pinned
  // buffer; the worker writes it once the event lands.
  void issue_spill_slice(Job& job, Buffer& buf, int64_t s) {
    const Slice sl = slice_of(job, s);
    if (sl.kind == Slice::kIds) {
      // Host bytes: into the pinned buffer and to the worker, no event.
      const size_t total = job.ids.size() * sizeof(int64_t);
      const size_t offset = static_cast<size_t>(sl.first) * page_bytes_;
      const size_t bytes = std::min(static_cast<size_t>(sl.count) * page_bytes_, total - offset);
      job.ids.copy_to(offset / sizeof(int64_t), {static_cast<int64_t*>(buf.pinned), bytes / sizeof(int64_t)});
      std::lock_guard<std::mutex> lock(mutex_);
      buf.slice = s;
      buf.job_seq = job.seq;
      buf.state = Buffer::kWorker;
      cv_.notify_one();
      return;
    }
    cudaStream_t stream = model_->stream();
    if (sl.kind == Slice::kBlob) {
      const uint8_t* blob = static_cast<const uint8_t*>(arena_->slot_data(job.slot));
      const size_t offset = static_cast<size_t>(sl.first) * page_bytes_;
      const size_t bytes = std::min(static_cast<size_t>(sl.count) * page_bytes_, blob_bytes_ - offset);
      DGPP_CUDA_OK(cudaMemcpyAsync(buf.pinned, blob + offset, bytes, cudaMemcpyDeviceToHost, stream));
    } else {
      size_t ns = 0;
      for (int64_t j = 0; j < sl.count; ++j) {
        const int32_t block = job.blocks[static_cast<size_t>(sl.first + j)].first;
        uint8_t* record = static_cast<uint8_t*>(buf.device) + static_cast<size_t>(j) * page_bytes_;
        for (size_t p = 0; p < planes_.size(); ++p) {
          buf.h_segs[ns].src = planes_[p].base + static_cast<size_t>(block) * planes_[p].block_bytes;
          buf.h_segs[ns].dst = record + plane_off_[p];
          buf.h_segs[ns].bytes = planes_[p].block_bytes;
          ++ns;
        }
      }
      DGPP_CUDA_OK(cudaMemcpyAsync(buf.d_segs, buf.h_segs, ns * sizeof(CopySegment), cudaMemcpyHostToDevice, stream));
      segment_copy(buf.d_segs, static_cast<int>(ns), stream);
      DGPP_CUDA_OK(cudaMemcpyAsync(buf.pinned, buf.device, static_cast<size_t>(sl.count) * page_bytes_,
                                   cudaMemcpyDeviceToHost, stream));
    }
    DGPP_CUDA_OK(cudaEventRecord(buf.done, stream));
    std::lock_guard<std::mutex> lock(mutex_);
    buf.slice = s;
    buf.job_seq = job.seq;
    buf.state = Buffer::kDevice;
  }

  // A restore slice the worker read: to the device, then each record's
  // planes into its block (or the blob's run into the arena slot).
  void issue_restore_slice(Job& job, Buffer& buf) {
    const Slice sl = slice_of(job, buf.slice);
    cudaStream_t stream = model_->stream();
    if (sl.kind == Slice::kBlob) {
      uint8_t* blob = static_cast<uint8_t*>(arena_->slot_data_mutable(job.slot));
      const size_t offset = static_cast<size_t>(sl.first) * page_bytes_;
      const size_t bytes = std::min(static_cast<size_t>(sl.count) * page_bytes_, blob_bytes_ - offset);
      DGPP_CUDA_OK(cudaMemcpyAsync(blob + offset, buf.pinned, bytes, cudaMemcpyHostToDevice, stream));
    } else {
      DGPP_CUDA_OK(cudaMemcpyAsync(buf.device, buf.pinned, static_cast<size_t>(sl.count) * page_bytes_,
                                   cudaMemcpyHostToDevice, stream));
      size_t ns = 0;
      for (int64_t j = 0; j < sl.count; ++j) {
        const int32_t block = job.blocks[static_cast<size_t>(sl.first + j)].first;
        const uint8_t* record = static_cast<const uint8_t*>(buf.device) + static_cast<size_t>(j) * page_bytes_;
        for (size_t p = 0; p < planes_.size(); ++p) {
          buf.h_segs[ns].src = record + plane_off_[p];
          buf.h_segs[ns].dst = planes_[p].base + static_cast<size_t>(block) * planes_[p].block_bytes;
          buf.h_segs[ns].bytes = planes_[p].block_bytes;
          ++ns;
        }
      }
      DGPP_CUDA_OK(cudaMemcpyAsync(buf.d_segs, buf.h_segs, ns * sizeof(CopySegment), cudaMemcpyHostToDevice, stream));
      segment_copy(buf.d_segs, static_cast<int>(ns), stream);
    }
    DGPP_CUDA_OK(cudaEventRecord(buf.done, stream));
    std::lock_guard<std::mutex> lock(mutex_);
    buf.state = Buffer::kDevice;
  }

  // ---- the file worker: pinned staging <-> the slab, the files beside it --
  void worker() {
    for (;;) {
      Buffer* buf = nullptr;
      bool restore = false;
      uint64_t seq = 0;
      std::vector<int64_t> pages;  // the slice's pages, taken under the lock: the job may end before the I/O does
      std::vector<uint8_t> index;
      std::vector<uint64_t> digests;
      bool write_index = false;
      std::optional<sched::PrefixTokenCheckpoint> token_image;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] {
          if (stop_ || has_pending_index_) return true;
          for (Buffer& b : buffers_)
            if (b.state == Buffer::kWorker) return true;
          return false;
        });
        for (Buffer& b : buffers_)
          if (b.state == Buffer::kWorker && buf == nullptr) buf = &b;
        if (has_pending_index_ && buf == nullptr) {
          token_image.swap(pending_tokens_);
          index.swap(pending_index_);
          digests.swap(pending_digests_);
          has_pending_index_ = false;
          write_index = true;
        }
        if (stop_ && buf == nullptr) {
          lock.unlock();
          if (write_index) write_index_file(index, digests, token_image ? &*token_image : nullptr);  // the last committed index lands before exit
          return;
        }
        if (buf != nullptr) {
          // A buffer whose job is over (abandoned by the timeout before the
          // worker reached it) goes back unused.
          if (!active_ || active_->seq != buf->job_seq) {
            buf->state = Buffer::kFree;
            buf->slice = -1;
            continue;
          }
          const Job& job = *active_;
          restore = job.restore;
          seq = job.seq;
          const Slice sl = slice_of(job, buf->slice);
          for (int64_t j = 0; j < sl.count; ++j)
            pages.push_back(sl.kind == Slice::kBlock ? job.blocks[static_cast<size_t>(sl.first + j)].second
                            : sl.kind == Slice::kBlob ? job.blob_page + sl.first + j
                                                      : job.ids_page + sl.first + j);
        }
      }
      if (write_index) {
        write_index_file(index, digests, token_image ? &*token_image : nullptr);
        continue;
      }
      std::string why;
      bool ok = true;
      for (size_t first = 0; first < pages.size() && ok;) {
        size_t end = first + 1;
        while (end < pages.size() && pages[end] == pages[end - 1] + 1) ++end;
        auto* buf_start = static_cast<uint8_t*>(buf->pinned) + first * page_bytes_;
        ok = transfer_pages(restore, pages[first], end - first, buf_start, &why);
        first = end;
      }
      if (ok && !restore && crc_fd_ >= 0) ok = write_crc_entries(pages, &why);
      std::lock_guard<std::mutex> lock(mutex_);
      // The job may have ended (abandoned) while the I/O ran: its buffer
      // is free again and its outcome nobody's.
      if (!active_ || active_->seq != seq) {
        buf->state = Buffer::kFree;
        buf->slice = -1;
        continue;
      }
      if (!ok && active_->why.empty()) active_->why = why;
      // A finished read is the pump's to scatter; a finished write frees
      // the buffer; a failure frees it either way.
      buf->state = ok && restore ? Buffer::kReady : Buffer::kFree;
      if (!ok || !restore) buf->slice = -1;
    }
  }

  bool write_crc_entries(const std::vector<int64_t>& pages, std::string* why) {
    for (size_t first = 0; first < pages.size();) {
      size_t end = first + 1;
      while (end < pages.size() && pages[end] == pages[end - 1] + 1) ++end;
      size_t bytes = (end - first) * sizeof(uint32_t);
      const int64_t page = pages[first];
      const char* data = reinterpret_cast<const char*>(&crc_[static_cast<size_t>(page)]);
      off_t off = static_cast<off_t>(page * sizeof(uint32_t));
      while (bytes > 0) {
        const ssize_t n = ::pwrite(crc_fd_, data, bytes, off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
          *why = "write of page checksums: " + std::string(n == 0 ? "short write" : std::strerror(errno));
          return false;
        }
        bytes -= static_cast<size_t>(n);
        data += n;
        off += n;
      }
      first = end;
    }
    if (::fdatasync(crc_fd_) != 0) {
      *why = std::string("sync of the CRC table: ") + std::strerror(errno);
      return false;
    }
    return true;
  }

  // The index file: magic, the binding, the scheduler's bytes — written
  // whole to a sibling and renamed over the old one, so a reader sees one
  // or the other, never a torn file.
  bool write_index_file(const std::vector<uint8_t>& bytes, const std::vector<uint64_t>& digests,
                        const sched::PrefixTokenCheckpoint* ids) {
    std::vector<uint8_t> out;
    try {
      out = sched::write_nvme_index(cfg_.binding, bytes, digests, ids);
    } catch (const std::exception& e) {
      DGPP_LOG_WARN("rank {}: NVMe cache: cannot encode {}: {}", cfg_.rank, index_path_, e.what());
      return false;
    }
    const std::string tmp = index_path_ + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
      DGPP_LOG_WARN("rank {}: NVMe cache: cannot write {}: {}", cfg_.rank, tmp, std::strerror(errno));
      return false;
    }
    size_t done = 0;
    bool ok = true;
    while (ok && done < out.size()) {
      const ssize_t w = ::write(fd, out.data() + done, out.size() - done);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) ok = false;
      else done += static_cast<size_t>(w);
    }
    ok = ok && ::fdatasync(fd) == 0;
    ::close(fd);
    ok = ok && ::rename(tmp.c_str(), index_path_.c_str()) == 0;
    if (!ok)
      DGPP_LOG_WARN("rank {}: NVMe cache: the index did not reach {}: {}", cfg_.rank, index_path_,
                    std::strerror(errno));
    return ok;
  }

  // The test hook: a delay or a failure injected before the call.
  bool hook(bool write, int64_t page, std::string* why) {
    if (!cfg_.io_hook) return true;
    const int r = cfg_.io_hook(write, page);
    if (r < 0) {
      *why = std::string("injected failure on the ") + (write ? "write" : "read") + " of page " + std::to_string(page);
      return false;
    }
    if (r > 0) std::this_thread::sleep_for(std::chrono::milliseconds(r));
    return true;
  }
  bool transfer_pages(bool read, int64_t first, size_t count, uint8_t* data, std::string* why) {
    for (size_t i = 0; i < count; ++i)
      if (!hook(!read, first + static_cast<int64_t>(i), why)) return false;
    const size_t bytes = count * page_bytes_;
    size_t done = 0;
    const off_t base = static_cast<off_t>(first) * static_cast<off_t>(page_bytes_);
    while (done < bytes) {
      const off_t offset = base + static_cast<off_t>(done);
      const ssize_t n = read ? ::pread(fd_, data + done, bytes - done, offset)
                             : ::pwrite(fd_, data + done, bytes - done, offset);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        *why = std::string(read ? "read" : "write") + " at page " + std::to_string(first) + ": " +
               (n == 0 ? "short transfer" : std::strerror(errno));
        return false;
      }
      done += static_cast<size_t>(n);
    }
    for (size_t i = 0; i < count; ++i) {
      const auto page = static_cast<size_t>(first) + i;
      const uint32_t checksum = crc32c(data + i * page_bytes_, page_bytes_);
      if (read && checksum != crc_[page]) {
        *why = "checksum mismatch on page " + std::to_string(page);
        return false;
      }
      if (!read) crc_[page] = checksum;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    (read ? stats_.bytes_read : stats_.bytes_written) += static_cast<int64_t>(bytes);
    return true;
  }

  Model* model_ = nullptr;
  PrefixArena<Model>* arena_ = nullptr;
  Config cfg_;
  sched::PrefixTokenStore tokens_;
  std::vector<CachePlane> planes_;
  std::vector<size_t> plane_off_;
  size_t block_bytes_ = 0;
  size_t page_bytes_ = 0;
  size_t blob_bytes_ = 0;
  int64_t blob_pages_ = 0;
  int64_t pages_ = 0;
  int64_t per_chunk_ = 0;
  SlabOwner owner_;
  int fd_ = -1;
  int crc_fd_ = -1;            // the CRC table beside the slab (persist)
  std::string crc_path_, index_path_;
  std::vector<uint8_t> candidate_;  // a previous run's index for this binding, until adopted or refused
  bool packed_candidate_ = false;
  bool candidate_pruned_ = false;  // persist local validation drops after world agreement
  std::string candidate_domain_;
  std::vector<std::string> candidate_keys_;
  std::vector<uint64_t> adopted_digests_;  // its entries' content digests, in its order
  std::vector<sched::PrefixTokens> adopted_ids_;  // Same record order as the fingerprints and local digests.
  std::optional<sched::PrefixTokenCheckpoint> pending_tokens_;
  std::vector<uint8_t> pending_index_;  // the worker's next index write
  std::vector<uint64_t> pending_digests_;
  bool has_pending_index_ = false;
  uint64_t job_seq_ = 0;
  bool direct_ = false;
  std::array<Buffer, kBuffers> buffers_;
  std::vector<uint32_t> crc_;  // per page: the worker's alone
  // The jobs (the engine thread's), the active one and the completions:
  // the worker touches only the buffers' states and the job's failure
  // note, under the mutex.
  std::deque<Job> jobs_;
  std::optional<Job> active_;
  std::vector<sched::SchedulerEngine::DiskCompletion> completions_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  sched::SchedulerEngine::DiskEngineStats stats_;
  bool stop_ = false;
  std::thread worker_;
};

}  // namespace dgpp
