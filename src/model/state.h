#pragma once

// Persistent per-sequence device state: GDN recurrent/conv state and verify records, the QSA
// paged KV caches and indexer state (12 main layers + the MTP layer), and the PLE conv state.
#include "core/arena.h"
#include "core/host_memory.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace qwengine::model {

// QSA cache index: main QSA layers 0..9 (layer / 4), MTP = 10.
inline constexpr int32_t kQsaCaches = 11;
inline constexpr int32_t kMtpCache = 10;

struct StateOptions {
  int32_t max_context = 131072;  // tokens (rounded up to whole 64-token pages)
  kernels::QsaKvFormat kv_format = kernels::QsaKvFormat::K8V8;
  bool has_mtp = true;
  bool has_dflash = false;
  // 0 = full KV cache resident in VRAM (contiguous); >0 = dynamic GPU page pool of this many
  // 64-token pages per QSA layer backed by lazy mapped pinned host RAM.
  int32_t gpu_kv_pages = 0;
};

struct QsaLayerState {
  kernels::QsaKvCache kv;
  __nv_bfloat16* ring = nullptr;        // [16][128]
  __nv_bfloat16* block_keys = nullptr;  // [capacity / 4][128]
};

// A position-major plane of the state: tokens < n occupy its first
// ceil(n / 64) * 64 * bytes_per_token bytes.
struct PositionRegion {
  std::size_t offset = 0;  // from the start of the state allocation
  std::size_t bytes = 0;
  std::size_t bytes_per_token = 0;
};

class ModelState {
 public:
  static std::size_t device_bytes(const StateOptions& options);
  // Device bytes excluding QSA KV page storage (used to size dynamic GPU KV pool).
  static std::size_t non_kv_device_bytes(const StateOptions& options);
  // Every KV plane and indexer block-key array (address order).
  static std::vector<PositionRegion> position_regions(const StateOptions& options);

  // `memory`: device_bytes(options) zero-filled, 256-byte aligned device bytes owned by the caller;
  // null allocates them.
  explicit ModelState(const StateOptions& options, void* memory = nullptr);
  ModelState(const ModelState&) = delete;
  ModelState& operator=(const ModelState&) = delete;

  // New sequence: zeroes everything outside position_regions (those are written before they
  // are read, and their tails may hold elastic expert slots). GDN step control: source =
  // destination = slot 0.
  void reset(cudaStream_t stream);

  [[nodiscard]] int32_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] int32_t max_blocks() const noexcept { return capacity_ / 4; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] kernels::QsaKvFormat kv_format() const noexcept { return options_.kv_format; }
  [[nodiscard]] bool is_kv_paged() const noexcept { return paged_; }
  [[nodiscard]] int32_t gpu_kv_pages() const noexcept { return gpu_kv_pages_; }
  [[nodiscard]] std::size_t host_kv_bytes() const noexcept;
  [[nodiscard]] std::uint64_t kv_evictions() const noexcept { return evictions_; }
  [[nodiscard]] std::uint64_t kv_promotions() const noexcept { return promotions_; }

  // Paged KV hooks (no-ops when !is_kv_paged()):
  // Ensures pages overlapping [begin_pos, end_pos) are backed by host RAM and resident in GPU slots.
  void prepare_pages(int32_t begin_pos, int32_t end_pos, cudaStream_t stream);
  // Promotes any host-resident pages touched by qsa_attention back into VRAM slots via Clock LRU.
  void promote_missed_pages(int32_t current_end_pos, cudaStream_t stream);
  // Clears `written` tracking for logical pages strictly above `position`.
  void on_rewind(int32_t position);

  // GDN: one state slot (the verify fold commits in place, source == destination).
  [[nodiscard]] const kernels::GdnStatePool& gdn_pool() const noexcept { return gdn_pool_; }
  [[nodiscard]] const kernels::GdnRecords& gdn_records() const noexcept { return gdn_records_; }
  [[nodiscard]] kernels::GdnStepControl* gdn_control() const noexcept { return gdn_control_; }
  [[nodiscard]] float* gdn_recurrent(int32_t gdn_layer) const;
  [[nodiscard]] __nv_bfloat16* gdn_conv(int32_t gdn_layer) const;

  [[nodiscard]] const QsaLayerState& qsa(int32_t cache) const { return qsa_.at(std::size_t(cache)); }

  // PLE conv state bf16 [9][10240] (oldest first).
  [[nodiscard]] __nv_bfloat16* ple_conv_state() const noexcept { return ple_state_; }

  // DFlash2 sliding-window KV ring buffers (BF16 [ring_cap][256] per layer).
  [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }
  [[nodiscard]] __nv_bfloat16* dflash_k_ring(int32_t layer) const {
    return dflash_k_.at(std::size_t(layer));
  }
  [[nodiscard]] __nv_bfloat16* dflash_v_ring(int32_t layer) const {
    return dflash_v_.at(std::size_t(layer));
  }

  // Raw device regions for session snapshots: (pointer, bytes) of everything that is not
  // position-addressed (GDN state image, PLE state, indexer rings, DFlash2 KV ring).
  struct Region {
    void* data;
    std::size_t bytes;
  };
  [[nodiscard]] std::vector<Region> snapshot_regions() const;

 private:
  StateOptions options_;
  int32_t capacity_ = 0;
  int32_t num_qsa_caches_ = kQsaCaches;
  DeviceBuffer buffer_;  // when the state owns its memory
  unsigned char* base_ = nullptr;
  std::size_t bytes_ = 0;
  kernels::GdnStatePool gdn_pool_{};
  kernels::GdnRecords gdn_records_{};
  kernels::GdnStepControl* gdn_control_ = nullptr;
  std::array<QsaLayerState, kQsaCaches> qsa_{};
  __nv_bfloat16* ple_state_ = nullptr;
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_k_{};
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_v_{};
  unsigned char* dflash_ring_base_ = nullptr;
  std::size_t dflash_ring_bytes_ = 0;
  std::size_t gdn_pool_bytes_ = 0;

  // Dynamic host-paged KV state (active only when paged_ == true).
  bool paged_ = false;
  int32_t total_pages_ = 0;
  int32_t gpu_kv_pages_ = 0;
  std::size_t page_bytes_ = 0;
  int32_t host_allocated_pages_ = 0;
  std::uint64_t evictions_ = 0;
  std::uint64_t promotions_ = 0;
  bool any_evicted_to_host_ = false;

  struct GpuSlot {
    int32_t logical_page = -1;
    bool dirty = false;
    bool ref = false;
  };
  struct LogicalPage {
    int32_t gpu_slot = -1;
    bool written = false;
  };
  struct LayerPaging {
    std::uint8_t* gpu_pool = nullptr;
    std::uint8_t** page_ptrs_dev = nullptr;
    std::uint32_t* miss_queued_dev = nullptr;
    std::int32_t* miss_list_dev = nullptr;
    std::uint8_t** page_ptrs_host = nullptr;
    std::int32_t* miss_list_host = nullptr;
    std::vector<GpuSlot> gpu_slots;
    std::vector<LogicalPage> logical;
    int32_t free_cursor = 0;
    int32_t clock_hand = 0;
  };
  std::array<LayerPaging, kQsaCaches> paging_{};
  std::uint32_t* miss_counts_dev_ = nullptr;
  std::uint32_t* miss_counts_host_ = nullptr;
  std::unique_ptr<PinnedHostBuffer> page_ptrs_staging_;
  std::unique_ptr<PinnedHostBuffer> miss_host_staging_;
  struct HostSlab {
    int32_t page_begin = 0;
    int32_t page_count = 0;
    MappedHostBuffer buf;
  };
  std::vector<HostSlab> host_slabs_;

  void ensure_host_slabs(int32_t needed_pages, cudaStream_t stream);
  std::uint8_t* host_page_cpu_ptr(int32_t layer, int32_t logical_page) const noexcept;
  std::uint8_t* host_page_dev_ptr(int32_t layer, int32_t logical_page) const noexcept;
  std::uint8_t* gpu_slot_ptr(int32_t layer, int32_t slot) const noexcept;
  int32_t pick_victim_slot(LayerPaging& lp, int32_t pin_lo, int32_t pin_hi);
  void set_page_ptr(int32_t layer, int32_t logical_page, std::uint8_t* ptr, cudaStream_t stream);
  void reset_paging_tables(cudaStream_t stream);
};

}  // namespace qwengine::model
