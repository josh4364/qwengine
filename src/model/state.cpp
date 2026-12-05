#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

constexpr int32_t kHostSlabPages = 64;        // 4096 tokens per lazy mapped host slab
constexpr int32_t kMaxPromotePerStep = 64;    // cap H2D promotions per layer per step

int32_t round_capacity(int32_t tokens) {
  if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
  const int32_t page = kernels::kQsaKvPageTokens;
  if (tokens > std::numeric_limits<int32_t>::max() - (page - 1))
    throw std::invalid_argument("max_context exceeds the page-aligned position range");
  return (tokens + page - 1) / page * page;
}

struct Layout {
  std::size_t gdn_pool = 0, gdn_records = 0, gdn_control = 0;
  int32_t num_qsa = kQsaCaches;
  bool paged = false;
  int32_t total_pages = 0;
  int32_t gpu_kv_pages = 0;
  std::size_t page_bytes = 0;
  std::array<std::size_t, kQsaCaches> kv{}, page_ptrs{}, miss_queued{}, miss_list{}, indexer{};
  std::size_t miss_counts = 0, miss_counts_bytes = 0;
  std::size_t ple = 0, dflash_ring = 0, dflash_ring_bytes = 0, total = 0;
  std::size_t gdn_pool_bytes = 0, kv_bytes = 0, page_ptrs_bytes = 0, miss_queued_bytes = 0,
              miss_list_bytes = 0, indexer_bytes = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t cap = round_capacity(o.max_context);
  const int32_t total_pages = cap / kernels::kQsaKvPageTokens;
  Layout l;
  l.num_qsa = o.has_mtp ? kQsaCaches : kMtpCache;
  l.total_pages = total_pages;
  l.page_bytes = kernels::qsa_kv_page_bytes(o.kv_format);
  l.paged = o.gpu_kv_pages > 0 && o.gpu_kv_pages < total_pages;
  l.gpu_kv_pages = l.paged ? o.gpu_kv_pages : total_pages;
  std::size_t off = 0;
  l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(1);
  l.gdn_pool = off;    off = align_up(off + l.gdn_pool_bytes);
  l.gdn_records = off; off = align_up(off + kernels::gdn_records_bytes());
  l.gdn_control = off; off = align_up(off + sizeof(kernels::GdnStepControl));
  l.kv_bytes = l.paged ? (std::size_t(l.gpu_kv_pages) * l.page_bytes)
                       : kernels::qsa_kv_layer_bytes(o.kv_format, cap);
  l.page_ptrs_bytes = l.paged ? std::size_t(total_pages) * sizeof(std::uint8_t*) : 0;
  l.miss_queued_bytes = l.paged ? std::size_t(total_pages) * sizeof(std::uint32_t) : 0;
  l.miss_list_bytes =
      l.paged ? std::size_t(kernels::kQsaMaxMissesPerStep) * sizeof(std::int32_t) : 0;
  l.miss_counts_bytes = l.paged ? std::size_t(l.num_qsa) * sizeof(std::uint32_t) : 0;
  l.indexer_bytes = kernels::indexer_state_bytes(cap);
  for (int i = 0; i < l.num_qsa; ++i) {
    const std::size_t idx = std::size_t(i);
    l.kv[idx] = off;
    off = align_up(off + l.kv_bytes);
    if (l.paged) {
      l.page_ptrs[idx] = off;
      off = align_up(off + l.page_ptrs_bytes);
      l.miss_queued[idx] = off;
      off = align_up(off + l.miss_queued_bytes);
      l.miss_list[idx] = off;
      off = align_up(off + l.miss_list_bytes);
    }
    l.indexer[idx] = off;
    off = align_up(off + l.indexer_bytes);
  }
  if (l.paged) {
    l.miss_counts = off;
    off = align_up(off + l.miss_counts_bytes);
  }
  l.ple = off; off = align_up(off + std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2);
  if (o.has_dflash) {
    const std::size_t layer_kv_bytes =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);
    l.dflash_ring = off;
    l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv_bytes;
    off = align_up(off + l.dflash_ring_bytes);
  }
  l.total = off;
  return l;
}

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) { return layout(options).total; }

std::size_t ModelState::non_kv_device_bytes(const StateOptions& options) {
  const int32_t cap = round_capacity(options.max_context);
  const int32_t total_pages = cap / kernels::kQsaKvPageTokens;
  if (total_pages <= 1) {
    const std::size_t full_kv =
        kernels::qsa_kv_layer_bytes(options.kv_format, cap) *
        std::size_t(options.has_mtp ? kQsaCaches : kMtpCache);
    return device_bytes(options) - align_up(full_kv);
  }
  StateOptions probe = options;
  probe.gpu_kv_pages = 1;
  const Layout l = layout(probe);
  return l.total - std::size_t(l.num_qsa) * align_up(l.kv_bytes);
}

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
  const Layout l = layout(options);
  const int32_t cap = round_capacity(options.max_context);
  const auto planes = kernels::qsa_kv_planes(options.kv_format, cap);
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    const std::size_t idx = std::size_t(i);
    if (l.paged) {
      if (l.kv_bytes) regions.push_back({l.kv[idx], l.kv_bytes, l.page_bytes / kernels::kQsaKvPageTokens});
      if (l.page_ptrs_bytes) regions.push_back({l.page_ptrs[idx], l.page_ptrs_bytes, 0});
      if (l.miss_queued_bytes) regions.push_back({l.miss_queued[idx], l.miss_queued_bytes, 0});
      if (l.miss_list_bytes) regions.push_back({l.miss_list[idx], l.miss_list_bytes, 0});
    } else {
      for (const auto& p : planes)
        if (p.bytes) regions.push_back({l.kv[idx] + p.offset, p.bytes, p.bytes / std::size_t(cap)});
    }
    // Block keys: one 128-wide bf16 row per 4 tokens, after the 16-entry raw-key ring.
    const std::size_t keys = std::size_t(cap / 4) * 128 * 2;
    regions.push_back({l.indexer[idx] + align_up(16 * 128 * 2), keys, keys / std::size_t(cap)});
  }
  if (l.paged && l.miss_counts_bytes) {
    regions.push_back({l.miss_counts, l.miss_counts_bytes, 0});
  }
  return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options), capacity_(round_capacity(options.max_context)) {
  const Layout l = layout(options);
  if (l.paged && memory != nullptr) {
    throw std::invalid_argument("ModelState: paged KV mode requires self-owned allocation");
  }
  bytes_ = l.total;
  paged_ = l.paged;
  total_pages_ = l.total_pages;
  gpu_kv_pages_ = l.gpu_kv_pages;
  page_bytes_ = l.page_bytes;

  if (memory) {
    base_ = static_cast<unsigned char*>(memory);
  } else {
    buffer_ = DeviceBuffer(l.total);
    buffer_.fill(0);
    base_ = static_cast<unsigned char*>(buffer_.p);
  }
  auto* base = base_;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  gdn_pool_ = kernels::gdn_state_pool_bind(base + l.gdn_pool, l.gdn_pool_bytes, 1);
  gdn_records_ = kernels::gdn_records_bind(base + l.gdn_records, kernels::gdn_records_bytes());
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  num_qsa_caches_ = l.num_qsa;

  if (paged_) {
    const std::size_t ptr_count_per_layer = std::size_t(total_pages_);
    page_ptrs_staging_ = std::make_unique<PinnedHostBuffer>(
        std::size_t(num_qsa_caches_) * ptr_count_per_layer * sizeof(std::uint8_t*));
    std::memset(page_ptrs_staging_->data(), 0, page_ptrs_staging_->size());
    const std::size_t counts_bytes = align_up(l.miss_counts_bytes);
    const std::size_t lists_bytes = std::size_t(num_qsa_caches_) * l.miss_list_bytes;
    miss_host_staging_ = std::make_unique<PinnedHostBuffer>(counts_bytes + lists_bytes);
    std::memset(miss_host_staging_->data(), 0, miss_host_staging_->size());
    auto* staging_bytes = static_cast<unsigned char*>(miss_host_staging_->data());
    miss_counts_host_ = reinterpret_cast<std::uint32_t*>(staging_bytes);
    miss_counts_dev_ = reinterpret_cast<std::uint32_t*>(base + l.miss_counts);
    auto* ptrs_cpu = static_cast<std::uint8_t**>(page_ptrs_staging_->data());

    for (int i = 0; i < l.num_qsa; ++i) {
      const std::size_t idx = std::size_t(i);
      LayerPaging& lp = paging_[idx];
      lp.gpu_pool = base + l.kv[idx];
      lp.page_ptrs_dev = reinterpret_cast<std::uint8_t**>(base + l.page_ptrs[idx]);
      lp.miss_queued_dev = reinterpret_cast<std::uint32_t*>(base + l.miss_queued[idx]);
      lp.miss_list_dev = reinterpret_cast<std::int32_t*>(base + l.miss_list[idx]);
      lp.page_ptrs_host = ptrs_cpu + idx * ptr_count_per_layer;
      lp.miss_list_host = reinterpret_cast<std::int32_t*>(
          staging_bytes + counts_bytes + idx * l.miss_list_bytes);
      lp.gpu_slots.assign(std::size_t(gpu_kv_pages_), GpuSlot{});
      lp.logical.assign(std::size_t(total_pages_), LogicalPage{});

      QsaLayerState& q = qsa_[idx];
      q.kv = {};
      q.kv.format = options.kv_format;
      q.kv.capacity_tokens = capacity_;
      q.kv.page_ptrs = lp.page_ptrs_dev;
      q.kv.gpu_pool_begin = reinterpret_cast<std::uintptr_t>(lp.gpu_pool);
      q.kv.gpu_pool_end = q.kv.gpu_pool_begin + l.kv_bytes;
      q.kv.miss_queued = lp.miss_queued_dev;
      q.kv.miss_count = miss_counts_dev_ + i;
      q.kv.miss_list = lp.miss_list_dev;
    }
  }

  for (int i = 0; i < l.num_qsa; ++i) {
    const std::size_t idx = std::size_t(i);
    QsaLayerState& q = qsa_[idx];
    if (!paged_) {
      q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[idx], capacity_);
    }
    auto* ix = base + l.indexer[idx];
    q.ring = reinterpret_cast<__nv_bfloat16*>(ix);
    q.block_keys = reinterpret_cast<__nv_bfloat16*>(ix + align_up(16 * 128 * 2));
    if (align_up(16 * 128 * 2) + std::size_t(capacity_ / 4) * 128 * 2 > l.indexer_bytes)
      throw std::logic_error("indexer state layout does not fit indexer_state_bytes");
  }
  ple_state_ = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
  if (options.has_dflash) {
    dflash_ring_base_ = base + l.dflash_ring;
    dflash_ring_bytes_ = l.dflash_ring_bytes;
    const std::size_t elems =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      dflash_k_[std::size_t(i)] = p;
      p += elems;
      dflash_v_[std::size_t(i)] = p;
      p += elems;
    }
  }
}

std::size_t ModelState::host_kv_bytes() const noexcept {
  std::size_t sum = 0;
  for (const auto& s : host_slabs_) sum += s.buf.size();
  return sum;
}

std::uint8_t* ModelState::gpu_slot_ptr(int32_t layer, int32_t slot) const noexcept {
  return paging_[std::size_t(layer)].gpu_pool + std::size_t(slot) * page_bytes_;
}

std::uint8_t* ModelState::host_page_cpu_ptr(int32_t layer, int32_t logical_page) const noexcept {
  for (const auto& slab : host_slabs_) {
    if (logical_page >= slab.page_begin && logical_page < slab.page_begin + slab.page_count) {
      const int32_t local = logical_page - slab.page_begin;
      const std::size_t off =
          (std::size_t(layer) * std::size_t(slab.page_count) + std::size_t(local)) * page_bytes_;
      return static_cast<std::uint8_t*>(slab.buf.data()) + off;
    }
  }
  return nullptr;
}

std::uint8_t* ModelState::host_page_dev_ptr(int32_t layer, int32_t logical_page) const noexcept {
  for (const auto& slab : host_slabs_) {
    if (logical_page >= slab.page_begin && logical_page < slab.page_begin + slab.page_count) {
      const int32_t local = logical_page - slab.page_begin;
      const std::size_t off =
          (std::size_t(layer) * std::size_t(slab.page_count) + std::size_t(local)) * page_bytes_;
      return static_cast<std::uint8_t*>(slab.buf.device_ptr()) + off;
    }
  }
  return nullptr;
}

void ModelState::set_page_ptr(int32_t layer, int32_t logical_page, std::uint8_t* ptr,
                              cudaStream_t stream) {
  LayerPaging& lp = paging_[std::size_t(layer)];
  lp.page_ptrs_host[logical_page] = ptr;
  CUDA_CHECK(cudaMemcpyAsync(lp.page_ptrs_dev + logical_page, lp.page_ptrs_host + logical_page,
                             sizeof(std::uint8_t*), cudaMemcpyHostToDevice, stream));
}

void ModelState::ensure_host_slabs(int32_t needed_pages, cudaStream_t stream) {
  if (needed_pages > total_pages_) needed_pages = total_pages_;
  while (host_allocated_pages_ < needed_pages) {
    const int32_t begin = host_allocated_pages_;
    const int32_t count = std::min(kHostSlabPages, total_pages_ - begin);
    const std::size_t bytes =
        std::size_t(count) * std::size_t(num_qsa_caches_) * page_bytes_;
    HostSlab slab;
    slab.page_begin = begin;
    slab.page_count = count;
    slab.buf = MappedHostBuffer(bytes);
    auto* dev_base = static_cast<std::uint8_t*>(slab.buf.device_ptr());
    host_slabs_.push_back(std::move(slab));
    host_allocated_pages_ = begin + count;
    for (int i = 0; i < num_qsa_caches_; ++i) {
      LayerPaging& lp = paging_[std::size_t(i)];
      for (int32_t k = 0; k < count; ++k) {
        const int32_t page = begin + k;
        if (lp.logical[std::size_t(page)].gpu_slot < 0) {
          const std::size_t off =
              (std::size_t(i) * std::size_t(count) + std::size_t(k)) * page_bytes_;
          lp.page_ptrs_host[page] = dev_base + off;
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(lp.page_ptrs_dev + begin, lp.page_ptrs_host + begin,
                                 std::size_t(count) * sizeof(std::uint8_t*), cudaMemcpyHostToDevice,
                                 stream));
    }
  }
}

int32_t ModelState::pick_victim_slot(LayerPaging& lp, int32_t pin_lo, int32_t pin_hi) {
  if (lp.free_cursor < gpu_kv_pages_) return lp.free_cursor++;
  const int32_t g = gpu_kv_pages_;
  for (int pass = 0; pass < 3; ++pass) {
    for (int32_t step = 0; step < g; ++step) {
      const int32_t idx = lp.clock_hand;
      lp.clock_hand = (idx + 1) % g;
      const GpuSlot& s = lp.gpu_slots[std::size_t(idx)];
      if (s.logical_page >= pin_lo && s.logical_page <= pin_hi) continue;
      if (pass == 0 && !s.ref && !s.dirty) return idx;
      if (pass >= 1 && !s.ref) return idx;
      if (pass >= 1) lp.gpu_slots[std::size_t(idx)].ref = false;
    }
  }
  throw std::runtime_error("ModelState: all GPU KV slots pinned; reduce prefill chunk or ctx");
}

void ModelState::reset_paging_tables(cudaStream_t stream) {
  evictions_ = 0;
  promotions_ = 0;
  any_evicted_to_host_ = false;
  if (miss_host_staging_) {
    std::memset(miss_host_staging_->data(), 0, miss_host_staging_->size());
  }
  if (miss_counts_dev_) {
    CUDA_CHECK(cudaMemsetAsync(miss_counts_dev_, 0,
                               std::size_t(num_qsa_caches_) * sizeof(std::uint32_t), stream));
  }
  for (int i = 0; i < num_qsa_caches_; ++i) {
    LayerPaging& lp = paging_[std::size_t(i)];
    CUDA_CHECK(cudaMemsetAsync(lp.miss_queued_dev, 0,
                               std::size_t(total_pages_) * sizeof(std::uint32_t), stream));
    std::fill(lp.gpu_slots.begin(), lp.gpu_slots.end(), GpuSlot{});
    std::fill(lp.logical.begin(), lp.logical.end(), LogicalPage{});
    std::fill(lp.page_ptrs_host, lp.page_ptrs_host + total_pages_, nullptr);

    const int32_t init_gpu = std::min(gpu_kv_pages_, total_pages_);
    for (int32_t s = 0; s < init_gpu; ++s) {
      lp.gpu_slots[std::size_t(s)] = GpuSlot{s, false, s < std::min(init_gpu / 16, 64)};
      lp.logical[std::size_t(s)] = LogicalPage{s, false};
      lp.page_ptrs_host[s] = gpu_slot_ptr(i, s);
    }
    lp.free_cursor = init_gpu;
    lp.clock_hand = 0;
    for (int32_t p = init_gpu; p < host_allocated_pages_; ++p) {
      lp.page_ptrs_host[p] = host_page_dev_ptr(i, p);
    }
    const int32_t upload_pages = std::max(init_gpu, host_allocated_pages_);
    if (upload_pages > 0) {
      CUDA_CHECK(cudaMemcpyAsync(lp.page_ptrs_dev, lp.page_ptrs_host,
                                 std::size_t(upload_pages) * sizeof(std::uint8_t*),
                                 cudaMemcpyHostToDevice, stream));
    }
  }
}

void ModelState::prepare_pages(int32_t begin_pos, int32_t end_pos, cudaStream_t stream) {
  if (!paged_ || end_pos <= begin_pos) return;
  const int32_t begin_lp = begin_pos / kernels::kQsaKvPageTokens;
  const int32_t end_lp = (end_pos - 1) / kernels::kQsaKvPageTokens;
  if (end_lp - begin_lp + 1 > gpu_kv_pages_) {
    throw std::runtime_error("ModelState: batch page span exceeds gpu_kv_pages");
  }
  ensure_host_slabs(end_lp + 1, stream);
  const int32_t max_tail_pin = std::max(0, gpu_kv_pages_ - 4);
  const int32_t pin_lo = std::max(begin_lp - 1, end_lp - max_tail_pin);

  // Fast path when all target pages are already GPU-resident.
  bool all_hot = true;
  for (int i = 0; i < num_qsa_caches_ && all_hot; ++i) {
    const LayerPaging& lp = paging_[std::size_t(i)];
    for (int32_t page = begin_lp; page <= end_lp; ++page) {
      if (lp.logical[std::size_t(page)].gpu_slot < 0) {
        all_hot = false;
        break;
      }
    }
  }
  if (all_hot) {
    for (int i = 0; i < num_qsa_caches_; ++i) {
      LayerPaging& lp = paging_[std::size_t(i)];
      for (int32_t page = begin_lp; page <= end_lp; ++page) {
        const int32_t slot = lp.logical[std::size_t(page)].gpu_slot;
        lp.gpu_slots[std::size_t(slot)].dirty = true;
        lp.gpu_slots[std::size_t(slot)].ref = true;
        lp.logical[std::size_t(page)].written = true;
      }
    }
    return;
  }

  for (int i = 0; i < num_qsa_caches_; ++i) {
    LayerPaging& lp = paging_[std::size_t(i)];
    for (int32_t page = begin_lp; page <= end_lp; ++page) {
      LogicalPage& lstate = lp.logical[std::size_t(page)];
      if (lstate.gpu_slot >= 0) {
        lp.gpu_slots[std::size_t(lstate.gpu_slot)].dirty = true;
        lp.gpu_slots[std::size_t(lstate.gpu_slot)].ref = true;
        lstate.written = true;
        continue;
      }
      const int32_t slot_idx = pick_victim_slot(lp, std::min(begin_lp, pin_lo), end_lp);
      GpuSlot& victim = lp.gpu_slots[std::size_t(slot_idx)];
      if (victim.logical_page >= 0) {
        const int32_t old_lp = victim.logical_page;
        if (victim.dirty) {
          CUDA_CHECK(cudaMemcpyAsync(host_page_cpu_ptr(i, old_lp), gpu_slot_ptr(i, slot_idx),
                                     page_bytes_, cudaMemcpyDeviceToHost, stream));
          any_evicted_to_host_ = true;
        }
        lp.logical[std::size_t(old_lp)].gpu_slot = -1;
        set_page_ptr(i, old_lp, host_page_dev_ptr(i, old_lp), stream);
        ++evictions_;
      }
      if (lstate.written) {
        CUDA_CHECK(cudaMemcpyAsync(gpu_slot_ptr(i, slot_idx), host_page_cpu_ptr(i, page),
                                   page_bytes_, cudaMemcpyHostToDevice, stream));
        ++promotions_;
      }
      victim = GpuSlot{page, true, true};
      lstate.gpu_slot = slot_idx;
      lstate.written = true;
      set_page_ptr(i, page, gpu_slot_ptr(i, slot_idx), stream);
    }
  }
}

void ModelState::promote_missed_pages(int32_t current_end_pos, cudaStream_t stream) {
  if (!paged_ || current_end_pos <= 0 || !any_evicted_to_host_) return;
  CUDA_CHECK(cudaMemcpyAsync(miss_counts_host_, miss_counts_dev_,
                             std::size_t(num_qsa_caches_) * sizeof(std::uint32_t),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  bool any_miss = false;
  for (int i = 0; i < num_qsa_caches_; ++i) {
    if (miss_counts_host_[i] > 0) {
      any_miss = true;
      break;
    }
  }
  if (!any_miss) return;

  const int32_t cur_lp = (current_end_pos - 1) / kernels::kQsaKvPageTokens;
  const int32_t max_tail_pin = std::max(0, gpu_kv_pages_ - 4);
  const int32_t pin_lo = std::max(0, cur_lp - std::min<int32_t>(4, max_tail_pin));
  const int32_t max_promote =
      std::min<int32_t>(kMaxPromotePerStep, std::max<int32_t>(1, gpu_kv_pages_ / 4));

  for (int i = 0; i < num_qsa_caches_; ++i) {
    const std::uint32_t raw_cnt = miss_counts_host_[i];
    if (raw_cnt == 0) continue;
    LayerPaging& lp = paging_[std::size_t(i)];
    const int32_t n =
        static_cast<int32_t>(std::min<std::uint32_t>(raw_cnt, kernels::kQsaMaxMissesPerStep));
    CUDA_CHECK(cudaMemcpyAsync(lp.miss_list_host, lp.miss_list_dev,
                               std::size_t(n) * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t promoted = 0;
    for (int32_t m = 0; m < n && promoted < max_promote; ++m) {
      const int32_t page = lp.miss_list_host[m];
      if (page < 0 || page >= host_allocated_pages_) continue;
      LogicalPage& lstate = lp.logical[std::size_t(page)];
      if (lstate.gpu_slot >= 0 || !lstate.written) continue;

      const int32_t slot_idx = pick_victim_slot(lp, pin_lo, cur_lp);
      GpuSlot& victim = lp.gpu_slots[std::size_t(slot_idx)];
      if (victim.logical_page >= 0) {
        const int32_t old_lp = victim.logical_page;
        if (victim.dirty) {
          CUDA_CHECK(cudaMemcpyAsync(host_page_cpu_ptr(i, old_lp), gpu_slot_ptr(i, slot_idx),
                                     page_bytes_, cudaMemcpyDeviceToHost, stream));
          any_evicted_to_host_ = true;
        }
        lp.logical[std::size_t(old_lp)].gpu_slot = -1;
        set_page_ptr(i, old_lp, host_page_dev_ptr(i, old_lp), stream);
        ++evictions_;
      }
      CUDA_CHECK(cudaMemcpyAsync(gpu_slot_ptr(i, slot_idx), host_page_cpu_ptr(i, page),
                                 page_bytes_, cudaMemcpyHostToDevice, stream));
      victim = GpuSlot{page, /*dirty=*/false, /*ref=*/true};
      lstate.gpu_slot = slot_idx;
      set_page_ptr(i, page, gpu_slot_ptr(i, slot_idx), stream);
      ++promotions_;
      ++promoted;
    }
    miss_counts_host_[i] = 0;
    CUDA_CHECK(cudaMemsetAsync(lp.miss_queued_dev, 0,
                               std::size_t(total_pages_) * sizeof(std::uint32_t), stream));
  }
  CUDA_CHECK(cudaMemsetAsync(miss_counts_dev_, 0,
                             std::size_t(num_qsa_caches_) * sizeof(std::uint32_t), stream));
}

void ModelState::on_rewind(int32_t position) {
  if (!paged_) return;
  const int32_t keep_last_lp =
      position > 0 ? ((position - 1) / kernels::kQsaKvPageTokens) : -1;
  for (int i = 0; i < num_qsa_caches_; ++i) {
    LayerPaging& lp = paging_[std::size_t(i)];
    for (int32_t p = keep_last_lp + 1; p < total_pages_; ++p) {
      lp.logical[std::size_t(p)].written = false;
      const int32_t slot = lp.logical[std::size_t(p)].gpu_slot;
      if (slot >= 0) {
        lp.gpu_slots[std::size_t(slot)].dirty = false;
        lp.gpu_slots[std::size_t(slot)].ref = false;
      }
    }
  }
}

void ModelState::reset(cudaStream_t stream) {
  std::size_t at = 0;
  for (const PositionRegion& r : position_regions(options_)) {
    if (r.offset > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, r.offset - at, stream));
    at = std::max(at, r.offset + r.bytes);
  }
  if (bytes_ > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, bytes_ - at, stream));
  if (paged_) reset_paging_tables(stream);
  const kernels::GdnStepControl control{0, 0, 0, 0};
  CUDA_CHECK(cudaMemcpyAsync(gdn_control_, &control, sizeof(control), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

float* ModelState::gdn_recurrent(int32_t gdn_layer) const {
  return kernels::gdn_recurrent_state(gdn_pool_, 0, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer) const {
  return kernels::gdn_conv_state(gdn_pool_, 0, gdn_layer);
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
  std::vector<Region> r;
  r.reserve(std::size_t(3 + num_qsa_caches_ + (options_.has_dflash ? 1 : 0)));
  r.push_back({gdn_pool_.recurrent, kernels::gdn_state_slot_recurrent_bytes()});
  r.push_back({gdn_pool_.conv, kernels::gdn_state_slot_conv_bytes()});
  r.push_back({ple_state_, std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2});
  for (int i = 0; i < num_qsa_caches_; ++i) {
    r.push_back({qsa_[std::size_t(i)].ring, 16 * 128 * 2});
  }
  if (options_.has_dflash && dflash_ring_bytes_ > 0) {
    r.push_back({dflash_ring_base_, dflash_ring_bytes_});
  }
  return r;
}

}  // namespace qwengine::model
