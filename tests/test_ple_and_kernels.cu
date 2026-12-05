// GPU + host kernel tests for PLE hashing/dequant/mix and GR norm_down (Qwen4-35B-A3B dims).
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "io/ple_store.h"
#include "kernels/common/fp4_compat.cuh"
#include "kernels/gr/gr.h"
#include "kernels/linear/linear.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/nvfp4_group16_codec.cuh"
#include "kernels/qsa/qsa.h"
#include "model/state.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_ngram_hashing() {
    io::PleParams p{};
    p.multipliers[0] = 1000003LL;
    p.multipliers[1] = 2000003LL;
    p.multipliers[2] = 3000017LL;
    p.eos            = 248046;
    int64_t off      = 0;
    for (int h = 0; h < io::kNgramHeads; ++h) {
        p.head_sizes[h]   = 10007 + h * 13;
        p.head_offsets[h] = off;
        off += p.head_sizes[h];
    }
    p.total_rows = uint64_t(off);

    const int32_t toks[4] = {10, 20, p.eos, 30};
    uint64_t ids[4 * io::kNgramHeads] = {};
    auto hist = io::NgramHistory::start(p.eos);
    io::ngram_row_ids(p, toks, 4, hist, ids);

    // Token 3 follows eos: h1 = eos, so h2 must reset to eos (not 20).
    const int64_t m2 = (int64_t(30) * p.multipliers[0]) ^ (int64_t(p.eos) * p.multipliers[1]);
    const int64_t m3 = m2 ^ (int64_t(p.eos) * p.multipliers[2]);
    for (int h = 0; h < 8; ++h) {
        const uint64_t want = uint64_t(m2 % p.head_sizes[h] + p.head_offsets[h]);
        require(ids[3 * io::kNgramHeads + h] == want, "bigram hash mismatch after EOS");
    }
    for (int h = 8; h < 16; ++h) {
        const uint64_t want = uint64_t(m3 % p.head_sizes[h] + p.head_offsets[h]);
        require(ids[3 * io::kNgramHeads + h] == want, "trigram hash mismatch after EOS reset");
    }

    // Streaming one token at a time must match batched computation.
    uint64_t stream_ids[4 * io::kNgramHeads] = {};
    auto hcur = io::NgramHistory::start(p.eos);
    for (int t = 0; t < 4; ++t) {
        io::ngram_row_ids(p, &toks[t], 1, hcur, &stream_ids[t * io::kNgramHeads]);
        hcur = hcur.advanced(&toks[t], 1, p.eos);
    }
    for (int i = 0; i < 4 * io::kNgramHeads; ++i) {
        require(ids[i] == stream_ids[i], "streaming vs batched ngram_row_ids mismatch");
    }
    std::cout << "  ngram_row_ids ok\n";
}

void test_ple_dequant() {
    constexpr int T = 7;
    constexpr float kScale = 0.005126953125f;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> exp_dist(1, 13);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_int_distribution<int> sgn_dist(0, 1);

    std::vector<uint8_t> h_rows(std::size_t(T) * dims::kHidden);
    for (auto& b : h_rows) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));

    DeviceBuffer d_rows(h_rows.size());
    DeviceBuffer d_E(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_rows.p, h_rows.data(), h_rows.size(), cudaMemcpyHostToDevice));
    ple_dequant(static_cast<const uint8_t*>(d_rows.p), T, kScale,
                static_cast<__nv_bfloat16*>(d_E.p), nullptr);
    std::vector<__nv_bfloat16> h_E(std::size_t(T) * dims::kHidden);
    CUDA_CHECK(cudaMemcpy(h_E.data(), d_E.p, h_E.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double max_err = 0.0;
    for (std::size_t i = 0; i < h_rows.size(); ++i) {
        __nv_fp8_e4m3 f8;
        f8.__x = h_rows[i];
        const float want = __bfloat162float(__float2bfloat16(float(f8) * kScale));
        const float got  = __bfloat162float(h_E[i]);
        max_err = std::max(max_err, std::fabs(double(got - want)));
    }
    std::cout << "  ple_dequant max_abs_err=" << max_err << "\n";
    require(max_err < 1e-6, "ple_dequant mismatch");
}

void test_gr_norm_down_equivalence(int T, bool with_inject) {
    // Compare fused gr_norm_down against unfused gr_norm + linear_fp8(256, 8192, SiluQuarter).
    std::mt19937 rng(99 + T + (with_inject ? 0 : 1000));
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    std::vector<float> h_X(std::size_t(T) * dims::kStreamHidden);
    std::vector<float> h_norm(dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_inj(std::size_t(dims::kStreams) * dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_down_bf16(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    for (auto& v : h_X) v = ndist(rng);
    for (auto& v : h_norm) v = 1.0f + 0.1f * ndist(rng);
    for (auto& v : h_inj) v = __float2bfloat16(0.05f * ndist(rng));
    for (auto& v : h_down_bf16) v = __float2bfloat16(0.03f * ndist(rng));

    DeviceBuffer d_X(h_X.size() * sizeof(float));
    DeviceBuffer d_norm(h_norm.size() * sizeof(float));
    DeviceBuffer d_inj(with_inject ? h_inj.size() * sizeof(__nv_bfloat16) : 0);
    DeviceBuffer d_down_bf16(h_down_bf16.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_down_codes(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    DeviceBuffer d_down_scales(std::size_t(dims::kGrLowRank) * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_X.p, h_X.data(), d_X.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    if (with_inject) {
        CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_down_bf16.p, h_down_bf16.data(), d_down_bf16.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_down_bf16.p), dims::kGrLowRank,
                             dims::kStreamHidden, static_cast<uint8_t*>(d_down_codes.p),
                             static_cast<__nv_bfloat16*>(d_down_scales.p), nullptr);

    DeviceBuffer d_Xn1(std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_Xn2(std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_inj1(with_inject ? std::size_t(T) * dims::kStreams * sizeof(float) : 0);
    DeviceBuffer d_inj2(with_inject ? std::size_t(T) * dims::kStreams * sizeof(float) : 0);
    DeviceBuffer d_r1(std::size_t(T) * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    DeviceBuffer d_r2(std::size_t(T) * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    d_Xn1.fill(0);
    d_Xn2.fill(0);
    d_r1.fill(0);
    d_r2.fill(0);

    const __nv_bfloat16* inj_w = with_inject ? static_cast<const __nv_bfloat16*>(d_inj.p) : nullptr;
    float* inj1_p              = with_inject ? static_cast<float*>(d_inj1.p) : nullptr;
    float* inj2_p              = with_inject ? static_cast<float*>(d_inj2.p) : nullptr;

    gr_norm(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p), inj_w,
            static_cast<__nv_bfloat16*>(d_Xn1.p), inj1_p, nullptr);
    Fp8RowWeight w{static_cast<const uint8_t*>(d_down_codes.p),
                   static_cast<const __nv_bfloat16*>(d_down_scales.p), dims::kGrLowRank,
                   dims::kStreamHidden};
    const std::size_t ws_bytes = linear_fp8_workspace_bytes(dims::kGrLowRank, dims::kStreamHidden, T);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
    linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn1.p), T, w,
               linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), d_ws.p, d_ws.bytes, nullptr);

    gr_norm_down(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p), inj_w,
                 static_cast<const uint8_t*>(d_down_codes.p),
                 static_cast<const __nv_bfloat16*>(d_down_scales.p),
                 static_cast<__nv_bfloat16*>(d_Xn2.p), inj2_p,
                 static_cast<__nv_bfloat16*>(d_r2.p), nullptr);

    std::vector<__nv_bfloat16> h_r1(std::size_t(T) * dims::kGrLowRankPadded),
        h_r2(std::size_t(T) * dims::kGrLowRankPadded);
    std::vector<__nv_bfloat16> h_xn1(std::size_t(T) * dims::kStreamHidden),
        h_xn2(std::size_t(T) * dims::kStreamHidden);
    CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1.p, d_r1.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_r2.data(), d_r2.p, d_r2.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xn1.data(), d_Xn1.p, d_Xn1.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xn2.data(), d_Xn2.p, d_Xn2.bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_i1(with_inject ? T * 4 : 0), h_i2(with_inject ? T * 4 : 0);
    if (with_inject) {
        CUDA_CHECK(cudaMemcpy(h_i1.data(), d_inj1.p, d_inj1.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_i2.data(), d_inj2.p, d_inj2.bytes, cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    double r_err = 0.0, r_ref = 0.0;
    for (std::size_t i = 0; i < h_r1.size(); ++i) {
        const double a = __bfloat162float(h_r1[i]);
        const double b = __bfloat162float(h_r2[i]);
        r_err += (a - b) * (a - b);
        r_ref += a * a;
    }
    double xn_err = 0.0;
    for (std::size_t i = 0; i < h_xn1.size(); ++i) {
        xn_err = std::max(xn_err, std::fabs(double(__bfloat162float(h_xn1[i]) - __bfloat162float(h_xn2[i]))));
    }
    double i_err = 0.0;
    for (std::size_t i = 0; i < h_i1.size(); ++i) i_err = std::max(i_err, std::fabs(double(h_i1[i] - h_i2[i])));
    const double rel = std::sqrt(r_err / r_ref);
    std::cout << "  gr_norm_down(T=" << T << ", inj=" << with_inject << ") rel_rmse=" << rel
              << " xn_max_err=" << xn_err << " inj_max_err=" << i_err << "\n";
    require(rel < 1e-2 && xn_err < 1e-2 && i_err < 1e-4, "gr_norm_down equivalence failed");
}

__global__ void fp4_compat_probe_kernel(const float* probes, int n_probes, uint8_t* out_codes,
                                        uint32_t* out_bf16x2, float* out_kv_dequant,
                                        float* out_e4m3_f32, uint16_t* out_e4m3_bf16) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < n_probes; ++i) {
            out_codes[i] = compat::e2m1_from_f32(probes[i]);
        }
        for (int b = 0; b < 256; ++b) {
            out_bf16x2[b]    = compat::bf16x2_from_e2m1x2(static_cast<uint32_t>(b));
            out_e4m3_f32[b]  = compat::f32_from_e4m3(static_cast<uint32_t>(b));
            out_e4m3_bf16[b] = static_cast<uint16_t>(compat::bf16_bits_from_e4m3(static_cast<uint32_t>(b)));
        }
        float2 vals[8];
        for (int i = 0; i < 8; ++i) vals[i] = make_float2(float(i) - 3.5f, -float(i) * 0.5f);
        uint32_t clo = 0, chi = 0;
        detail::pack_nvfp4_e2m1x16(vals, clo, chi);
        uint8_t buf[8];
        std::memcpy(buf, &clo, 4);
        std::memcpy(buf + 4, &chi, 4);
        const uint8_t unit_e4m3 = __nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3);
        const int4 dq0 = kv_cache_nvfp4_dequant_f16x8(buf, unit_e4m3);
        const int4 dq1 = kv_cache_nvfp4_dequant_f16x8(buf + 4, unit_e4m3);
        const int words[8] = {dq0.x, dq0.y, dq0.z, dq0.w, dq1.x, dq1.y, dq1.z, dq1.w};
        for (int i = 0; i < 8; ++i) {
            __half2 h;
            std::memcpy(&h, &words[i], 4);
            const float2 f = __half22float2(h);
            out_kv_dequant[2 * i]     = f.x;
            out_kv_dequant[2 * i + 1] = f.y;
        }
    }
}

void test_fp4_compat_and_kv_codec() {
    static constexpr float kTable[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const std::vector<std::pair<float, uint8_t>> cases = {
        {0.0f, 0}, {0.25f, 0}, {0.26f, 1}, {0.74f, 1}, {0.75f, 2}, {1.25f, 2},
        {1.26f, 3}, {1.74f, 3}, {1.75f, 4}, {2.5f, 4}, {2.51f, 5}, {3.49f, 5},
        {3.5f, 6}, {5.0f, 6}, {5.01f, 7}, {100.0f, 7},
        {-0.25f, 8}, {-0.75f, 10}, {-1.75f, 12}, {-3.5f, 14}, {-5.0f, 14}, {-100.0f, 15},
        {std::numeric_limits<float>::quiet_NaN(), 0},
    };
    std::vector<float> h_probes(cases.size());
    for (std::size_t i = 0; i < cases.size(); ++i) h_probes[i] = cases[i].first;

    DeviceBuffer d_probes(h_probes.size() * sizeof(float));
    DeviceBuffer d_codes(cases.size());
    DeviceBuffer d_bf16x2(256 * sizeof(uint32_t));
    DeviceBuffer d_kvdq(16 * sizeof(float));
    DeviceBuffer d_e4m3_f32(256 * sizeof(float));
    DeviceBuffer d_e4m3_bf16(256 * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpy(d_probes.p, h_probes.data(), d_probes.bytes, cudaMemcpyHostToDevice));
    fp4_compat_probe_kernel<<<1, 1>>>(static_cast<const float*>(d_probes.p), int(cases.size()),
                                      static_cast<uint8_t*>(d_codes.p),
                                      static_cast<uint32_t*>(d_bf16x2.p),
                                      static_cast<float*>(d_kvdq.p),
                                      static_cast<float*>(d_e4m3_f32.p),
                                      static_cast<uint16_t*>(d_e4m3_bf16.p));
    CUDA_CHECK(cudaGetLastError());

    std::vector<uint8_t> h_codes(cases.size());
    std::vector<uint32_t> h_bf16x2(256);
    std::vector<float> h_kvdq(16);
    std::vector<float> h_e4m3_f32(256);
    std::vector<uint16_t> h_e4m3_bf16(256);
    CUDA_CHECK(cudaMemcpy(h_codes.data(), d_codes.p, d_codes.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bf16x2.data(), d_bf16x2.p, d_bf16x2.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kvdq.data(), d_kvdq.p, d_kvdq.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_e4m3_f32.data(), d_e4m3_f32.p, d_e4m3_f32.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_e4m3_bf16.data(), d_e4m3_bf16.p, d_e4m3_bf16.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int b = 0; b < 256; ++b) {
        __nv_fp8_e4m3 ref;
        ref.__x = static_cast<uint8_t>(b);
        const float want = float(ref);
        if (std::isnan(want)) {
            require(std::isnan(h_e4m3_f32[b]), "f32_from_e4m3 NaN mismatch");
        } else {
            uint32_t wb = 0, gb = 0;
            std::memcpy(&wb, &want, 4);
            std::memcpy(&gb, &h_e4m3_f32[b], 4);
            require(wb == gb, "f32_from_e4m3 bit mismatch");
            __nv_bfloat16 bf_got;
            std::memcpy(&bf_got, &h_e4m3_bf16[b], 2);
            require(__bfloat162float(bf_got) == want, "bf16_bits_from_e4m3 mismatch");
        }
    }

    for (std::size_t i = 0; i < cases.size(); ++i) {
        require(h_codes[i] == cases[i].second, "e2m1_from_f32 tie/saturation mismatch");
    }
    for (int b = 0; b < 256; ++b) {
        uint16_t lo_bits = uint16_t(h_bf16x2[b] & 0xffffu);
        uint16_t hi_bits = uint16_t(h_bf16x2[b] >> 16);
        __nv_bfloat16 lo_bf, hi_bf;
        std::memcpy(&lo_bf, &lo_bits, 2);
        std::memcpy(&hi_bf, &hi_bits, 2);
        require(__bfloat162float(lo_bf) == kTable[b & 0xf] &&
                    __bfloat162float(hi_bf) == kTable[(b >> 4) & 0xf],
                "bf16x2_from_e2m1x2 LUT mismatch");
    }
    for (int i = 0; i < 8; ++i) {
        const float in0 = float(i) - 3.5f;
        const float in1 = -float(i) * 0.5f;
        require(std::fabs(h_kvdq[2 * i] - in0) <= 0.5f, "kv_cache_nvfp4 roundtrip mismatch (even)");
        require(std::fabs(h_kvdq[2 * i + 1] - in1) <= 0.5f, "kv_cache_nvfp4 roundtrip mismatch (odd)");
    }
    std::cout << "  fp4_compat & kv_cache_nvfp4_codec ok\n";
}

void test_qsa_paged_kv(QsaKvFormat fmt, const char* label) {
    constexpr int32_t kCtx = 512;
    constexpr int32_t kSeq = 400;  // 7 logical 64-token pages
    constexpr int32_t kChunk = 128;
    constexpr int32_t kT = 8;

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    model::StateOptions contig_opt;
    contig_opt.max_context = kCtx;
    contig_opt.kv_format = fmt;
    contig_opt.has_mtp = false;
    contig_opt.has_dflash = false;
    contig_opt.gpu_kv_pages = 0;

    model::StateOptions paged_opt = contig_opt;
    paged_opt.gpu_kv_pages = 3;  // only 3 GPU slots -> heavy eviction across 7 pages

    model::ModelState contig_state(contig_opt);
    model::ModelState paged_state(paged_opt);
    contig_state.reset(stream);
    paged_state.reset(stream);

    std::mt19937 rng(42 + int(fmt));
    std::normal_distribution<float> dist(0.0f, 0.8f);
    std::vector<__nv_bfloat16> h_qkv(std::size_t(kSeq) * 9216);
    for (auto& v : h_qkv) v = __float2bfloat16_rn(dist(rng));
    std::vector<float> h_qnorm(256, 1.0f), h_knorm(256, 1.0f);
    for (int i = 0; i < 256; ++i) {
        h_qnorm[i] = 0.8f + 0.002f * float(i);
        h_knorm[i] = 0.9f + 0.001f * float(i);
    }

    DeviceBuffer d_qkv(h_qkv.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_qnorm(256 * sizeof(float)), d_knorm(256 * sizeof(float));
    DeviceBuffer d_q(std::size_t(kChunk) * 4096 * sizeof(__nv_bfloat16));
    DeviceBuffer d_kscratch(std::size_t(kChunk) * 512 * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos(std::size_t(kChunk) * sizeof(int32_t));
    DeviceBuffer d_sel(std::size_t(kT) * 512 * sizeof(int32_t));
    DeviceBuffer d_counts(std::size_t(kT) * sizeof(int32_t));
    const std::size_t attn_ws_bytes = std::max<std::size_t>(256, qsa_attention_workspace_bytes(kT));
    DeviceBuffer d_attn_ws(attn_ws_bytes);
    DeviceBuffer d_out_contig(std::size_t(kT) * 4096 * sizeof(__nv_bfloat16));
    DeviceBuffer d_out_paged(std::size_t(kT) * 4096 * sizeof(__nv_bfloat16));

    d_qkv.copy_from_host(h_qkv.data(), d_qkv.bytes);
    d_qnorm.copy_from_host(h_qnorm.data(), d_qnorm.bytes);
    d_knorm.copy_from_host(h_knorm.data(), d_knorm.bytes);
    d_sel.fill(0);
    d_counts.fill(0);

    for (int32_t p0 = 0; p0 < kSeq; p0 += kChunk) {
        const int32_t n = std::min(kChunk, kSeq - p0);
        std::vector<int32_t> h_pos(static_cast<std::size_t>(n), 0);
        for (int32_t j = 0; j < n; ++j) h_pos[std::size_t(j)] = p0 + j;
        CUDA_CHECK(cudaMemcpyAsync(d_pos.p, h_pos.data(), std::size_t(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        const auto* qkv_ptr = static_cast<const __nv_bfloat16*>(d_qkv.p) + std::size_t(p0) * 9216;
        qsa_qk_norm_rope_kv_append(contig_state.qsa(0).kv, qkv_ptr,
                                   static_cast<const float*>(d_qnorm.p),
                                   static_cast<const float*>(d_knorm.p),
                                   static_cast<const int32_t*>(d_pos.p), n,
                                   static_cast<__nv_bfloat16*>(d_q.p),
                                   static_cast<__nv_bfloat16*>(d_kscratch.p), stream);

        paged_state.prepare_pages(p0, p0 + n, stream);
        qsa_qk_norm_rope_kv_append(paged_state.qsa(0).kv, qkv_ptr,
                                   static_cast<const float*>(d_qnorm.p),
                                   static_cast<const float*>(d_knorm.p),
                                   static_cast<const int32_t*>(d_pos.p), n,
                                   static_cast<__nv_bfloat16*>(d_q.p),
                                   static_cast<__nv_bfloat16*>(d_kscratch.p), stream);
    }
    require(paged_state.is_kv_paged(), "expected paged KV mode");
    require(paged_state.kv_evictions() > 0, "expected KV evictions to host");

    const int32_t q0 = kSeq - kT;
    std::vector<int32_t> h_qpos(kT);
    for (int32_t j = 0; j < kT; ++j) h_qpos[std::size_t(j)] = q0 + j;
    CUDA_CHECK(cudaMemcpyAsync(d_pos.p, h_qpos.data(), std::size_t(kT) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    // Recompute q for [q0 .. kSeq) via qsa_qk_norm_rope cleanly so q matches regardless of chunk boundary.
    const auto* qkv_eval = static_cast<const __nv_bfloat16*>(d_qkv.p) + std::size_t(q0) * 9216;
    qsa_qk_norm_rope(qkv_eval, static_cast<const float*>(d_qnorm.p),
                     static_cast<const float*>(d_knorm.p), static_cast<const int32_t*>(d_pos.p),
                     kT, static_cast<__nv_bfloat16*>(d_q.p),
                     static_cast<__nv_bfloat16*>(d_kscratch.p), stream);

    qsa_attention(contig_state.qsa(0).kv, static_cast<const __nv_bfloat16*>(d_q.p), qkv_eval,
                  static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                  static_cast<const int32_t*>(d_counts.p), kT, d_attn_ws.p, attn_ws_bytes,
                  static_cast<__nv_bfloat16*>(d_out_contig.p), stream);
    qsa_attention(paged_state.qsa(0).kv, static_cast<const __nv_bfloat16*>(d_q.p), qkv_eval,
                  static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                  static_cast<const int32_t*>(d_counts.p), kT, d_attn_ws.p, attn_ws_bytes,
                  static_cast<__nv_bfloat16*>(d_out_paged.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> out_c(std::size_t(kT) * 4096), out_p(std::size_t(kT) * 4096);
    d_out_contig.copy_to_host(out_c.data(), d_out_contig.bytes);
    d_out_paged.copy_to_host(out_p.data(), d_out_paged.bytes);
    require(std::memcmp(out_c.data(), out_p.data(), d_out_contig.bytes) == 0,
            "qsa_attention paged vs contiguous mismatch (before promote)");

    const uint64_t prom_before = paged_state.kv_promotions();
    paged_state.promote_missed_pages(kSeq, stream);
    require(paged_state.kv_promotions() > prom_before, "expected missed host pages to promote");

    qsa_attention(paged_state.qsa(0).kv, static_cast<const __nv_bfloat16*>(d_q.p), qkv_eval,
                  static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                  static_cast<const int32_t*>(d_counts.p), kT, d_attn_ws.p, attn_ws_bytes,
                  static_cast<__nv_bfloat16*>(d_out_paged.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_out_paged.copy_to_host(out_p.data(), d_out_paged.bytes);
    require(std::memcmp(out_c.data(), out_p.data(), d_out_contig.bytes) == 0,
            "qsa_attention paged vs contiguous mismatch (after promote)");

    // Test partial-page rewind + overwrite + post-rewind attention parity (position 150 inside logical page 2).
    paged_state.on_rewind(150);
    std::vector<int32_t> h_rwpos(10);
    for (int32_t j = 0; j < 10; ++j) h_rwpos[std::size_t(j)] = 150 + j;
    CUDA_CHECK(cudaMemcpyAsync(d_pos.p, h_rwpos.data(), 10 * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    paged_state.prepare_pages(150, 160, stream);
    const auto* qkv_rw = static_cast<const __nv_bfloat16*>(d_qkv.p) + std::size_t(150) * 9216;
    qsa_qk_norm_rope_kv_append(paged_state.qsa(0).kv, qkv_rw,
                               static_cast<const float*>(d_qnorm.p),
                               static_cast<const float*>(d_knorm.p),
                               static_cast<const int32_t*>(d_pos.p), 10,
                               static_cast<__nv_bfloat16*>(d_q.p),
                               static_cast<__nv_bfloat16*>(d_kscratch.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t rw_end = 160;
    const int32_t rw_q0 = rw_end - kT;
    std::vector<int32_t> h_rwqpos(kT);
    for (int32_t j = 0; j < kT; ++j) h_rwqpos[std::size_t(j)] = rw_q0 + j;
    CUDA_CHECK(cudaMemcpyAsync(d_pos.p, h_rwqpos.data(), std::size_t(kT) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    const auto* qkv_rweval = static_cast<const __nv_bfloat16*>(d_qkv.p) + std::size_t(rw_q0) * 9216;
    qsa_qk_norm_rope(qkv_rweval, static_cast<const float*>(d_qnorm.p),
                     static_cast<const float*>(d_knorm.p), static_cast<const int32_t*>(d_pos.p),
                     kT, static_cast<__nv_bfloat16*>(d_q.p),
                     static_cast<__nv_bfloat16*>(d_kscratch.p), stream);
    qsa_attention(contig_state.qsa(0).kv, static_cast<const __nv_bfloat16*>(d_q.p), qkv_rweval,
                  static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                  static_cast<const int32_t*>(d_counts.p), kT, d_attn_ws.p, attn_ws_bytes,
                  static_cast<__nv_bfloat16*>(d_out_contig.p), stream);
    qsa_attention(paged_state.qsa(0).kv, static_cast<const __nv_bfloat16*>(d_q.p), qkv_rweval,
                  static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                  static_cast<const int32_t*>(d_counts.p), kT, d_attn_ws.p, attn_ws_bytes,
                  static_cast<__nv_bfloat16*>(d_out_paged.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    paged_state.promote_missed_pages(rw_end, stream);
    d_out_contig.copy_to_host(out_c.data(), d_out_contig.bytes);
    d_out_paged.copy_to_host(out_p.data(), d_out_paged.bytes);
    require(std::memcmp(out_c.data(), out_p.data(), d_out_contig.bytes) == 0,
            "qsa_attention paged vs contiguous mismatch (after rewind)");

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << "  qsa_paged_kv(" << label << ") ok (evictions=" << paged_state.kv_evictions()
              << ", promotions=" << paged_state.kv_promotions() << ")\n";
}

}  // namespace

int main() {
    std::cout << "[test_ple_and_kernels]\n";
    test_ngram_hashing();
    test_ple_dequant();
    test_gr_norm_down_equivalence(1, true);
    test_gr_norm_down_equivalence(4, true);
    test_gr_norm_down_equivalence(4, false);
    test_gr_norm_down_equivalence(8, true);
    test_gr_norm_down_equivalence(13, true);
    test_fp4_compat_and_kv_codec();
    test_qsa_paged_kv(QsaKvFormat::K8V4, "K8V4");
    test_qsa_paged_kv(QsaKvFormat::K8V8, "K8V8");
    test_qsa_paged_kv(QsaKvFormat::BF16, "BF16");
    std::cout << "PASS\n";
    return 0;
}
