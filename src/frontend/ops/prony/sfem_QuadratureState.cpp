#include "sfem_QuadratureState.hpp"
#include "sfem_prony_buffers.hpp"
#include "sfem_StateFiles.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "sfem_prony_kernels.hpp"
#include "smesh_codec_bits.hpp"

#ifdef SFEM_ENABLE_CUDA
#include <cuda_runtime_api.h>

#include "sfem_prony_kernels_cuda.hpp"
#endif

namespace sfem {

    QuadratureState::QuadratureState(const int            n_tensors,
                                     const int            n_components,
                                     const int            n_qp,
                                     const ptrdiff_t      n_elements,
                                     const HistoryStorage storage,
                                     const ExecutionSpace es,
                                     const int            elements_per_mean,
                                     const real_t         tolerance,
                                     void *const          stream)
        : n_tensors_(n_tensors),
          n_components_(n_components),
          n_qp_(n_qp),
          n_elements_(n_elements),
          storage_(storage),
          es_(es),
          tolerance_(tolerance),
          stream_(std::make_shared<void *>(stream)) {
        if (n_tensors < 0 || n_components <= 0 || n_qp <= 0 || n_elements < 0) {
            SFEM_ERROR("QuadratureState: invalid shape (%d tensors, %d components, %d points, %ld elements)\n",
                       n_tensors,
                       n_components,
                       n_qp,
                       (long)n_elements);
        }

        const ptrdiff_t n_values = n_tensors * values_per_tensor() * n_elements;
        data_ = create_buffer<uint8_t>(n_values * bytes_per_value(storage), es);
        if (is_scaled(storage)) scales_ = create_buffer<scaling_t>(n_tensors * n_elements, es);
        if (is_grid(storage)) {
            if (es != EXECUTION_SPACE_HOST && !is_packed(storage)) {
                SFEM_ERROR("QuadratureState: %s is host only; quant_block runs on the device\n", to_string(storage));
            }
            if (!(tolerance > 0)) SFEM_ERROR("QuadratureState: %s needs a positive tolerance\n", to_string(storage));
            // The step is the largest power of two at most tolerance x max, so a code is at most
            // 2 / tolerance: within int32 (the grid's codes, the packed blocks' bases) from 2^-30 on.
            // Checked here, once, for the host and the device kernels alike.
            if (tolerance < prony::MIN_GRID_TOLERANCE) {
                SFEM_ERROR("QuadratureState: %s's tolerance %g is below 2^-30; its codes would overflow 32 bits\n",
                           to_string(storage),
                           (double)tolerance);
            }
            // A packed store's step and running maximum per tensor stay on the host, which sets
            // up every write and passes the step to the kernels.
            scales_ = is_packed(storage) ? create_host_buffer<scaling_t>(2 * n_tensors) : create_buffer<scaling_t>(2 * n_tensors, es);
        }
        if (is_packed(storage)) {
            const ptrdiff_t headers = values_per_tensor() * ((n_elements + prony::PACKED_BLOCK - 1) / prony::PACKED_BLOCK);
            packed_.resize(n_tensors);
            requested_.assign(n_tensors, 0);
            variance_.assign(n_tensors, 0);
            for (auto &p : packed_) {
                p.base   = prony::persistent_buffer<int32_t>(headers, es, stream_);
                p.width  = prony::persistent_buffer<uint8_t>(headers, es, stream_);
                p.offset = prony::persistent_buffer<uint32_t>(headers, es, stream_);
            }
            // A block's offset is in 8-byte units of 32 bits: at most 4 bytes a code bounds them.
            if (static_cast<double>(values_per_tensor()) * static_cast<double>(n_elements) * 4 / 8 + headers >= 4294967296.0) {
                SFEM_ERROR("QuadratureState: a packed tensor of %td values is beyond the offsets' 32 bits\n", values_per_tensor() * n_elements);
            }
        }

        if (is_mean_deviation(storage)) {
            if (n_components > 9) {
                SFEM_ERROR("QuadratureState: %s holds at most 9 components, not %d\n", to_string(storage), n_components);
            }
            elements_per_mean_ = elements_per_mean > 0 ? elements_per_mean : (n_qp > 1 ? 1 : DEFAULT_ELEMENTS_PER_MEAN);
            if (elements_per_mean_ > prony::MAX_ELEMENTS_PER_MEAN || prony::MAX_ELEMENTS_PER_MEAN % elements_per_mean_ != 0) {
                SFEM_ERROR("QuadratureState: elements per mean %d must be a power of two up to %d\n",
                           elements_per_mean_,
                           prony::MAX_ELEMENTS_PER_MEAN);
            }
            n_groups_ = (n_elements + elements_per_mean_ - 1) / elements_per_mean_;
            means_    = create_buffer<history_mean_t>(static_cast<ptrdiff_t>(n_tensors) * n_components * n_groups_, es);
        }
        zero();
    }

    std::size_t QuadratureState::bytes() const {
        std::size_t packed = 0;
        for (const auto &p : packed_) {
            packed += p.codes->size() + p.base->size() * sizeof(int32_t) + p.width->size() + p.offset->size() * sizeof(uint32_t);
        }
        return data_->size() * sizeof(uint8_t) + (scales_ ? scales_->size() * sizeof(scaling_t) : 0) +
               (means_ ? means_->size() * sizeof(history_mean_t) : 0) + packed;
    }

    prony::PackedTensor QuadratureState::packed(const int t) const {
        const Packed       &p = packed_[t];
        prony::PackedTensor v;
        v.codes  = p.codes->data();
        v.base   = p.base->data();
        v.width  = p.width->data();
        v.offset = p.offset->data();
        v.rows   = values_per_tensor();
        v.n      = n_elements_;
        v.step   = scales_->data()[2 * t];
        return v;
    }

    namespace {
        /// `bytes` zero bytes at `data` in `es`, on the device in `stream`.
        void zero_bytes(void *const data, const std::size_t bytes, const ExecutionSpace es, void *const stream) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                if (cu_prony_zero(bytes, data, 0, nullptr, stream) != SFEM_SUCCESS) SFEM_ERROR("QuadratureState: zeroing on the device failed\n");
                return;
            }
#else
            (void)es;
            (void)stream;
#endif
            std::memset(data, 0, bytes);
        }

        /// `bytes` bytes from `src` to `dst`, both in `es`, on the device in `stream`.
        void copy_bytes(void *const dst, const void *const src, const std::size_t bytes, const ExecutionSpace es, void *const stream) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                if (cu_prony_copy(bytes, src, dst, 0, nullptr, nullptr, stream) != SFEM_SUCCESS) {
                    SFEM_ERROR("QuadratureState: copying on the device failed\n");
                }
                return;
            }
#else
            (void)es;
            (void)stream;
#endif
            std::memmove(dst, src, bytes);
        }

        /// A buffer's contents on the host, as `T`.
        template <typename T>
        std::vector<T> host_copy(const std::shared_ptr<Buffer<T>> &b, const ExecutionSpace es) {
            std::vector<T> out(b->size());
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                if (cudaMemcpy(out.data(), b->data(), b->size() * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    SFEM_ERROR("QuadratureState: copying from the device failed\n");
                }
                return out;
            }
#else
            (void)es;
#endif
            std::copy(b->data(), b->data() + b->size(), out.begin());
            return out;
        }
    }  // namespace

    void QuadratureState::set_stream(void *const stream) {
        if (*stream_ == stream) return;
#ifdef SFEM_ENABLE_CUDA
        // The work queued in the old stream (the last write's kernels) finishes before the new one
        // reads or frees what it wrote.
        if (es_ == EXECUTION_SPACE_DEVICE) cu_prony_stream_synchronize(*stream_);
#endif
        *stream_ = stream;
    }

    void QuadratureState::reset_packed(const int t, void *const stream) {
        // Every block empty: width 0, base 0, so every value decodes to zero. In `stream`, after
        // the kernels already queued there that read or write this tensor.
        Packed &p = packed_[t];
        p.codes   = prony::persistent_buffer<uint8_t>(static_cast<ptrdiff_t>(smesh::compression::kSlack), es_, stream_);
        zero_bytes(p.codes->data(), p.codes->size(), es_, stream);
        zero_bytes(p.base->data(), p.base->size() * sizeof(int32_t), es_, stream);
        zero_bytes(p.width->data(), p.width->size(), es_, stream);
        zero_bytes(p.offset->data(), p.offset->size() * sizeof(uint32_t), es_, stream);
        scales_->data()[2 * t]     = 1;
        scales_->data()[2 * t + 1] = 0;
    }

    void QuadratureState::write_packed_device(const int             t,
                                              const real_t          alpha,
                                              const real_t          b,
                                              const real_t          beta,
                                              const int             stress_bytes,
                                              const void *const     S_n,
                                              const void *const     S_new,
                                              const void *const     ref,
                                              const HistoryRounding rounding,
                                              const uint64_t        seed,
                                              const uint64_t        k0,
                                              void *const           stream) {
#ifdef SFEM_ENABLE_CUDA
        const prony::PackedTensor old     = packed(t);
        const PackedUpdate        u{alpha, b, beta};
        const ptrdiff_t           headers = old.rows * old.n_blocks();
        // The new headers are written while the old ones are read, and replace them after; the
        // codes and headers are held until the next write.
        auto       base   = prony::persistent_buffer<int32_t>(headers, es_, stream_);
        auto       width  = prony::persistent_buffer<uint8_t>(headers, es_, stream_);
        auto       offset = prony::persistent_buffer<uint32_t>(headers, es_, stream_);
        if (!out_of_range_) out_of_range_ = prony::persistent_buffer<uint8_t>(sizeof(unsigned int), es_, stream_);
        auto *const out_of_range = reinterpret_cast<unsigned int *>(out_of_range_->data());
        PackedPlan  plan;
        if (cu_prony_packed_plan(old,
                                 u,
                                 stress_bytes,
                                 S_n,
                                 S_new,
                                 ref,
                                 static_cast<real_t>(scales_->data()[2 * t + 1]),
                                 tolerance_,
                                 requested_[t],
                                 rounding == HistoryRounding::STOCHASTIC,
                                 seed,
                                 k0,
                                 base->data(),
                                 width->data(),
                                 offset->data(),
                                 out_of_range,
                                 &plan,
                                 stream) != SFEM_SUCCESS) {
            SFEM_ERROR("QuadratureState::write_packed_device: the plan failed\n");
        }
        // A pack that met codes outside their blocks' planned range left those values wrong (the
        // pack does not write them, so their neighbours are intact); this plan is the first wait
        // after it.
        if (plan.out_of_range != 0) {
            SFEM_ERROR(
                    "QuadratureState::write_packed_device: an earlier packed write of this store found %u codes outside "
                    "their blocks' planned range and did not store them: the history is wrong\n",
                    plan.out_of_range);
        }
        auto codes = prony::persistent_buffer<uint8_t>(static_cast<ptrdiff_t>(plan.units * 8 + smesh::compression::kSlack), es_, stream_);
        if (cu_prony_packed_pack(old,
                                 u,
                                 stress_bytes,
                                 S_n,
                                 S_new,
                                 ref,
                                 plan.step,
                                 rounding == HistoryRounding::STOCHASTIC,
                                 seed,
                                 k0,
                                 base->data(),
                                 width->data(),
                                 offset->data(),
                                 codes->data(),
                                 out_of_range,
                                 stream) != SFEM_SUCCESS) {
            SFEM_ERROR("QuadratureState::write_packed_device: packing failed\n");
        }
        // The old codes and headers go back to the pool in `stream`, after the kernels that read them.
        Packed &p                  = packed_[t];
        p.codes                    = codes;
        p.base                     = base;
        p.width                    = width;
        p.offset                   = offset;
        scales_->data()[2 * t]     = static_cast<scaling_t>(plan.step);
        scales_->data()[2 * t + 1] = prony::grid_max(plan.max_abs);
        variance_[t]               = rounding == HistoryRounding::STOCHASTIC ? plan.variance : real_t(0);
#else
        (void)t, (void)alpha, (void)b, (void)beta, (void)stress_bytes, (void)S_n, (void)S_new, (void)ref, (void)rounding, (void)seed,
                (void)k0, (void)stream;
        SFEM_ERROR("QuadratureState::write_packed_device: a build without CUDA\n");
#endif
    }

    void QuadratureState::request_step(const int t, const real_t step) {
        if (!is_packed(storage_) || t < 0 || t >= n_tensors_) {
            SFEM_ERROR("QuadratureState::request_step: tensor %d of a packed store only\n", t);
        }
        if (!(step >= 0) || (step > 0 && step != std::ldexp(real_t(1), std::ilogb(step)))) {
            SFEM_ERROR("QuadratureState::request_step: %g is not a power of two\n", (double)step);
        }
        requested_[t] = step;
    }

    prony::Means QuadratureState::means_view() const {
        prony::Means m;
        if (!means_) return m;
        m.data     = means_->data();
        m.n_qp     = n_qp_;
        m.elements = elements_per_mean_;
        m.n_groups = n_groups_;
        return m;
    }

    void QuadratureState::zero(void *const stream) {
        if (is_packed(storage_)) {
            for (int t = 0; t < n_tensors_; t++) reset_packed(t, stream);
            return;
        }
#ifndef SFEM_ENABLE_CUDA
        (void)stream;
#else
        if (es_ == EXECUTION_SPACE_DEVICE) {
            if (cu_prony_zero(data_->size(), data_->data(), scales_ ? scales_->size() : 0, scales(), stream) != SFEM_SUCCESS ||
                (means_ && cu_prony_zero(means_->size() * sizeof(history_mean_t), means_->data(), 0, nullptr, stream) != SFEM_SUCCESS)) {
                SFEM_ERROR("QuadratureState::zero failed on the device\n");
            }
            return;
        }
#endif
        // Zero is the all-zero bit pattern in every storage format.
        std::memset(data_->data(), 0, data_->size());
        if (scales_ && is_grid(storage_)) {
            for (int t = 0; t < n_tensors_; t++) {
                scales_->data()[2 * t]     = 1;
                scales_->data()[2 * t + 1] = 0;
            }
        } else if (scales_) {
            std::fill(scales_->data(), scales_->data() + scales_->size(), scaling_t(1));
        }
        if (means_) std::memset(means_->data(), 0, means_->size() * sizeof(history_mean_t));
    }

    void QuadratureState::zero_tensor(const int t, void *const stream) {
        if (is_packed(storage_)) {
            reset_packed(t, stream);
            return;
        }
        const ptrdiff_t tensor_bytes = values_per_tensor() * n_elements_ * bytes_per_value(storage_);
        uint8_t *const   data        = data_->data() + t * tensor_bytes;
        if (is_grid(storage_)) {
            std::memset(data, 0, tensor_bytes);
            scales_->data()[2 * t]     = 1;
            scales_->data()[2 * t + 1] = 0;
            return;
        }
        scaling_t *const s           = scales_ ? scales_->data() + t * n_elements_ : nullptr;
#ifndef SFEM_ENABLE_CUDA
        (void)stream;
#else
        if (es_ == EXECUTION_SPACE_DEVICE) {
            if (cu_prony_zero(tensor_bytes, data, s ? n_elements_ : 0, s, stream) != SFEM_SUCCESS ||
                (means_ && cu_prony_zero(n_components_ * n_groups_ * sizeof(history_mean_t),
                                         means_view().tensor(t, values_per_tensor()),
                                         0,
                                         nullptr,
                                         stream) != SFEM_SUCCESS)) {
                SFEM_ERROR("QuadratureState::zero_tensor failed on the device\n");
            }
            return;
        }
#endif
        std::memset(data, 0, tensor_bytes);
        if (s) std::fill(s, s + n_elements_, scaling_t(1));
        if (means_) std::memset(means_view().tensor(t, values_per_tensor()), 0, n_components_ * n_groups_ * sizeof(history_mean_t));
    }

    void QuadratureState::copy_tensor(const QuadratureState &src, const int from, const int to, void *const stream) {
        if (src.storage_ != storage_ || src.values_per_tensor() != values_per_tensor() || src.n_elements_ != n_elements_ ||
            src.es_ != es_ || src.n_qp_ != n_qp_ || src.elements_per_mean_ != elements_per_mean_) {
            SFEM_ERROR("QuadratureState::copy_tensor: the two stores do not hold the same kind of tensor\n");
        }
        if (is_packed(storage_)) {
            const Packed &s = src.packed_[from];
            Packed       &d = packed_[to];
            // The code area by value: the source may be this store, and its slot be written next.
            auto codes = prony::persistent_buffer<uint8_t>(s.codes->size(), es_, stream_);
            copy_bytes(codes->data(), s.codes->data(), s.codes->size(), es_, stream);
            d.codes = codes;
            copy_bytes(d.base->data(), s.base->data(), s.base->size() * sizeof(int32_t), es_, stream);
            copy_bytes(d.width->data(), s.width->data(), s.width->size(), es_, stream);
            copy_bytes(d.offset->data(), s.offset->data(), s.offset->size() * sizeof(uint32_t), es_, stream);
            scales_->data()[2 * to]     = src.scales_->data()[2 * from];
            scales_->data()[2 * to + 1] = src.scales_->data()[2 * from + 1];
            return;
        }
        const ptrdiff_t tensor_bytes = values_per_tensor() * n_elements_ * bytes_per_value(storage_);
        const uint8_t  *src_data     = src.data_->data() + from * tensor_bytes;
        uint8_t        *dst_data     = data_->data() + to * tensor_bytes;
        if (is_grid(storage_)) {
            std::memmove(dst_data, src_data, tensor_bytes);
            scales_->data()[2 * to]     = src.scales_->data()[2 * from];
            scales_->data()[2 * to + 1] = src.scales_->data()[2 * from + 1];
            return;
        }
        const scaling_t *src_scales  = src.scales_ ? src.scales_->data() + from * n_elements_ : nullptr;
        scaling_t       *dst_scales  = scales_ ? scales_->data() + to * n_elements_ : nullptr;
#ifndef SFEM_ENABLE_CUDA
        (void)stream;
#else
        if (es_ == EXECUTION_SPACE_DEVICE) {
            if (cu_prony_copy(tensor_bytes, src_data, dst_data, dst_scales ? n_elements_ : 0, src_scales, dst_scales, stream) !=
                        SFEM_SUCCESS ||
                (means_ && cu_prony_copy(n_components_ * n_groups_ * sizeof(history_mean_t),
                                         src.means_view().tensor(from, values_per_tensor()),
                                         means_view().tensor(to, values_per_tensor()),
                                         0,
                                         nullptr,
                                         nullptr,
                                         stream) != SFEM_SUCCESS)) {
                SFEM_ERROR("QuadratureState::copy_tensor failed on the device\n");
            }
            return;
        }
#endif
        std::memcpy(dst_data, src_data, tensor_bytes);
        if (dst_scales) std::memcpy(dst_scales, src_scales, n_elements_ * sizeof(scaling_t));
        if (means_) {
            std::memmove(means_view().tensor(to, values_per_tensor()),
                         src.means_view().tensor(from, values_per_tensor()),
                         n_components_ * n_groups_ * sizeof(history_mean_t));
        }
    }

    void QuadratureState::encode(const int t, const real_t *const values) {
        if (es_ != EXECUTION_SPACE_HOST) SFEM_ERROR("QuadratureState::encode is a host convenience\n");
        if (is_packed(storage_)) {
            const ptrdiff_t n = n_elements_;
            write_packed(t, [&](const ptrdiff_t r, const ptrdiff_t e) { return values[r * n + e]; });
            return;
        }
        dispatch_history_codec(storage_, [&](auto codec) {
            using Codec = decltype(codec);
            prony::Means m = means_view();
            m.data         = means_ ? m.tensor(t, values_per_tensor()) : nullptr;
            prony::encode<Codec>(values_per_tensor(),
                                 n_elements_,
                                 values,
                                 &data<Codec>()[t * values_per_tensor() * n_elements_],
                                 scales_ ? &scales()[Codec::grid ? 2 * t : t * n_elements_] : nullptr,
                                 m,
                                 tolerance_);
            return 0;
        });
    }

    void QuadratureState::decode(const int t, real_t *const values) const {
        if (is_packed(storage_)) {
            auto            v = packed(t);
            const ptrdiff_t n = n_elements_;
            // On the device the tensor comes to the host, which decodes it as its own.
            std::vector<uint8_t>  codes;
            std::vector<int32_t>  base;
            std::vector<uint8_t>  width;
            std::vector<uint32_t> offset;
            if (es_ != EXECUTION_SPACE_HOST) {
                const Packed &p = packed_[t];
                codes           = host_copy(p.codes, es_);
                base            = host_copy(p.base, es_);
                width           = host_copy(p.width, es_);
                offset          = host_copy(p.offset, es_);
                v.codes         = codes.data();
                v.base          = base.data();
                v.width         = width.data();
                v.offset        = offset.data();
            }
#pragma omp parallel for collapse(2)
            for (ptrdiff_t r = 0; r < v.rows; r++) {
                for (ptrdiff_t e = 0; e < n; e++) values[r * n + e] = v.value(r, e);
            }
            return;
        }
        const ptrdiff_t  tensor_bytes = values_per_tensor() * n_elements_ * bytes_per_value(storage_);
        const uint8_t   *data         = data_->data() + t * tensor_bytes;
        const scaling_t *s            = scales_ ? scales_->data() + (is_grid(storage_) ? 2 * t : t * n_elements_) : nullptr;
        // On the device the encoded tensor and its scales come to the host, which decodes them
        // as it does its own.
        prony::Means m = means_view();
        m.data         = means_ ? m.tensor(t, values_per_tensor()) : nullptr;
        std::vector<uint8_t>        host_data;
        std::vector<scaling_t>      host_scales;
        std::vector<history_mean_t> host_means;
        if (es_ != EXECUTION_SPACE_HOST) {
#ifdef SFEM_ENABLE_CUDA
            host_data.resize(tensor_bytes);
            if (s) host_scales.resize(n_elements_);
            if (cudaMemcpy(host_data.data(), data, tensor_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                (s && cudaMemcpy(host_scales.data(), s, n_elements_ * sizeof(scaling_t), cudaMemcpyDeviceToHost) != cudaSuccess)) {
                SFEM_ERROR("QuadratureState::decode: copying the tensor from the device failed\n");
            }
            data = host_data.data();
            if (s) s = host_scales.data();
            if (m.data) {
                host_means.resize(n_components_ * n_groups_);
                if (cudaMemcpy(host_means.data(), m.data, host_means.size() * sizeof(history_mean_t), cudaMemcpyDeviceToHost) !=
                    cudaSuccess) {
                    SFEM_ERROR("QuadratureState::decode: copying the means from the device failed\n");
                }
                m.data = host_means.data();
            }
#else
            SFEM_ERROR("QuadratureState::decode: device state without CUDA\n");
#endif
        }
        dispatch_history_codec(storage_, [&](auto codec) {
            using Codec = decltype(codec);
            prony::decode<Codec>(
                    values_per_tensor(), n_elements_, reinterpret_cast<const typename Codec::storage_t *>(data), s, values, m);
            return 0;
        });
    }

    std::size_t QuadratureState::packed_bytes() const {
        if (is_packed(storage_)) return bytes();
        if (es_ != EXECUTION_SPACE_HOST || !is_integer(storage_)) return 0;
        const std::size_t side = (scales_ ? scales_->size() * sizeof(scaling_t) : 0) +
                                 (means_ ? means_->size() * sizeof(history_mean_t) : 0);
        const ptrdiff_t rows = static_cast<ptrdiff_t>(n_tensors_) * values_per_tensor();
        const ptrdiff_t n    = n_elements_;
        constexpr std::size_t header = sizeof(int32_t) + sizeof(uint8_t) + sizeof(uint32_t);  // as Packed's base, width, offset
        std::size_t           codes  = static_cast<std::size_t>(n_tensors_) * smesh::compression::kSlack;
        dispatch_history_codec(storage_, [&](auto codec) {
            using Codec = decltype(codec);
            if constexpr (Codec::integer) {
                const auto *const h = data<Codec>();
#pragma omp parallel for reduction(+ : codes)
                for (ptrdiff_t r = 0; r < rows; r++) {
                    for (ptrdiff_t e0 = 0; e0 < n; e0 += prony::PACKED_BLOCK) {
                        const ptrdiff_t nb = std::min(prony::PACKED_BLOCK, n - e0);
                        int64_t         lo = h[r * n + e0], hi = lo;
                        for (ptrdiff_t l = 1; l < nb; l++) {
                            const int64_t v = h[r * n + e0 + l];
                            lo              = std::min(lo, v);
                            hi              = std::max(hi, v);
                        }
                        const int w = smesh::compression::bit_width(static_cast<uint64_t>(hi - lo));
                        codes += header + prony::packed_block_bytes(nb, w);
                    }
                }
            }
            return 0;
        });
        return codes + side;
    }

    int QuadratureState::write_state(const std::string &prefix) const {
        if (is_packed(storage_)) {
            // Per tensor its code area, whose size the .packed file records, and its headers.
            std::vector<std::pair<std::string, double>> sizes;
            for (int t = 0; t < n_tensors_; t++) {
                const Packed     &p = packed_[t];
                const std::string k = prefix + ".t" + std::to_string(t);
                sizes.push_back({"codes_" + std::to_string(t), (double)p.codes->size()});
                if (write_state_buffer(smesh::Path(k + ".codes"), p.codes) || write_state_buffer(smesh::Path(k + ".base"), p.base) ||
                    write_state_buffer(smesh::Path(k + ".width"), p.width) || write_state_buffer(smesh::Path(k + ".offset"), p.offset)) {
                    return SFEM_FAILURE;
                }
            }
            if (write_state_numbers(smesh::Path(prefix + ".packed"), sizes)) return SFEM_FAILURE;
            return write_state_buffer(smesh::Path(prefix + ".scales"), scales_);
        }
        // The unscaled formats hold no scales (is_scaled), so they write no .scales file.
        if (write_state_buffer(smesh::Path(prefix + ".values"), data_) ||
            (scales_ && write_state_buffer(smesh::Path(prefix + ".scales"), scales_))) {
            return SFEM_FAILURE;
        }
        return means_ ? write_state_buffer(smesh::Path(prefix + ".means"), means_) : SFEM_SUCCESS;
    }

    int QuadratureState::read_state(const std::string &prefix) {
        if (is_packed(storage_)) {
            std::map<std::string, double> sizes;
            if (read_state_numbers(smesh::Path(prefix + ".packed"), sizes)) return SFEM_FAILURE;
            for (int t = 0; t < n_tensors_; t++) {
                double bytes = 0;
                if (state_number(sizes, ("codes_" + std::to_string(t)).c_str(), &bytes)) return SFEM_FAILURE;
                Packed           &p = packed_[t];
                const std::string k = prefix + ".t" + std::to_string(t);
                p.codes             = prony::persistent_buffer<uint8_t>(static_cast<ptrdiff_t>(bytes), es_, stream_);
                if (read_state_buffer(smesh::Path(k + ".codes"), p.codes) || read_state_buffer(smesh::Path(k + ".base"), p.base) ||
                    read_state_buffer(smesh::Path(k + ".width"), p.width) || read_state_buffer(smesh::Path(k + ".offset"), p.offset)) {
                    return SFEM_FAILURE;
                }
            }
            return read_state_buffer(smesh::Path(prefix + ".scales"), scales_);
        }
        if (read_state_buffer(smesh::Path(prefix + ".values"), data_) ||
            (scales_ && read_state_buffer(smesh::Path(prefix + ".scales"), scales_))) {
            return SFEM_FAILURE;
        }
        return means_ ? read_state_buffer(smesh::Path(prefix + ".means"), means_) : SFEM_SUCCESS;
    }

}  // namespace sfem
