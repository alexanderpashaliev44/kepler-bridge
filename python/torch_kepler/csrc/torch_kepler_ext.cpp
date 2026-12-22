#include "kepler/hal.hpp"
#include "kepler/blas.hpp"

#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/EmptyTensor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/view_native.h>
#include <c10/core/Allocator.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

thread_local c10::DeviceIndex g_current_device = 0;

// Transparent execution telemetry (proves native GPU vs CPU fallback with zero hiding!)
std::atomic<uint64_t> g_native_gpu_ops{0};
std::atomic<uint64_t> g_cpu_fallback_ops{0};
std::atomic<uint64_t> g_peer_transfers{0};
std::mutex g_fb_mu;
std::unordered_map<std::string, uint64_t> g_fallback_hist;

void record_fallback(const char* op_name) {
    g_cpu_fallback_ops++;
    std::lock_guard<std::mutex> lk(g_fb_mu);
    g_fallback_hist[op_name ? op_name : "unknown"]++;
}

struct KeplerAllocContext {
    int dev;
    kepler::CUdeviceptr ptr;
};

void kepler_deleter(void* ctx_void) {
    auto* ctx = static_cast<KeplerAllocContext*>(ctx_void);
    if (!ctx) return;
    if (ctx->ptr != 0 && kepler::KeplerHAL::instance().is_initialized()) {
        kepler::KeplerHAL::instance().free(ctx->dev, ctx->ptr);
    }
    delete ctx;
}

struct KeplerTorchAllocator final : public c10::Allocator {
    c10::DataPtr allocate(size_t n) override {
        auto& hal = kepler::KeplerHAL::instance();
        if (!hal.is_initialized()) hal.initialize();
        int dev = static_cast<int>(g_current_device);
        if (dev < 0 || dev >= hal.device_count()) dev = 0;
        if (n == 0) {
            return {nullptr, nullptr, &kepler_deleter, c10::Device(c10::DeviceType::PrivateUse1, dev)};
        }
        kepler::CUdeviceptr dptr = hal.alloc(dev, n);
        auto* ctx = new KeplerAllocContext{dev, dptr};
        return {reinterpret_cast<void*>(dptr), ctx, &kepler_deleter,
                c10::Device(c10::DeviceType::PrivateUse1, dev)};
    }

    c10::DeleterFnPtr raw_deleter() const override {
        return nullptr;
    }

    void copy_data(void* dest, const void* src, std::size_t count) const override {
        if (count == 0) return;
        int dev = static_cast<int>(g_current_device);
        kepler::KeplerHAL::instance().memcpy_dtod(
            dev,
            reinterpret_cast<kepler::CUdeviceptr>(dest),
            reinterpret_cast<kepler::CUdeviceptr>(src),
            count, false);
    }
};

static KeplerTorchAllocator g_kepler_allocator;
REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_kepler_allocator);

struct KeplerGuardImpl final : public c10::impl::DeviceGuardImplInterface {
    c10::DeviceType type() const override { return c10::DeviceType::PrivateUse1; }

    c10::Device exchangeDevice(c10::Device d) const override {
        auto old = c10::Device(c10::DeviceType::PrivateUse1, g_current_device);
        g_current_device = d.index() >= 0 ? d.index() : 0;
        if (kepler::KeplerHAL::instance().is_initialized()) {
            kepler::KeplerHAL::instance().set_device(g_current_device);
        }
        return old;
    }

    c10::Device getDevice() const override {
        return c10::Device(c10::DeviceType::PrivateUse1, g_current_device);
    }

    void setDevice(c10::Device d) const override {
        g_current_device = d.index() >= 0 ? d.index() : 0;
        if (kepler::KeplerHAL::instance().is_initialized()) {
            kepler::KeplerHAL::instance().set_device(g_current_device);
        }
    }

    void uncheckedSetDevice(c10::Device d) const noexcept override {
        g_current_device = d.index() >= 0 ? d.index() : 0;
    }

    c10::Stream getStream(c10::Device d) const override {
        return c10::Stream(c10::Stream::DEFAULT, d);
    }

    c10::Stream getDefaultStream(c10::Device d) const override {
        return c10::Stream(c10::Stream::DEFAULT, d);
    }

    c10::Stream exchangeStream(c10::Stream s) const override {
        return c10::Stream(c10::Stream::DEFAULT, s.device());
    }

    c10::DeviceIndex deviceCount() const noexcept override {
        try {
            auto& hal = kepler::KeplerHAL::instance();
            if (!hal.is_initialized()) hal.initialize();
            return static_cast<c10::DeviceIndex>(hal.device_count());
        } catch (...) {
            return 0;
        }
    }

    void synchronizeStream(const c10::Stream& s) const override {
        if (kepler::KeplerHAL::instance().is_initialized()) {
            kepler::KeplerHAL::instance().synchronize(s.device_index());
        }
    }
};

C10_REGISTER_GUARD_IMPL(PrivateUse1, KeplerGuardImpl);

// Required by PyTorch 2.x Autograd Engine (enables native loss.backward() on kepler devices!)
struct KeplerHooksInterface final : public at::PrivateUse1HooksInterface {
    bool isBuilt() const override { return true; }

    bool isAvailable() const override {
        try {
            auto& hal = kepler::KeplerHAL::instance();
            if (!hal.is_initialized()) hal.initialize();
            return hal.device_count() > 0;
        } catch (...) {
            return false;
        }
    }

    bool hasPrimaryContext(c10::DeviceIndex device_index) const override {
        auto& hal = kepler::KeplerHAL::instance();
        if (!hal.is_initialized()) {
            try { hal.initialize(); } catch (...) { return false; }
        }
        return device_index >= 0 && device_index < hal.device_count();
    }

    void init() const override {
        auto& hal = kepler::KeplerHAL::instance();
        if (!hal.is_initialized()) hal.initialize();
    }

    const at::Generator& getDefaultGenerator(c10::DeviceIndex) const override {
        return at::detail::getDefaultCPUGenerator();
    }

    at::Generator getNewGenerator(c10::DeviceIndex) const override {
        return at::detail::createCPUGenerator();
    }

    at::Device getDeviceFromPtr(void*) const override {
        return at::Device(c10::DeviceType::PrivateUse1, g_current_device);
    }

    void resizePrivateUse1Bytes(const c10::Storage& storage, size_t newsize) const override {
        if (newsize <= storage.nbytes()) return;
        auto* impl = storage.unsafeGetStorageImpl();
        const c10::DeviceGuard guard(storage.device());
        auto new_data = g_kepler_allocator.allocate(newsize);
        size_t copy_n = std::min(storage.nbytes(), newsize);
        if (copy_n > 0 && storage.data_ptr().get() && new_data.get()) {
            g_kepler_allocator.copy_data(new_data.get(), storage.data_ptr().get(), copy_n);
        }
        impl->set_data_ptr_noswap(std::move(new_data));
        impl->set_nbytes(newsize);
    }
};

static bool g_kepler_hooks_registered = []() {
    if (!at::isPrivateUse1HooksRegistered()) {
        at::RegisterPrivateUse1HooksInterface(new KeplerHooksInterface());
    }
    return true;
}();

// Helpers
inline int dev_of(const at::Tensor& t) {
    return t.device().index() >= 0 ? static_cast<int>(t.device().index()) : 0;
}

inline kepler::CUdeviceptr ptr_of(const at::Tensor& t) {
    return reinterpret_cast<kepler::CUdeviceptr>(t.data_ptr());
}

at::Tensor kepler_empty_strided(
    at::IntArrayRef size,
    at::IntArrayRef stride,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout>,
    std::optional<at::Device> device_opt,
    std::optional<bool>) {
    auto dtype = c10::dtype_or_default(dtype_opt);
    auto device = device_opt.value_or(c10::Device(c10::DeviceType::PrivateUse1, g_current_device));
    if (device.index() < 0) device = c10::Device(c10::DeviceType::PrivateUse1, g_current_device);
    const c10::DeviceGuard guard(device);
    return at::detail::empty_strided_generic(size, stride, &g_kepler_allocator,
                                             c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
                                             dtype);
}

at::Tensor kepler_empty_memory_format(
    at::IntArrayRef size,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout>,
    std::optional<at::Device> device_opt,
    std::optional<bool>,
    std::optional<at::MemoryFormat> memory_format_opt) {
    auto dtype = c10::dtype_or_default(dtype_opt);
    auto device = device_opt.value_or(c10::Device(c10::DeviceType::PrivateUse1, g_current_device));
    if (device.index() < 0) device = c10::Device(c10::DeviceType::PrivateUse1, g_current_device);
    const c10::DeviceGuard guard(device);
    return at::detail::empty_generic(size, &g_kepler_allocator,
                                     c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
                                     dtype, memory_format_opt);
}

static at::Tensor materialize_kepler_to_cpu(const at::Tensor& t) {
    auto& hal = kepler::KeplerHAL::instance();
    const int dev = dev_of(t);
    hal.synchronize(dev);
    const auto& storage = t.storage();
    const size_t nbytes = storage.nbytes();
    at::Tensor raw = at::empty({static_cast<int64_t>(nbytes)},
                               at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    if (nbytes > 0) {
        hal.memcpy_dtoh(dev, raw.data_ptr(),
                        reinterpret_cast<kepler::CUdeviceptr>(storage.data_ptr().get()),
                        nbytes, false);
    }
    at::Tensor view = at::empty({0}, at::TensorOptions().dtype(t.scalar_type()).device(at::kCPU));
    view.set_(raw.storage(), t.storage_offset(), t.sizes(), t.strides());
    return view.contiguous();
}

at::Tensor kepler_copy_from(const at::Tensor& self, const at::Tensor& dst, bool) {
    if (self.numel() == 0) return dst;
    auto& hal = kepler::KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();

    const bool src_kb = (self.device().type() == c10::DeviceType::PrivateUse1);
    const bool dst_kb = (dst.device().type() == c10::DeviceType::PrivateUse1);

    // Fast GPU 2D transpose path when copying a contiguous transposed 2D float32 tensor onto same GPU!
    if (src_kb && dst_kb && dev_of(self) == dev_of(dst) &&
        self.scalar_type() == at::kFloat && dst.scalar_type() == at::kFloat &&
        dst.is_contiguous() && self.dim() == 2 &&
        self.stride(0) == 1 && self.stride(1) == self.size(0)) {
        kepler::KeplerBLAS::instance().transpose_2d_f32(
            dev_of(dst), ptr_of(self), ptr_of(dst),
            static_cast<int>(self.size(1)), static_cast<int>(self.size(0)));
        g_native_gpu_ops++;
        return dst;
    }

    // Fast GPU same-device dtype conversion (FP16/BF16 <-> FP32)
    if (src_kb && dst_kb && dev_of(self) == dev_of(dst) &&
        self.is_contiguous() && dst.is_contiguous()) {
        auto& blas = kepler::KeplerBLAS::instance();
        int d = dev_of(dst);
        if (self.scalar_type() == at::kHalf && dst.scalar_type() == at::kFloat) {
            blas.unpack_f16_to_f32(d, ptr_of(self), ptr_of(dst), self.numel());
            g_native_gpu_ops++;
            return dst;
        }
        if (self.scalar_type() == at::kFloat && dst.scalar_type() == at::kHalf) {
            blas.pack_f32_to_f16(d, ptr_of(self), ptr_of(dst), self.numel());
            g_native_gpu_ops++;
            return dst;
        }
        if (self.scalar_type() == at::kBFloat16 && dst.scalar_type() == at::kFloat) {
            blas.unpack_bf16_to_f32(d, ptr_of(self), ptr_of(dst), self.numel());
            g_native_gpu_ops++;
            return dst;
        }
        if (self.scalar_type() == at::kFloat && dst.scalar_type() == at::kBFloat16) {
            blas.pack_f32_to_bf16(d, ptr_of(self), ptr_of(dst), self.numel());
            g_native_gpu_ops++;
            return dst;
        }
    }

    if (self.scalar_type() != dst.scalar_type() || !self.is_contiguous() || !dst.is_contiguous()) {
        at::Tensor src_cpu = src_kb ? materialize_kepler_to_cpu(self) : self.contiguous();
        at::Tensor conv = src_cpu.to(dst.scalar_type()).contiguous();
        if (dst_kb && dst.is_contiguous()) {
            hal.memcpy_htod(dev_of(dst), ptr_of(dst), conv.data_ptr(), conv.nbytes(), false);
            return dst;
        }
        if (dst_kb) {
            const int ddev = dev_of(dst);
            hal.synchronize(ddev);
            const auto& dstore = dst.storage();
            const size_t dnbytes = dstore.nbytes();
            at::Tensor raw = at::empty({static_cast<int64_t>(dnbytes)},
                                       at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            if (dnbytes > 0) {
                hal.memcpy_dtoh(ddev, raw.data_ptr(),
                                reinterpret_cast<kepler::CUdeviceptr>(dstore.data_ptr().get()),
                                dnbytes, false);
            }
            at::Tensor dst_view = at::empty({0}, at::TensorOptions().dtype(dst.scalar_type()).device(at::kCPU));
            dst_view.set_(raw.storage(), dst.storage_offset(), dst.sizes(), dst.strides());
            dst_view.copy_(conv);
            if (dnbytes > 0) {
                hal.memcpy_htod(ddev, reinterpret_cast<kepler::CUdeviceptr>(dstore.data_ptr().get()),
                                raw.data_ptr(), dnbytes, false);
            }
            return dst;
        }
        dst.copy_(conv);
        return dst;
    }

    const size_t nbytes = self.nbytes();
    if (!src_kb && dst_kb) {
        hal.memcpy_htod(dev_of(dst), ptr_of(dst), self.data_ptr(), nbytes, false);
    } else if (src_kb && !dst_kb) {
        hal.synchronize(dev_of(self));
        hal.memcpy_dtoh(dev_of(self), dst.data_ptr(), ptr_of(self), nbytes, false);
    } else if (src_kb && dst_kb) {
        int sdev = dev_of(self), ddev = dev_of(dst);
        if (sdev == ddev) {
            hal.memcpy_dtod(ddev, ptr_of(dst), ptr_of(self), nbytes, false);
        } else {
            g_peer_transfers++;
            hal.memcpy_peer(ddev, ptr_of(dst), sdev, ptr_of(self), nbytes);
        }
    } else {
        std::memcpy(dst.data_ptr(), self.data_ptr(), nbytes);
    }
    return dst;
}

at::Tensor& kepler_copy_(at::Tensor& self, const at::Tensor& src, bool non_blocking) {
    kepler_copy_from(src, self, non_blocking);
    return self;
}

const at::Tensor& kepler_resize_(
    const at::Tensor& self,
    at::IntArrayRef size,
    std::optional<at::MemoryFormat>) {
    auto* impl = self.unsafeGetTensorImpl();
    impl->set_sizes_contiguous(size);
    const size_t storage_nbytes = static_cast<size_t>(impl->numel()) * impl->dtype().itemsize();
    if (impl->storage().nbytes() < storage_nbytes) {
        const c10::DeviceGuard guard(self.device());
        auto new_storage = c10::Storage(
            c10::Storage::use_byte_size_t(),
            storage_nbytes,
            &g_kepler_allocator,
            true);
        impl->set_storage_keep_dtype(std::move(new_storage));
    }
    return self;
}

at::Tensor kepler_copy_from_and_resize(const at::Tensor& self, const at::Tensor& dst) {
    kepler_resize_(dst, self.sizes(), std::nullopt);
    return kepler_copy_from(self, dst, false);
}

// ============================================================================
// Native Kepler SMX Compute Kernels (Forward + Backward — Zero Shortcuts!)
// ============================================================================
at::Tensor kepler_mm(const at::Tensor& self, const at::Tensor& mat2) {
    TORCH_CHECK(self.dim() == 2 && mat2.dim() == 2, "kepler_mm expects 2D tensors");
    const int dev = dev_of(self);
    auto& hal = kepler::KeplerHAL::instance();
    auto& blas = kepler::KeplerBLAS::instance();

    const bool a_f16  = (self.scalar_type() == at::kHalf);
    const bool a_bf16 = (self.scalar_type() == at::kBFloat16);
    const bool b_f16  = (mat2.scalar_type() == at::kHalf);
    const bool b_bf16 = (mat2.scalar_type() == at::kBFloat16);
    if (a_f16 || a_bf16 || b_f16 || b_bf16) {
        int M = static_cast<int>(self.size(0));
        int K = static_cast<int>(self.size(1));
        int N = static_cast<int>(mat2.size(1));

        bool ta = false, tb = false;
        int lda = K, ldb = N;
        at::Tensor a_src = self, b_src = mat2;

        if (a_src.stride(1) == 1 && a_src.stride(0) >= K) { ta = false; lda = static_cast<int>(a_src.stride(0)); }
        else if (a_src.stride(0) == 1 && a_src.stride(1) >= M) { ta = true; lda = static_cast<int>(a_src.stride(1)); }
        else { a_src = a_src.contiguous(); ta = false; lda = K; }

        if (b_src.stride(1) == 1 && b_src.stride(0) >= N) { tb = false; ldb = static_cast<int>(b_src.stride(0)); }
        else if (b_src.stride(0) == 1 && b_src.stride(1) >= K) { tb = true; ldb = static_cast<int>(b_src.stride(1)); }
        else { b_src = b_src.contiguous(); tb = false; ldb = N; }

        kepler::CUdeviceptr dA = 0, dB = 0;
        bool freeA = false, freeB = false;

        if (a_f16 || a_bf16) {
            size_t elemsA = size_t(ta ? K : M) * size_t(lda);
            dA = hal.alloc(dev, elemsA * 4); freeA = true;
            if (a_f16) blas.unpack_f16_to_f32(dev, ptr_of(a_src), dA, elemsA);
            else       blas.unpack_bf16_to_f32(dev, ptr_of(a_src), dA, elemsA);
        } else {
            dA = ptr_of(a_src);
        }

        if (b_f16 || b_bf16) {
            size_t elemsB = size_t(tb ? N : K) * size_t(ldb);
            dB = hal.alloc(dev, elemsB * 4); freeB = true;
            if (b_f16) blas.unpack_f16_to_f32(dev, ptr_of(b_src), dB, elemsB);
            else       blas.unpack_bf16_to_f32(dev, ptr_of(b_src), dB, elemsB);
        } else {
            dB = ptr_of(b_src);
        }

        const auto out_dtype = self.scalar_type();
        auto out = kepler_empty_memory_format({M, N}, out_dtype, std::nullopt, self.device(), std::nullopt, std::nullopt);
        if (out_dtype == at::kFloat) {
            blas.sgemm(dev, ta, tb, M, N, K, 1.0f, dA, lda, dB, ldb, 0.0f, ptr_of(out), N, kepler::SgemmVariant::Smx64x64Vec);
        } else {
            kepler::CUdeviceptr dC = hal.alloc(dev, size_t(M) * N * 4);
            blas.sgemm(dev, ta, tb, M, N, K, 1.0f, dA, lda, dB, ldb, 0.0f, dC, N, kepler::SgemmVariant::Smx64x64Vec);
            if (out_dtype == at::kHalf) blas.pack_f32_to_f16(dev, dC, ptr_of(out), size_t(M) * N);
            else                        blas.pack_f32_to_bf16(dev, dC, ptr_of(out), size_t(M) * N);
            hal.free(dev, dC);
        }
        if (freeA) hal.free(dev, dA);
        if (freeB) hal.free(dev, dB);
        g_native_gpu_ops++;
        return out;
    }

    if (self.scalar_type() != at::kFloat || mat2.scalar_type() != at::kFloat) {
        record_fallback("aten::mm(non_f32)");
        return at::mm(self.to(at::kCPU), mat2.to(at::kCPU)).to(self.device());
    }

    bool ta = false, tb = false;
    at::Tensor A = self, B = mat2;
    int M = static_cast<int>(A.size(0));
    int K = static_cast<int>(A.size(1));
    int N = static_cast<int>(B.size(1));
    int lda = K, ldb = N;

    if (A.stride(1) == 1 && A.stride(0) >= K) { ta = false; lda = static_cast<int>(A.stride(0)); }
    else if (A.stride(0) == 1 && A.stride(1) >= M) { ta = true; lda = static_cast<int>(A.stride(1)); }
    else { A = A.contiguous(); ta = false; lda = K; }

    if (B.stride(1) == 1 && B.stride(0) >= N) { tb = false; ldb = static_cast<int>(B.stride(0)); }
    else if (B.stride(0) == 1 && B.stride(1) >= K) { tb = true; ldb = static_cast<int>(B.stride(1)); }
    else { B = B.contiguous(); tb = false; ldb = N; }

    auto out = kepler_empty_memory_format({M, N}, at::kFloat, std::nullopt, self.device(), std::nullopt, std::nullopt);
    blas.sgemm(dev, ta, tb, M, N, K, 1.0f, ptr_of(A), lda, ptr_of(B), ldb, 0.0f, ptr_of(out), N,
               kepler::SgemmVariant::Smx64x64Vec);
    g_native_gpu_ops++;
    return out;
}

at::Tensor kepler_addmm(const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
                        const at::Scalar& beta, const at::Scalar& alpha) {
    if (self.scalar_type() == at::kFloat && mat1.scalar_type() == at::kFloat && mat2.scalar_type() == at::kFloat &&
        self.dim() == 1 && self.size(0) == mat2.size(1) && self.is_contiguous() &&
        beta.toFloat() == 1.0f && alpha.toFloat() == 1.0f) {
        const int dev = dev_of(mat1);
        at::Tensor A = mat1, B = mat2;
        int M = static_cast<int>(A.size(0)), K = static_cast<int>(A.size(1)), N = static_cast<int>(B.size(1));
        bool ta = false, tb = false;
        int lda = K, ldb = N;
        if (A.stride(1) == 1 && A.stride(0) >= K) { ta = false; lda = static_cast<int>(A.stride(0)); }
        else if (A.stride(0) == 1 && A.stride(1) >= M) { ta = true; lda = static_cast<int>(A.stride(1)); }
        else { A = A.contiguous(); lda = K; }

        if (B.stride(1) == 1 && B.stride(0) >= N) { tb = false; ldb = static_cast<int>(B.stride(0)); }
        else if (B.stride(0) == 1 && B.stride(1) >= K) { tb = true; ldb = static_cast<int>(B.stride(1)); }
        else { B = B.contiguous(); ldb = N; }

        auto out = kepler_empty_memory_format({M, N}, at::kFloat, std::nullopt, mat1.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().sgemm(dev, ta, tb, M, N, K, 1.0f, ptr_of(A), lda, ptr_of(B), ldb,
                                             0.0f, ptr_of(out), N, kepler::SgemmVariant::Smx64x64Vec, ptr_of(self),
                                             kepler::Activation::None);
        g_native_gpu_ops++;
        return out;
    }
    auto prod = kepler_mm(mat1, mat2);
    if (alpha.toFloat() != 1.0f) prod = prod * alpha;
    return self * beta + prod;
}

at::Tensor kepler_bmm(const at::Tensor& self, const at::Tensor& mat2) {
    TORCH_CHECK(self.dim() == 3 && mat2.dim() == 3, "kepler_bmm expects 3D tensors");
    if (self.scalar_type() != at::kFloat || mat2.scalar_type() != at::kFloat) {
        record_fallback("aten::bmm(non_f32)");
        return at::bmm(self.to(at::kCPU), mat2.to(at::kCPU)).to(self.device());
    }
    const int dev = dev_of(self);
    at::Tensor A = self.contiguous();
    at::Tensor B = mat2.contiguous();
    int batch = static_cast<int>(A.size(0));
    int M = static_cast<int>(A.size(1));
    int K = static_cast<int>(A.size(2));
    int N = static_cast<int>(B.size(2));
    auto out = kepler_empty_memory_format({batch, M, N}, at::kFloat, std::nullopt, self.device(), std::nullopt, std::nullopt);

    auto& blas = kepler::KeplerBLAS::instance();
    kepler::CUdeviceptr pA = ptr_of(A), pB = ptr_of(B), pC = ptr_of(out);
    size_t sA = size_t(M) * K * 4, sB = size_t(K) * N * 4, sC = size_t(M) * N * 4;
    for (int i = 0; i < batch; ++i) {
        blas.sgemm(dev, false, false, M, N, K, 1.0f, pA + i * sA, K, pB + i * sB, N, 0.0f, pC + i * sC, N,
                   kepler::SgemmVariant::Smx64x64Vec);
    }
    g_native_gpu_ops++;
    return out;
}

at::Tensor kepler_add_tensor(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
    if (self.scalar_type() == at::kFloat && other.scalar_type() == at::kFloat &&
        self.device() == other.device()) {
        if (self.sizes() == other.sizes()) {
            at::Tensor a = self.contiguous(), b = other.contiguous();
            auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().add_f32(dev_of(a), ptr_of(a), ptr_of(b), ptr_of(out), a.numel(), alpha.toFloat());
            g_native_gpu_ops++;
            return out;
        }
        // Broadcast [..., C] + [C]
        if (other.dim() == 1 && self.dim() >= 2 && self.size(-1) == other.size(0)) {
            at::Tensor a = self.contiguous(), b = other.contiguous();
            int cols = static_cast<int>(a.size(-1));
            int rows = static_cast<int>(a.numel() / cols);
            auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().add_bias_row_f32(dev_of(a), ptr_of(a), ptr_of(b), ptr_of(out), rows, cols, alpha.toFloat());
            g_native_gpu_ops++;
            return out;
        }
        // Broadcast scalar tensor
        if (other.numel() == 1) {
            float v = other.cpu().item<float>() * alpha.toFloat();
            at::Tensor a = self.contiguous();
            auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().add_scalar_f32(dev_of(a), ptr_of(a), ptr_of(out), a.numel(), v);
            g_native_gpu_ops++;
            return out;
        }
    }
    record_fallback("aten::add.Tensor");
    return at::add(self.to(at::kCPU), other.to(at::kCPU), alpha).to(self.device());
}

at::Tensor& kepler_add_inplace(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
    if (self.scalar_type() == at::kFloat && other.scalar_type() == at::kFloat &&
        self.device() == other.device() && self.is_contiguous() && self.sizes() == other.sizes()) {
        at::Tensor b = other.contiguous();
        kepler::KeplerBLAS::instance().add_f32(dev_of(self), ptr_of(self), ptr_of(b), ptr_of(self), self.numel(), alpha.toFloat());
        g_native_gpu_ops++;
        return self;
    }
    at::Tensor res = kepler_add_tensor(self, other, alpha);
    kepler_copy_from(res, self, false);
    return self;
}

at::Tensor kepler_add_scalar(const at::Tensor& self, const at::Scalar& other, const at::Scalar& alpha) {
    if (self.scalar_type() == at::kFloat) {
        at::Tensor a = self.contiguous();
        auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().add_scalar_f32(dev_of(a), ptr_of(a), ptr_of(out), a.numel(), other.toFloat() * alpha.toFloat());
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::add.Scalar");
    return at::add(self.to(at::kCPU), other, alpha).to(self.device());
}

at::Tensor kepler_sub_tensor(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
    if (self.scalar_type() == at::kFloat && other.scalar_type() == at::kFloat &&
        self.sizes() == other.sizes() && self.device() == other.device()) {
        at::Tensor a = self.contiguous(), b = other.contiguous();
        auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
        if (alpha.toFloat() == 1.0f) {
            kepler::KeplerBLAS::instance().sub_f32(dev_of(a), ptr_of(a), ptr_of(b), ptr_of(out), a.numel());
        } else {
            kepler::KeplerBLAS::instance().add_f32(dev_of(a), ptr_of(a), ptr_of(b), ptr_of(out), a.numel(), -alpha.toFloat());
        }
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::sub.Tensor");
    return at::sub(self.to(at::kCPU), other.to(at::kCPU), alpha).to(self.device());
}

at::Tensor kepler_mul_tensor(const at::Tensor& self, const at::Tensor& other) {
    if (self.scalar_type() == at::kFloat && other.scalar_type() == at::kFloat &&
        self.device() == other.device()) {
        if (self.sizes() == other.sizes()) {
            at::Tensor a = self.contiguous(), b = other.contiguous();
            auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().mul_f32(dev_of(a), ptr_of(a), ptr_of(b), ptr_of(out), a.numel());
            g_native_gpu_ops++;
            return out;
        }
        if (other.numel() == 1) {
            float s = other.cpu().item<float>();
            at::Tensor a = self.contiguous();
            auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().scale_f32(dev_of(a), ptr_of(a), ptr_of(out), a.numel(), s);
            g_native_gpu_ops++;
            return out;
        }
        if (self.numel() == 1) {
            float s = self.cpu().item<float>();
            at::Tensor b = other.contiguous();
            auto out = kepler_empty_memory_format(b.sizes(), at::kFloat, std::nullopt, b.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().scale_f32(dev_of(b), ptr_of(b), ptr_of(out), b.numel(), s);
            g_native_gpu_ops++;
            return out;
        }
        if (other.dim() == 1 && self.dim() >= 2 && self.size(-1) == other.size(0)) {
            at::Tensor a = self.contiguous(), b = other.contiguous();
            int cols = static_cast<int>(a.size(-1));
            int rows = static_cast<int>(a.numel() / cols);
            auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().mul_bias_row_f32(dev_of(a), ptr_of(a), ptr_of(b), ptr_of(out), rows, cols);
            g_native_gpu_ops++;
            return out;
        }
    }
    record_fallback("aten::mul.Tensor");
    return at::mul(self.to(at::kCPU), other.to(at::kCPU)).to(self.device());
}

at::Tensor& kepler_mul_inplace(at::Tensor& self, const at::Tensor& other) {
    if (self.scalar_type() == at::kFloat && other.scalar_type() == at::kFloat &&
        self.device() == other.device() && self.is_contiguous() && self.sizes() == other.sizes()) {
        at::Tensor b = other.contiguous();
        kepler::KeplerBLAS::instance().mul_f32(dev_of(self), ptr_of(self), ptr_of(b), ptr_of(self), self.numel());
        g_native_gpu_ops++;
        return self;
    }
    at::Tensor res = kepler_mul_tensor(self, other);
    kepler_copy_from(res, self, false);
    return self;
}

at::Tensor kepler_mul_scalar(const at::Tensor& self, const at::Scalar& other) {
    if (self.scalar_type() == at::kFloat) {
        at::Tensor a = self.contiguous();
        auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().scale_f32(dev_of(a), ptr_of(a), ptr_of(out), a.numel(), other.toFloat());
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::mul.Scalar");
    return at::mul(self.to(at::kCPU), other).to(self.device());
}

at::Tensor kepler_div_tensor(const at::Tensor& self, const at::Tensor& other) {
    if (self.scalar_type() == at::kFloat && other.scalar_type() == at::kFloat &&
        self.device() == other.device()) {
        if (self.sizes() == other.sizes()) {
            at::Tensor a = self.contiguous(), b = other.contiguous();
            auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().div_f32(dev_of(a), ptr_of(a), ptr_of(b), ptr_of(out), a.numel());
            g_native_gpu_ops++;
            return out;
        }
        if (other.numel() == 1) {
            float inv = 1.0f / other.cpu().item<float>();
            at::Tensor a = self.contiguous();
            auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().scale_f32(dev_of(a), ptr_of(a), ptr_of(out), a.numel(), inv);
            g_native_gpu_ops++;
            return out;
        }
    }
    record_fallback("aten::div.Tensor");
    return at::div(self.to(at::kCPU), other.to(at::kCPU)).to(self.device());
}

at::Tensor kepler_div_scalar(const at::Tensor& self, const at::Scalar& other) {
    if (self.scalar_type() == at::kFloat) {
        at::Tensor a = self.contiguous();
        auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().scale_f32(dev_of(a), ptr_of(a), ptr_of(out), a.numel(), 1.0f / other.toFloat());
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::div.Scalar");
    return at::div(self.to(at::kCPU), other).to(self.device());
}

at::Tensor kepler_pow_tensor_scalar(const at::Tensor& self, const at::Scalar& exponent) {
    if (self.scalar_type() == at::kFloat && exponent.toDouble() == 2.0) {
        at::Tensor a = self.contiguous();
        auto out = kepler_empty_memory_format(a.sizes(), at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().square_f32(dev_of(a), ptr_of(a), ptr_of(out), a.numel());
        g_native_gpu_ops++;
        return out;
    }
    if (self.scalar_type() == at::kFloat && exponent.toDouble() == 1.0) {
        g_native_gpu_ops++;
        return self.clone();
    }
    record_fallback("aten::pow.Tensor_Scalar");
    return at::pow(self.to(at::kCPU), exponent).to(self.device());
}

at::Tensor& kepler_fill_scalar_(at::Tensor& self, const at::Scalar& value) {
    if (self.scalar_type() == at::kFloat && self.is_contiguous()) {
        kepler::KeplerBLAS::instance().fill_f32(dev_of(self), ptr_of(self), self.numel(), value.toFloat());
        g_native_gpu_ops++;
        return self;
    }
    record_fallback("aten::fill_.Scalar");
    at::Tensor tmp = at::full(self.sizes(), value, at::TensorOptions().dtype(self.scalar_type()).device(at::kCPU));
    kepler_copy_from(tmp, self, false);
    return self;
}

at::Tensor& kepler_zero_(at::Tensor& self) {
    if (self.is_contiguous() && self.nbytes() > 0) {
        kepler::KeplerHAL::instance().memset_u8(dev_of(self), ptr_of(self), 0, self.nbytes());
        g_native_gpu_ops++;
        return self;
    }
    return kepler_fill_scalar_(self, 0);
}

at::Tensor kepler_sum(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
    if (self.scalar_type() == at::kFloat && (!dtype.has_value() || *dtype == at::kFloat)) {
        at::Tensor a = self.contiguous();
        auto out = kepler_empty_memory_format({}, at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().sum_all_f32(dev_of(a), ptr_of(a), ptr_of(out), a.numel(), 1.0f);
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::sum");
    return at::sum(self.to(at::kCPU), dtype).to(self.device());
}

at::Tensor kepler_mean(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
    if (self.scalar_type() == at::kFloat && (!dtype.has_value() || *dtype == at::kFloat) && self.numel() > 0) {
        at::Tensor a = self.contiguous();
        auto out = kepler_empty_memory_format({}, at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().sum_all_f32(
            dev_of(a), ptr_of(a), ptr_of(out), a.numel(), 1.0f / static_cast<float>(a.numel()));
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::mean");
    return at::mean(self.to(at::kCPU), dtype).to(self.device());
}

at::Tensor kepler_sum_dim(const at::Tensor& self, at::OptionalIntArrayRef dim_opt, bool keepdim,
                          std::optional<at::ScalarType> dtype) {
    if (self.scalar_type() == at::kFloat && (!dtype.has_value() || *dtype == at::kFloat)) {
        // Full reduction
        if (!dim_opt.has_value() || dim_opt->empty()) {
            at::Tensor r = kepler_sum(self, dtype);
            if (keepdim) {
                std::vector<int64_t> ks(self.dim(), 1);
                return r.view(ks);
            }
            return r;
        }
        // Fast native GPU dim=0 reduction on 2D [M, N] -> [N] (nn.Linear bias backward hot path!)
        if (self.dim() == 2 && dim_opt->size() == 1 && ((*dim_opt)[0] == 0 || (*dim_opt)[0] == -2)) {
            at::Tensor a = self.contiguous();
            int rows = static_cast<int>(a.size(0));
            int cols = static_cast<int>(a.size(1));
            std::vector<int64_t> oshape = keepdim ? std::vector<int64_t>{1, cols} : std::vector<int64_t>{cols};
            auto out = kepler_empty_memory_format(oshape, at::kFloat, std::nullopt, a.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().sum_dim0_f32(dev_of(a), ptr_of(a), ptr_of(out), rows, cols);
            g_native_gpu_ops++;
            return out;
        }
    }
    record_fallback("aten::sum.dim_IntList");
    return at::sum(self.to(at::kCPU), dim_opt, keepdim, dtype).to(self.device());
}

at::Tensor kepler_relu(const at::Tensor& self) {
    if (self.scalar_type() == at::kFloat) {
        at::Tensor x = self.contiguous();
        auto out = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().relu_f32(dev_of(x), ptr_of(x), ptr_of(out), x.numel());
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::relu");
    return at::relu(self.to(at::kCPU)).to(self.device());
}

at::Tensor kepler_threshold_backward(const at::Tensor& grad_out, const at::Tensor& self, const at::Scalar& threshold) {
    if (grad_out.scalar_type() == at::kFloat && self.scalar_type() == at::kFloat && threshold.toFloat() == 0.0f) {
        at::Tensor go = grad_out.contiguous(), x = self.contiguous();
        auto gi = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().relu_backward_f32(dev_of(x), ptr_of(go), ptr_of(x), ptr_of(gi), x.numel());
        g_native_gpu_ops++;
        return gi;
    }
    record_fallback("aten::threshold_backward");
    return at::threshold_backward(grad_out.to(at::kCPU), self.to(at::kCPU), threshold).to(self.device());
}

at::Tensor kepler_gelu(const at::Tensor& self, std::string_view) {
    if (self.scalar_type() == at::kFloat) {
        at::Tensor x = self.contiguous();
        auto out = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().gelu_f32(dev_of(x), ptr_of(x), ptr_of(out), x.numel());
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::gelu");
    return at::gelu(self.to(at::kCPU)).to(self.device());
}

at::Tensor kepler_gelu_backward(const at::Tensor& grad_out, const at::Tensor& self, std::string_view) {
    if (grad_out.scalar_type() == at::kFloat && self.scalar_type() == at::kFloat) {
        at::Tensor go = grad_out.contiguous(), x = self.contiguous();
        auto gi = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().gelu_backward_f32(dev_of(x), ptr_of(go), ptr_of(x), ptr_of(gi), x.numel());
        g_native_gpu_ops++;
        return gi;
    }
    record_fallback("aten::gelu_backward");
    return at::gelu_backward(grad_out.to(at::kCPU), self.to(at::kCPU)).to(self.device());
}

at::Tensor kepler_silu(const at::Tensor& self) {
    if (self.scalar_type() == at::kFloat) {
        at::Tensor x = self.contiguous();
        auto out = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().silu_f32(dev_of(x), ptr_of(x), ptr_of(out), x.numel());
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::silu");
    return at::silu(self.to(at::kCPU)).to(self.device());
}

at::Tensor kepler_silu_backward(const at::Tensor& grad_out, const at::Tensor& self) {
    if (grad_out.scalar_type() == at::kFloat && self.scalar_type() == at::kFloat) {
        at::Tensor go = grad_out.contiguous(), x = self.contiguous();
        auto gi = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().silu_backward_f32(dev_of(x), ptr_of(go), ptr_of(x), ptr_of(gi), x.numel());
        g_native_gpu_ops++;
        return gi;
    }
    record_fallback("aten::silu_backward");
    return at::silu_backward(grad_out.to(at::kCPU), self.to(at::kCPU)).to(self.device());
}

at::Tensor kepler_sigmoid(const at::Tensor& self) {
    if (self.scalar_type() == at::kFloat) {
        at::Tensor x = self.contiguous();
        auto out = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().sigmoid_f32(dev_of(x), ptr_of(x), ptr_of(out), x.numel());
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::sigmoid");
    return at::sigmoid(self.to(at::kCPU)).to(self.device());
}

at::Tensor kepler_tanh(const at::Tensor& self) {
    if (self.scalar_type() == at::kFloat) {
        at::Tensor x = self.contiguous();
        auto out = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().tanh_f32(dev_of(x), ptr_of(x), ptr_of(out), x.numel());
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::tanh");
    return at::tanh(self.to(at::kCPU)).to(self.device());
}

at::Tensor kepler_softmax(const at::Tensor& self, int64_t dim, bool half_to_float) {
    int64_t d = dim < 0 ? dim + self.dim() : dim;
    if (self.scalar_type() == at::kFloat && !half_to_float && d == self.dim() - 1 && self.numel() > 0) {
        at::Tensor x = self.contiguous();
        int cols = static_cast<int>(x.size(-1));
        int rows = static_cast<int>(x.numel() / cols);
        auto out = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().softmax_row_f32(dev_of(x), ptr_of(x), ptr_of(out), rows, cols);
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::_softmax");
    return at::_softmax(self.to(at::kCPU), dim, half_to_float).to(self.device());
}

at::Tensor kepler_softmax_backward(const at::Tensor& grad_output, const at::Tensor& output,
                                   int64_t dim, at::ScalarType input_dtype) {
    int64_t d = dim < 0 ? dim + output.dim() : dim;
    if (grad_output.scalar_type() == at::kFloat && output.scalar_type() == at::kFloat &&
        input_dtype == at::kFloat && d == output.dim() - 1 && output.numel() > 0) {
        at::Tensor dy = grad_output.contiguous();
        at::Tensor y  = output.contiguous();
        int cols = static_cast<int>(y.size(-1));
        int rows = static_cast<int>(y.numel() / cols);
        auto dx = kepler_empty_memory_format(y.sizes(), at::kFloat, std::nullopt, y.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().softmax_backward_row_f32(dev_of(y), ptr_of(dy), ptr_of(y), ptr_of(dx), rows, cols);
        g_native_gpu_ops++;
        return dx;
    }
    record_fallback("aten::_softmax_backward_data");
    return at::_softmax_backward_data(grad_output.to(at::kCPU), output.to(at::kCPU), dim, input_dtype).to(output.device());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> kepler_native_layer_norm(
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight_opt,
    const std::optional<at::Tensor>& bias_opt,
    double eps) {
    if (input.scalar_type() == at::kFloat && normalized_shape.size() == 1 && input.numel() > 0) {
        at::Tensor x = input.contiguous();
        int cols = static_cast<int>(normalized_shape[0]);
        int rows = static_cast<int>(x.numel() / cols);
        auto out  = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        std::vector<int64_t> stat_shape(x.sizes().begin(), x.sizes().end() - 1);
        stat_shape.push_back(1);
        auto mean = kepler_empty_memory_format(stat_shape, at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        auto rstd = kepler_empty_memory_format(stat_shape, at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);

        kepler::CUdeviceptr pw = 0, pb = 0;
        at::Tensor w_c, b_c;
        if (weight_opt.has_value() && weight_opt->defined()) { w_c = weight_opt->contiguous(); pw = ptr_of(w_c); }
        if (bias_opt.has_value()   && bias_opt->defined())   { b_c = bias_opt->contiguous();   pb = ptr_of(b_c); }

        kepler::KeplerBLAS::instance().layernorm_row_f32(
            dev_of(x), ptr_of(x), pw, pb, ptr_of(out), ptr_of(mean), ptr_of(rstd),
            rows, cols, static_cast<float>(eps));
        g_native_gpu_ops++;
        return std::make_tuple(out, mean, rstd);
    }
    record_fallback("aten::native_layer_norm");
    auto res = at::native_layer_norm(
        input.to(at::kCPU), normalized_shape,
        weight_opt.has_value() && weight_opt->defined() ? std::optional<at::Tensor>(weight_opt->to(at::kCPU)) : std::nullopt,
        bias_opt.has_value()   && bias_opt->defined()   ? std::optional<at::Tensor>(bias_opt->to(at::kCPU))   : std::nullopt,
        eps);
    return std::make_tuple(std::get<0>(res).to(input.device()),
                           std::get<1>(res).to(input.device()),
                           std::get<2>(res).to(input.device()));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> kepler_native_layer_norm_backward(
    const at::Tensor& grad_out,
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const at::Tensor& mean,
    const at::Tensor& rstd,
    const std::optional<at::Tensor>& weight_opt,
    const std::optional<at::Tensor>& bias_opt,
    std::array<bool, 3> output_mask) {
    if (grad_out.scalar_type() == at::kFloat && input.scalar_type() == at::kFloat &&
        normalized_shape.size() == 1 && input.numel() > 0) {
        at::Tensor dy = grad_out.contiguous();
        at::Tensor x  = input.contiguous();
        at::Tensor m  = mean.contiguous();
        at::Tensor rs = rstd.contiguous();
        int cols = static_cast<int>(normalized_shape[0]);
        int rows = static_cast<int>(x.numel() / cols);

        at::Tensor w_c;
        kepler::CUdeviceptr pw = 0;
        if (weight_opt.has_value() && weight_opt->defined()) { w_c = weight_opt->contiguous(); pw = ptr_of(w_c); }

        at::Tensor dx, dw, db;
        kepler::CUdeviceptr pdx = 0, pdw = 0, pdb = 0;
        if (output_mask[0]) {
            dx = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
            pdx = ptr_of(dx);
        }
        if (output_mask[1] && weight_opt.has_value() && weight_opt->defined()) {
            dw = kepler_empty_memory_format(weight_opt->sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
            pdw = ptr_of(dw);
        }
        if (output_mask[2] && bias_opt.has_value() && bias_opt->defined()) {
            db = kepler_empty_memory_format(bias_opt->sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
            pdb = ptr_of(db);
        }

        kepler::KeplerBLAS::instance().layernorm_backward_row_f32(
            dev_of(x), ptr_of(dy), ptr_of(x), pw, ptr_of(m), ptr_of(rs),
            pdx, pdw, pdb, rows, cols);
        g_native_gpu_ops++;
        return std::make_tuple(dx, dw, db);
    }
    record_fallback("aten::native_layer_norm_backward");
    auto res = at::native_layer_norm_backward(
        grad_out.to(at::kCPU), input.to(at::kCPU), normalized_shape,
        mean.to(at::kCPU), rstd.to(at::kCPU),
        weight_opt.has_value() && weight_opt->defined() ? std::optional<at::Tensor>(weight_opt->to(at::kCPU)) : std::nullopt,
        bias_opt.has_value()   && bias_opt->defined()   ? std::optional<at::Tensor>(bias_opt->to(at::kCPU))   : std::nullopt,
        output_mask);
    auto move = [&](const at::Tensor& t) { return t.defined() ? t.to(input.device()) : t; };
    return std::make_tuple(move(std::get<0>(res)), move(std::get<1>(res)), move(std::get<2>(res)));
}

at::Tensor kepler_convolution_overrideable(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias_opt,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups) {
    if (!transposed && groups == 1 && input.dim() == 4 && weight.dim() == 4 &&
        input.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
        dilation[0] == 1 && dilation[1] == 1) {
        const int dev = dev_of(input);
        auto& hal = kepler::KeplerHAL::instance();
        auto& blas = kepler::KeplerBLAS::instance();
        at::Tensor x = input.contiguous();
        at::Tensor w = weight.contiguous();

        int N = static_cast<int>(x.size(0)), Cin = static_cast<int>(x.size(1));
        int H = static_cast<int>(x.size(2)), W = static_cast<int>(x.size(3));
        int Cout = static_cast<int>(w.size(0)), kH = static_cast<int>(w.size(2)), kW = static_cast<int>(w.size(3));
        int sH = static_cast<int>(stride[0]), sW = static_cast<int>(stride[1]);
        int pH = static_cast<int>(padding[0]), pW = static_cast<int>(padding[1]);
        int outH = (H + 2 * pH - kH) / sH + 1;
        int outW = (W + 2 * pW - kW) / sW + 1;
        int K = Cin * kH * kW;
        int outHW = outH * outW;

        auto out = kepler_empty_memory_format({N, Cout, outH, outW}, at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::CUdeviceptr dCol = hal.alloc(dev, size_t(K) * outHW * 4);

        at::Tensor b_c;
        kepler::CUdeviceptr pb = 0;
        if (bias_opt.has_value() && bias_opt->defined()) { b_c = bias_opt->contiguous(); pb = ptr_of(b_c); }

        kepler::CUdeviceptr px = ptr_of(x), pw = ptr_of(w), po = ptr_of(out);
        for (int n = 0; n < N; ++n) {
            kepler::CUdeviceptr xn = px + size_t(n) * Cin * H * W * 4;
            kepler::CUdeviceptr on = po + size_t(n) * Cout * outHW * 4;
            blas.im2col_2d_f32(dev, xn, Cin, H, W, kH, kW, pH, pW, sH, sW, dCol);
            blas.sgemm(dev, false, false, Cout, outHW, K, 1.0f, pw, K, dCol, outHW, 0.0f, on, outHW,
                       kepler::SgemmVariant::Smx64x64Vec);
        }
        if (pb) {
            // 100% Native GPU NCHW per-channel bias addition (zero views/copies!)
            blas.add_bias_nchw_f32(dev, po, pb, po, N, Cout, outHW);
        }
        hal.free(dev, dCol);
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::convolution_overrideable");
    return at::convolution(
        input.to(at::kCPU), weight.to(at::kCPU),
        bias_opt.has_value() && bias_opt->defined() ? std::optional<at::Tensor>(bias_opt->to(at::kCPU)) : std::nullopt,
        stride, padding, dilation, transposed, output_padding, groups).to(input.device());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> kepler_convolution_backward_overrideable(
    const at::Tensor& grad_output,
    const at::Tensor& input,
    const at::Tensor& weight,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups,
    std::array<bool, 3> output_mask) {
    if (!transposed && groups == 1 && input.dim() == 4 && weight.dim() == 4 &&
        grad_output.scalar_type() == at::kFloat && input.scalar_type() == at::kFloat &&
        weight.scalar_type() == at::kFloat && dilation[0] == 1 && dilation[1] == 1) {
        const int dev = dev_of(input);
        auto& hal = kepler::KeplerHAL::instance();
        auto& blas = kepler::KeplerBLAS::instance();
        at::Tensor go = grad_output.contiguous();
        at::Tensor x  = input.contiguous();
        at::Tensor w  = weight.contiguous();

        int N = static_cast<int>(x.size(0)), Cin = static_cast<int>(x.size(1));
        int H = static_cast<int>(x.size(2)), W = static_cast<int>(x.size(3));
        int Cout = static_cast<int>(w.size(0)), kH = static_cast<int>(w.size(2)), kW = static_cast<int>(w.size(3));
        int sH = static_cast<int>(stride[0]), sW = static_cast<int>(stride[1]);
        int pH = static_cast<int>(padding[0]), pW = static_cast<int>(padding[1]);
        int outH = static_cast<int>(go.size(2)), outW = static_cast<int>(go.size(3));
        int K = Cin * kH * kW;
        int outHW = outH * outW;

        at::Tensor gx, gw, gb;
        if (output_mask[0]) {
            gx = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt, x.device(), std::nullopt, std::nullopt);
        }
        if (output_mask[1]) {
            gw = kepler_empty_memory_format(w.sizes(), at::kFloat, std::nullopt, w.device(), std::nullopt, std::nullopt);
            blas.fill_f32(dev, ptr_of(gw), gw.numel(), 0.0f);
        }
        if (output_mask[2]) {
            // db[c] = sum_{n,h,w} go[n,c,h,w] via sum over N then HW
            at::Tensor go_nc = go.view({N, Cout, outHW});
            gb = kepler_empty_memory_format({Cout}, at::kFloat, std::nullopt, go.device(), std::nullopt, std::nullopt);
            // Reduce via temporary GPU 2D [N*outHW, Cout] or simple ones vector GEMM: go[n, Cout, outHW] @ 1[outHW, 1]
            kepler::CUdeviceptr dOnes = hal.alloc(dev, size_t(outHW) * 4);
            blas.fill_f32(dev, dOnes, outHW, 1.0f);
            blas.fill_f32(dev, ptr_of(gb), Cout, 0.0f);
            for (int n = 0; n < N; ++n) {
                kepler::CUdeviceptr gon = ptr_of(go) + size_t(n) * Cout * outHW * 4;
                blas.sgemm(dev, false, false, Cout, 1, outHW, 1.0f, gon, outHW, dOnes, 1, 1.0f, ptr_of(gb), 1,
                           kepler::SgemmVariant::Smx64x64Vec);
            }
            hal.free(dev, dOnes);
        }

        kepler::CUdeviceptr dCol = hal.alloc(dev, size_t(K) * outHW * 4);
        for (int n = 0; n < N; ++n) {
            kepler::CUdeviceptr xn  = ptr_of(x)  + size_t(n) * Cin * H * W * 4;
            kepler::CUdeviceptr gon = ptr_of(go) + size_t(n) * Cout * outHW * 4;
            if (output_mask[1]) {
                blas.im2col_2d_f32(dev, xn, Cin, H, W, kH, kW, pH, pW, sH, sW, dCol);
                // dW [Cout, K] += gon [Cout, outHW] @ dCol^T [outHW, K]
                blas.sgemm(dev, false, true, Cout, K, outHW, 1.0f, gon, outHW, dCol, outHW, 1.0f, ptr_of(gw), K,
                           kepler::SgemmVariant::Smx64x64Vec);
            }
            if (output_mask[0]) {
                // dCol [K, outHW] = W^T [K, Cout] @ gon [Cout, outHW]
                blas.sgemm(dev, true, false, K, outHW, Cout, 1.0f, ptr_of(w), K, gon, outHW, 0.0f, dCol, outHW,
                           kepler::SgemmVariant::Smx64x64Vec);
                kepler::CUdeviceptr gxn = ptr_of(gx) + size_t(n) * Cin * H * W * 4;
                blas.col2im_2d_f32(dev, dCol, Cin, H, W, kH, kW, pH, pW, sH, sW, gxn);
            }
        }
        hal.free(dev, dCol);
        g_native_gpu_ops++;
        return std::make_tuple(gx, gw, gb);
    }
    record_fallback("aten::convolution_backward_overrideable");
    auto res = at::convolution_backward(
        grad_output.to(at::kCPU), input.to(at::kCPU), weight.to(at::kCPU),
        std::nullopt, stride, padding, dilation, transposed, output_padding, groups, output_mask);
    auto move = [&](const at::Tensor& t) { return t.defined() ? t.to(input.device()) : t; };
    return std::make_tuple(move(std::get<0>(res)), move(std::get<1>(res)), move(std::get<2>(res)));
}

#define KEPLER_UNARY_OP(fn_name, blas_method, fallback_call, fb_tag)                                \
at::Tensor fn_name(const at::Tensor& self) {                                                        \
    if (self.scalar_type() == at::kFloat && self.numel() > 0) {                                     \
        at::Tensor x = self.contiguous();                                                           \
        auto out = kepler_empty_memory_format(x.sizes(), at::kFloat, std::nullopt,                  \
                                              x.device(), std::nullopt, std::nullopt);              \
        kepler::KeplerBLAS::instance().blas_method(dev_of(x), ptr_of(x), ptr_of(out), x.numel());   \
        g_native_gpu_ops++;                                                                         \
        return out;                                                                                 \
    }                                                                                               \
    record_fallback(fb_tag);                                                                        \
    return fallback_call(self.to(at::kCPU)).to(self.device());                                      \
}

KEPLER_UNARY_OP(kepler_exp,   exp_f32,   at::exp,   "aten::exp")
KEPLER_UNARY_OP(kepler_log,   log_f32,   at::log,   "aten::log")
KEPLER_UNARY_OP(kepler_sqrt,  sqrt_f32,  at::sqrt,  "aten::sqrt")
KEPLER_UNARY_OP(kepler_rsqrt, rsqrt_f32, at::rsqrt, "aten::rsqrt")
KEPLER_UNARY_OP(kepler_sin,   sin_f32,   at::sin,   "aten::sin")
KEPLER_UNARY_OP(kepler_cos,   cos_f32,   at::cos,   "aten::cos")
KEPLER_UNARY_OP(kepler_neg,   neg_f32,   at::neg,   "aten::neg")
KEPLER_UNARY_OP(kepler_abs,   abs_f32,   at::abs,   "aten::abs")

at::Tensor kepler_embedding(const at::Tensor& weight, const at::Tensor& indices,
                            int64_t padding_idx, bool scale_grad_by_freq, bool sparse) {
    if (weight.dim() == 2 && weight.scalar_type() == at::kFloat &&
        (indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt) &&
        indices.numel() > 0) {
        int dev = dev_of(weight);
        at::Tensor w = weight.contiguous();
        at::Tensor idx = (indices.device().type() == c10::DeviceType::PrivateUse1)
                             ? indices.contiguous()
                             : indices.to(weight.device()).contiguous();
        int vocab = static_cast<int>(w.size(0));
        int dim   = static_cast<int>(w.size(1));
        std::vector<int64_t> out_shape(idx.sizes().begin(), idx.sizes().end());
        out_shape.push_back(dim);
        auto out = kepler_empty_memory_format(out_shape, at::kFloat, std::nullopt, w.device(), std::nullopt, std::nullopt);
        if (idx.scalar_type() == at::kLong) {
            kepler::KeplerBLAS::instance().embedding_i64_f32(dev, ptr_of(w), ptr_of(idx), ptr_of(out),
                                                             static_cast<int>(idx.numel()), dim, vocab);
        } else {
            kepler::KeplerBLAS::instance().embedding_i32_f32(dev, ptr_of(w), ptr_of(idx), ptr_of(out),
                                                             static_cast<int>(idx.numel()), dim, vocab);
        }
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::embedding");
    return at::embedding(weight.to(at::kCPU), indices.to(at::kCPU), padding_idx, scale_grad_by_freq, sparse).to(weight.device());
}

at::Tensor& kepler_masked_fill_scalar_(at::Tensor& self, const at::Tensor& mask, const at::Scalar& value) {
    if (self.scalar_type() == at::kFloat && self.is_contiguous() && self.numel() > 0 &&
        (mask.scalar_type() == at::kBool || mask.scalar_type() == at::kByte)) {
        at::Tensor m_exp = (mask.sizes() == self.sizes()) ? mask : mask.expand(self.sizes());
        at::Tensor mc = (m_exp.device() == self.device()) ? m_exp.contiguous() : m_exp.to(self.device()).contiguous();
        kepler::KeplerBLAS::instance().masked_fill_u8_f32(
            dev_of(self), ptr_of(self), ptr_of(mc), self.numel(), value.toFloat());
        g_native_gpu_ops++;
        return self;
    }
    record_fallback("aten::masked_fill_.Scalar");
    at::Tensor tmp = self.to(at::kCPU);
    tmp.masked_fill_(mask.to(at::kCPU), value);
    self.copy_(tmp);
    return self;
}

at::Tensor kepler_where_self(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other) {
    if (self.scalar_type() == at::kFloat && other.scalar_type() == at::kFloat &&
        (condition.scalar_type() == at::kBool || condition.scalar_type() == at::kByte) && self.numel() > 0) {
        auto bshape = at::infer_size(at::infer_size(condition.sizes(), self.sizes()), other.sizes());
        at::Tensor c_c = condition.expand(bshape).to(self.device()).contiguous();
        at::Tensor x_c = self.expand(bshape).to(self.device()).contiguous();
        at::Tensor y_c = other.expand(bshape).to(self.device()).contiguous();
        auto out = kepler_empty_memory_format(bshape, at::kFloat, std::nullopt, self.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().where_u8_f32(dev_of(self), ptr_of(c_c), ptr_of(x_c), ptr_of(y_c), ptr_of(out), out.numel());
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::where.self");
    return at::where(condition.to(at::kCPU), self.to(at::kCPU), other.to(at::kCPU)).to(self.device());
}

at::Tensor kepler_cat(const at::ITensorListRef& tensors, int64_t dim) {
    auto vec = tensors.materialize();
    if (!vec.empty()) {
        const at::Tensor& first = vec[0];
        int64_t ndim = first.dim();
        int64_t d = dim < 0 ? dim + ndim : dim;
        bool ok = (ndim > 0 && d >= 0 && d < ndim);
        int64_t cat_size = 0;
        for (const at::Tensor& t : vec) {
            if (t.device() != first.device() || t.scalar_type() != first.scalar_type() || t.dim() != ndim) { ok = false; break; }
            for (int64_t ax = 0; ax < ndim; ++ax) {
                if (ax != d && t.size(ax) != first.size(ax)) { ok = false; break; }
            }
            cat_size += t.size(d);
        }
        if (ok && d == 0) {
            std::vector<int64_t> out_shape(first.sizes().begin(), first.sizes().end());
            out_shape[0] = cat_size;
            auto out = kepler_empty_memory_format(out_shape, first.scalar_type(), std::nullopt, first.device(), std::nullopt, std::nullopt);
            size_t byte_off = 0;
            int dev = dev_of(first);
            auto& hal = kepler::KeplerHAL::instance();
            for (const at::Tensor& t : vec) {
                if (t.numel() == 0) continue;
                at::Tensor tc = t.contiguous();
                size_t nb = tc.nbytes();
                hal.memcpy_dtod(dev, ptr_of(out) + byte_off, ptr_of(tc), nb, true);
                byte_off += nb;
            }
            g_native_gpu_ops++;
            return out;
        }
        if (ok) {
            std::vector<int64_t> out_shape(first.sizes().begin(), first.sizes().end());
            out_shape[d] = cat_size;
            auto out = kepler_empty_memory_format(out_shape, first.scalar_type(), std::nullopt, first.device(), std::nullopt, std::nullopt);
            int64_t offset = 0;
            for (const at::Tensor& t : vec) {
                if (t.numel() == 0) continue;
                out.narrow(d, offset, t.size(d)).copy_(t);
                offset += t.size(d);
            }
            g_native_gpu_ops++;
            return out;
        }
    }
    record_fallback("aten::cat");
    std::vector<at::Tensor> cpu_ts;
    c10::Device dev = vec.empty() ? c10::Device(c10::DeviceType::CPU) : vec[0].get().device();
    for (const at::Tensor& t : vec) cpu_ts.push_back(t.to(at::kCPU));
    return at::cat(cpu_ts, dim).to(dev);
}

at::Tensor kepler_argmax(const at::Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    if (self.scalar_type() == at::kFloat && self.numel() > 0 &&
        (!dim.has_value() || (*dim < 0 ? *dim + self.dim() : *dim) == self.dim() - 1)) {
        at::Tensor x = self.contiguous();
        if (!dim.has_value()) {
            auto out = kepler_empty_memory_format(keepdim ? std::vector<int64_t>(x.dim(), 1) : std::vector<int64_t>{},
                                                  at::kLong, std::nullopt, x.device(), std::nullopt, std::nullopt);
            kepler::KeplerBLAS::instance().argmax_row_f32(dev_of(x), ptr_of(x), ptr_of(out), 1, static_cast<int>(x.numel()));
            g_native_gpu_ops++;
            return out;
        }
        int cols = static_cast<int>(x.size(-1));
        int rows = static_cast<int>(x.numel() / cols);
        std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end() - 1);
        if (keepdim) out_shape.push_back(1);
        auto out = kepler_empty_memory_format(out_shape, at::kLong, std::nullopt, x.device(), std::nullopt, std::nullopt);
        kepler::KeplerBLAS::instance().argmax_row_f32(dev_of(x), ptr_of(x), ptr_of(out), rows, cols);
        g_native_gpu_ops++;
        return out;
    }
    record_fallback("aten::argmax");
    return at::argmax(self.to(at::kCPU), dim, keepdim).to(self.device());
}

void kepler_cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
    record_fallback(op.schema().name().c_str());
    at::native::cpu_fallback(op, stack);
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    // Core memory, copy & zero-copy view ops
    m.impl("empty.memory_format",        &kepler_empty_memory_format);
    m.impl("empty_strided",              &kepler_empty_strided);
    m.impl("view",                       &at::native::view);
    m.impl("as_strided",                 &at::native::as_strided_tensorimpl);
    m.impl("_reshape_alias",             &at::native::_reshape_alias);
    m.impl("copy_",                      &kepler_copy_);
    m.impl("resize_",                    &kepler_resize_);
    m.impl("_copy_from",                 &kepler_copy_from);
    m.impl("_copy_from_and_resize",      &kepler_copy_from_and_resize);

    // GEMM & Linear Algebra
    m.impl("mm",                         &kepler_mm);
    m.impl("addmm",                      &kepler_addmm);
    m.impl("bmm",                        &kepler_bmm);

    // Elementwise, Broadcast, Fill & Reductions (Forward + Backward)
    m.impl("add.Tensor",                 &kepler_add_tensor);
    m.impl("add_.Tensor",                &kepler_add_inplace);
    m.impl("add.Scalar",                 &kepler_add_scalar);
    m.impl("sub.Tensor",                 &kepler_sub_tensor);
    m.impl("mul.Tensor",                 &kepler_mul_tensor);
    m.impl("mul_.Tensor",                &kepler_mul_inplace);
    m.impl("mul.Scalar",                 &kepler_mul_scalar);
    m.impl("div.Tensor",                 &kepler_div_tensor);
    m.impl("div.Scalar",                 &kepler_div_scalar);
    m.impl("pow.Tensor_Scalar",          &kepler_pow_tensor_scalar);
    m.impl("fill_.Scalar",               &kepler_fill_scalar_);
    m.impl("zero_",                      &kepler_zero_);
    m.impl("sum",                        &kepler_sum);
    m.impl("sum.dim_IntList",            &kepler_sum_dim);
    m.impl("mean",                       &kepler_mean);

    // Activations, Softmax, LayerNorm & Conv2d (Forward + Backward!)
    m.impl("relu",                       &kepler_relu);
    m.impl("threshold_backward",         &kepler_threshold_backward);
    m.impl("gelu",                       &kepler_gelu);
    m.impl("gelu_backward",              &kepler_gelu_backward);
    m.impl("silu",                       &kepler_silu);
    m.impl("silu_backward",              &kepler_silu_backward);
    m.impl("sigmoid",                    &kepler_sigmoid);
    m.impl("tanh",                       &kepler_tanh);
    m.impl("exp",                        &kepler_exp);
    m.impl("log",                        &kepler_log);
    m.impl("sqrt",                       &kepler_sqrt);
    m.impl("rsqrt",                      &kepler_rsqrt);
    m.impl("sin",                        &kepler_sin);
    m.impl("cos",                        &kepler_cos);
    m.impl("neg",                        &kepler_neg);
    m.impl("abs",                        &kepler_abs);
    m.impl("embedding",                  &kepler_embedding);
    m.impl("masked_fill_.Scalar",        &kepler_masked_fill_scalar_);
    m.impl("where.self",                 &kepler_where_self);
    m.impl("cat",                        &kepler_cat);
    m.impl("argmax",                     &kepler_argmax);
    m.impl("_softmax",                   &kepler_softmax);
    m.impl("_softmax_backward_data",     &kepler_softmax_backward);
    m.impl("native_layer_norm",          &kepler_native_layer_norm);
    m.impl("native_layer_norm_backward", &kepler_native_layer_norm_backward);
    m.impl("convolution_overrideable",   &kepler_convolution_overrideable);
    m.impl("convolution_backward_overrideable", &kepler_convolution_backward_overrideable);
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
    m.fallback(torch::CppFunction::makeFromBoxedFunction<&kepler_cpu_fallback>());
}

// Direct Python Utilities
at::Tensor py_rmsnorm(const at::Tensor& x, const at::Tensor& weight, double eps) {
    at::Tensor xc = x.contiguous(), wc = weight.contiguous();
    int cols = static_cast<int>(xc.size(-1));
    int rows = static_cast<int>(xc.numel() / cols);
    auto out = kepler_empty_memory_format(xc.sizes(), at::kFloat, std::nullopt, xc.device(), std::nullopt, std::nullopt);
    kepler::KeplerBLAS::instance().rmsnorm_row_f32(dev_of(xc), ptr_of(xc), ptr_of(wc), ptr_of(out), rows, cols, static_cast<float>(eps));
    g_native_gpu_ops++;
    return out;
}

void py_adamw_step(at::Tensor param, const at::Tensor& grad, at::Tensor exp_avg, at::Tensor exp_avg_sq,
                   double lr, double beta1, double beta2, double eps, double wd, int step) {
    at::Tensor gc = grad.contiguous();
    kepler::KeplerBLAS::instance().adamw_step_f32(
        dev_of(param), ptr_of(param), ptr_of(gc), ptr_of(exp_avg), ptr_of(exp_avg_sq),
        param.numel(), static_cast<float>(lr), static_cast<float>(beta1), static_cast<float>(beta2),
        static_cast<float>(eps), static_cast<float>(wd), step);
    g_native_gpu_ops++;
}

at::Tensor py_dual_sgemm(const at::Tensor& A_cpu, const at::Tensor& B_cpu) {
    at::Tensor A = A_cpu.to(at::kCPU).to(at::kFloat).contiguous();
    at::Tensor B = B_cpu.to(at::kCPU).to(at::kFloat).contiguous();
    int M = static_cast<int>(A.size(0)), K = static_cast<int>(A.size(1)), N = static_cast<int>(B.size(1));
    at::Tensor C = at::empty({M, N}, at::kFloat);
    kepler::KeplerBLAS::instance().sgemm_dual_gpu_host(
        M, N, K, A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        kepler::SgemmVariant::Smx64x64Vec);
    g_native_gpu_ops++;
    return C;
}

py::dict py_device_arch_info(int dev) {
    auto& hal = kepler::KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    const auto& info = hal.device_info(dev);
    py::dict d;
    d["index"] = info.index;
    d["cuda_ordinal"] = info.cuda_ordinal;
    d["name"] = info.name;
    d["pci_bus_id"] = info.pci_bus_id;
    d["pci_bus_str"] = info.pci_bus_str;
    d["cc_major"] = info.cc_major;
    d["cc_minor"] = info.cc_minor;
    d["sm_arch"] = info.arch.sm_arch;
    d["arch_codename"] = info.arch.arch_codename;
    d["max_regs_per_thread"] = info.arch.max_regs_per_thread;
    d["has_ldg_ro_cache"] = info.arch.has_ldg_ro_cache;
    d["max_smem_per_sm_bytes"] = info.arch.max_smem_per_sm_bytes;
    d["max_ptx_version"] = info.arch.max_ptx_version;
    d["sm_count"] = info.sm_count;
    d["clock_mhz"] = info.clock_khz / 1000.0;
    d["mem_clock_mhz"] = info.mem_clock_khz / 1000.0;
    d["bus_width_bits"] = info.bus_width_bits;
    d["total_vram_mb"] = info.total_vram_bytes / (1024.0 * 1024.0);
    d["driver_version"] = info.driver_version;
    d["temp_c"] = hal.read_temp_c(dev);
    d["p2p_capable"] = info.peer_to_peer_capable;
    return d;
}

} // namespace

PYBIND11_MODULE(_kepler_C, m) {
    (void)g_kepler_hooks_registered;
    m.doc() = "KeplerBridge Universal PyTorch 2.x PrivateUse1 Backend (sm_30 / sm_32 / sm_35 / sm_37)";
    m.def("init", []() { return kepler::KeplerHAL::instance().initialize(); });
    m.def("device_count", []() {
        auto& h = kepler::KeplerHAL::instance();
        if (!h.is_initialized()) h.initialize();
        return h.device_count();
    });
    m.def("current_device", []() { return static_cast<int>(g_current_device); });
    m.def("set_device", [](int dev) {
        g_current_device = static_cast<c10::DeviceIndex>(dev >= 0 ? dev : 0);
        if (kepler::KeplerHAL::instance().is_initialized()) {
            kepler::KeplerHAL::instance().set_device(dev);
        }
    });
    m.def("device_name", [](int dev) { return kepler::KeplerHAL::instance().device_info(dev).name; });
    m.def("device_arch_info", &py_device_arch_info);
    m.def("temp_c", [](int dev) { return kepler::KeplerHAL::instance().read_temp_c(dev); });
    m.def("total_vram", [](int dev) { return kepler::KeplerHAL::instance().device_info(dev).total_vram_bytes; });
    m.def("allocated_bytes", [](int dev) { return kepler::KeplerHAL::instance().allocator_stats(dev).active_bytes; });
    m.def("reserved_bytes", [](int dev) { return kepler::KeplerHAL::instance().allocator_stats(dev).reserved_bytes; });
    m.def("peak_bytes", [](int dev) { return kepler::KeplerHAL::instance().allocator_stats(dev).peak_active_bytes; });
    m.def("empty_cache", [](int dev) { kepler::KeplerHAL::instance().empty_cache(dev); });
    m.def("synchronize", [](int dev) { kepler::KeplerHAL::instance().synchronize(dev); });
    m.def("synchronize_all", []() { kepler::KeplerHAL::instance().synchronize_all(); });
    m.def("rmsnorm", &py_rmsnorm);
    m.def("adamw_step", &py_adamw_step);
    m.def("dual_sgemm", &py_dual_sgemm);
    m.def("op_counters", []() {
        py::dict d;
        d["native_gpu_ops"]   = g_native_gpu_ops.load();
        d["cpu_fallback_ops"] = g_cpu_fallback_ops.load();
        d["peer_transfers"]   = g_peer_transfers.load();
        return d;
    });
    m.def("fallback_histogram", []() {
        py::dict d;
        std::lock_guard<std::mutex> lk(g_fb_mu);
        for (const auto& kv : g_fallback_hist) d[py::str(kv.first)] = kv.second;
        return d;
    });
    m.def("reset_op_counters", []() {
        g_native_gpu_ops = 0; g_cpu_fallback_ops = 0; g_peer_transfers = 0;
        std::lock_guard<std::mutex> lk(g_fb_mu);
        g_fallback_hist.clear();
    });
}
