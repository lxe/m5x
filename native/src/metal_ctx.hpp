#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <cstdio>
#include <dispatch/dispatch.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace m5x {

#define M5X_PSO_LIST(X) \
    X(embed_init_wide) \
    X(wide_write_read_norm) \
    X(rmsnorm_bf16) \
    X(rmsnorm_add_bf16) \
    X(layernorm_bf16) \
    X(clamped_relu2_bf16) \
    X(mtp_concat_norm) \
    X(hadamard32_bf16) \
    X(gather_bf16_rows) \
    X(reduce_tg_argmax_multi) \
    X(logits_argmax) \
    X(bf16_gemv_m1) X(bf16_gemv_m2) X(bf16_gemv_m3) X(bf16_gemv_m4) \
    X(bf16_gemv_m5) X(bf16_gemv_m6) X(bf16_gemv_m7) X(bf16_gemv_m8) \
    X(bf16_gemv_m9) X(bf16_gemv_m10) X(bf16_gemv_m11) X(bf16_gemv_m12) \
    X(bf16_gemv_multi_f32) \
    X(bf16_gemm_prefill_nax_64x128) \
    X(bf16_gemm_prefill_nax_64x64) \
    X(bf16_gemm_prefill_nax_f32) \
    X(bf16_head_m1) X(bf16_head_m2) X(bf16_head_m3) X(bf16_head_m4) \
    X(bf16_head_m5) X(bf16_head_m6) X(bf16_head_m7) X(bf16_head_m8) \
    X(bf16_head_m9) X(bf16_head_m10) X(bf16_head_m11) X(bf16_head_m12) \
    X(bf16_head_argmax_m1) X(bf16_head_argmax_m2) X(bf16_head_argmax_m3) X(bf16_head_argmax_m4) \
    X(bf16_head_argmax_m5) X(bf16_head_argmax_m6) X(bf16_head_argmax_m7) X(bf16_head_argmax_m8) \
    X(bf16_head_argmax_m9) X(bf16_head_argmax_m10) X(bf16_head_argmax_m11) X(bf16_head_argmax_m12) \
    X(quantize_bf16_to_q8) \
    X(q8_gemv_m1) X(q8_gemv_m2) X(q8_gemv_m3) X(q8_gemv_m4) \
    X(q8_gemv_m5) X(q8_gemv_m6) X(q8_gemv_m7) X(q8_gemv_m8) \
    X(q8_gemv_m9) X(q8_gemv_m10) X(q8_gemv_m11) X(q8_gemv_m12) \
    X(q8_gemm_prefill_nax_64x128) \
    X(q8_head_m1) X(q8_head_m2) X(q8_head_m3) X(q8_head_m4) \
    X(q8_head_m5) X(q8_head_m6) X(q8_head_m7) X(q8_head_m8) \
    X(q8_head_m9) X(q8_head_m10) X(q8_head_m11) X(q8_head_m12) \
    X(q8_head_argmax_m1) X(q8_head_argmax_m2) X(q8_head_argmax_m3) X(q8_head_argmax_m4) \
    X(q8_head_argmax_m5) X(q8_head_argmax_m6) X(q8_head_argmax_m7) X(q8_head_argmax_m8) \
    X(q8_head_argmax_m9) X(q8_head_argmax_m10) X(q8_head_argmax_m11) X(q8_head_argmax_m12) \
    X(gdp_conv1d_silu_decode) \
    X(gdp_conv1d_silu_prefill) \
    X(gdp_conv1d_save_state) \
    X(gdp_decay_beta) \
    X(gdp_recurrence) \
    X(gdp_replay_commit_ssm) \
    X(gdp_replay_commit_conv) \
    X(gdp_o_norm_mamba2) \
    X(dsa_kv_write) \
    X(dsa_idx_k_norm_write) \
    X(dsa_idx_score) \
    X(dsa_idx_select_topk) \
    X(dsa_attn_splitkv) \
    X(dsa_attn_splitkv_merge) \
    X(moe_gate_select_topk) \
    X(moe_gate_select_and_dedup) \
    X(mxfp4_moe_w1_relu2_m1) \
    X(mxfp4_moe_w2_reduce_m1) \
    X(mxfp4_moe_w1_relu2_dedup) \
    X(mxfp4_moe_w2_dedup) \
    X(moe_build_buckets_and_tiles) \
    X(mxfp4_grouped_w1_relu2_nax_32) \
    X(mxfp4_grouped_w1_relu2_nax_16) \
    X(mxfp4_grouped_w2_nax_32) \
    X(mxfp4_grouped_w2_nax_16) \
    X(moe_reduce_latent_norm) \
    X(quantize_bf16_to_qh4) \
    X(quantize_mxfp4_to_qh3) \
    X(quantize_mxfp4_to_qh2) \
    X(qh4_gemv_m1) X(qh4_gemv_m2) X(qh4_gemv_m3) X(qh4_gemv_m4) \
    X(qh4_gemv_m5) X(qh4_gemv_m6) X(qh4_gemv_m7) X(qh4_gemv_m8) \
    X(qh4_gemv_m9) X(qh4_gemv_m10) X(qh4_gemv_m11) X(qh4_gemv_m12) \
    X(qh4_gemm_prefill_nax_64x128) \
    X(qh4_head_m1) X(qh4_head_m2) X(qh4_head_m3) X(qh4_head_m4) \
    X(qh4_head_m5) X(qh4_head_m6) X(qh4_head_m7) X(qh4_head_m8) \
    X(qh4_head_m9) X(qh4_head_m10) X(qh4_head_m11) X(qh4_head_m12) \
    X(qh4_head_argmax_m1) X(qh4_head_argmax_m2) X(qh4_head_argmax_m3) X(qh4_head_argmax_m4) \
    X(qh4_head_argmax_m5) X(qh4_head_argmax_m6) X(qh4_head_argmax_m7) X(qh4_head_argmax_m8) \
    X(qh4_head_argmax_m9) X(qh4_head_argmax_m10) X(qh4_head_argmax_m11) X(qh4_head_argmax_m12) \
    X(qh2_moe_w1_relu2_m1) \
    X(qh3_moe_w1_relu2_m1) \
    X(qh3_moe_w2_reduce_m1) \
    X(qh2_moe_w1_relu2_dedup) \
    X(qh3_moe_w1_relu2_dedup) \
    X(qh3_moe_w2_dedup) \
    X(qh2_grouped_w1_relu2_nax_32) \
    X(qh2_grouped_w1_relu2_nax_16) \
    X(qh3_grouped_w1_relu2_nax_32) \
    X(qh3_grouped_w1_relu2_nax_16) \
    X(qh3_grouped_w2_nax_32) \
    X(qh3_grouped_w2_nax_16) \
    X(copy_bf16_row) \
    X(reduce_tg_argmax_conf) \
    X(qh4_head_argmax_conf_m1) \
    X(hadamard32_bf16_to_f16) \
    X(append_idx_topk_pos) \
    X(logits_sample_gumbel_minp) \
    X(mtp_sample_gumbel_minp) \
    X(quantize_bf16_to_q80p) \
    X(q80p_prep_xmeta) \
    X(q80p_select_and_rescore) \
    X(q80p_head_screen_m1) X(q80p_head_screen_m2) X(q80p_head_screen_m3) X(q80p_head_screen_m4) \
    X(q80p_head_screen_m5) X(q80p_head_screen_m6) X(q80p_head_screen_m7) X(q80p_head_screen_m8) \
    X(q80p_head_screen_m9) X(q80p_head_screen_m10) X(q80p_head_screen_m11) X(q80p_head_screen_m12) \
    X(q80p_head_full_m1) X(q80p_head_full_m2) X(q80p_head_full_m3) X(q80p_head_full_m4) \
    X(q80p_head_full_m5) X(q80p_head_full_m6) X(q80p_head_full_m7) X(q80p_head_full_m8) \
    X(q80p_head_full_m9) X(q80p_head_full_m10) X(q80p_head_full_m11) X(q80p_head_full_m12) \
    X(dsa_idx_score_multi) \
    X(dsa_attn_nax_prefill) \
    X(dsa_kv_write_i8) \
    X(dsa_idx_k_norm_write_i8) \
    X(dsa_idx_score_multi_i8) \
    X(dsa_attn_splitkv_i8) \
    X(dsa_kv_write_k8v5) \
    X(dsa_kv_write_qh4) \
    X(dsa_attn_splitkv_k8v5) \
    X(dsa_attn_splitkv_qh4) \
    X(dsa_attn_splitkv_merge_rot) \
    X(dsa_attn_nax_prefill_kv) \
    X(q8_gemv_relu2_m1) X(q8_gemv_relu2_m2) X(q8_gemv_relu2_m3) X(q8_gemv_relu2_m4) \
    X(q8_gemv_relu2_m5) X(q8_gemv_relu2_m6) X(q8_gemv_relu2_m7) X(q8_gemv_relu2_m8) \
    X(q8_gemv_relu2_m9) X(q8_gemv_relu2_m10) X(q8_gemv_relu2_m11) X(q8_gemv_relu2_m12) \
    X(qh4_gemv_relu2_h32_m1) X(qh4_gemv_relu2_h32_m2) X(qh4_gemv_relu2_h32_m3) X(qh4_gemv_relu2_h32_m4) \
    X(qh4_gemv_relu2_h32_m5) X(qh4_gemv_relu2_h32_m6) X(qh4_gemv_relu2_h32_m7) X(qh4_gemv_relu2_h32_m8) \
    X(qh4_gemv_relu2_h32_m9) X(qh4_gemv_relu2_h32_m10) X(qh4_gemv_relu2_h32_m11) X(qh4_gemv_relu2_h32_m12) \
    X(gdp_fused_core_decode)

enum PsoId : uint32_t {
#define X(name) PSO_##name,
    M5X_PSO_LIST(X)
#undef X
    PSO_COUNT
};

static const char* kPsoNames[PSO_COUNT] = {
#define X(name) #name,
    M5X_PSO_LIST(X)
#undef X
};

class MetalCtx {
public:
    id<MTLDevice>        device = nil;
    id<MTLCommandQueue>  queue  = nil;
    id<MTLLibrary>       lib    = nil;
    id<MTLBinaryArchive> bin_archive = nil;
    id<MTLResidencySet>  res_set = nil;
    dispatch_source_t    keepalive_timer = nil;
    id<MTLBuffer>        keepalive_buf = nil;
    std::string          cache_path;
    size_t               pinned_bytes = 0;

    id<MTLComputePipelineState> psos[PSO_COUNT];
    std::vector<id<MTLBuffer>>  resident_bufs;

    using SetPsoFn   = void (*)(id, SEL, id);
    using SetBufFn   = void (*)(id, SEL, id, NSUInteger, NSUInteger);
    using SetBytesFn = void (*)(id, SEL, const void*, NSUInteger, NSUInteger);
    using DispTgFn   = void (*)(id, SEL, MTLSize, MTLSize);
    using DispThFn   = void (*)(id, SEL, MTLSize, MTLSize);
    using DispIndFn  = void (*)(id, SEL, id, NSUInteger, MTLSize);
    using BarrierFn  = void (*)(id, SEL, MTLBarrierScope);

    SetPsoFn   fn_set_pso = nullptr;   SEL sel_set_pso = nullptr;
    SetBufFn   fn_set_buf = nullptr;   SEL sel_set_buf = nullptr;
    SetBytesFn fn_set_bytes = nullptr; SEL sel_set_bytes = nullptr;
    DispTgFn   fn_disp_tg = nullptr;   SEL sel_disp_tg = nullptr;
    DispThFn   fn_disp_th = nullptr;   SEL sel_disp_th = nullptr;
    DispIndFn  fn_disp_ind = nullptr;  SEL sel_disp_ind = nullptr;
    BarrierFn  fn_barrier = nullptr;   SEL sel_barrier = nullptr;

    ~MetalCtx() {
        if (keepalive_timer) dispatch_source_cancel(keepalive_timer);
        if (res_set) [res_set endResidency];
    }

    bool init(const std::string& shader_dir, const std::string& cache_dir) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { std::fprintf(stderr, "[metal] No Metal GPU found\n"); return false; }
        queue = [device newCommandQueue];
        std::fprintf(stderr, "[metal] GPU: %s | WorkingSet: %.1f GiB | MaxBuf: %.1f GiB\n",
                     [[device name] UTF8String],
                     double([device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0),
                     double([device maxBufferLength]) / (1024.0 * 1024.0 * 1024.0));

        static const char* files[6] = {
            "00_common.metal", "01_dense_m5.metal", "02_gdp_linear.metal",
            "03_dsa_attn.metal", "04_moe_mxfp4.metal", "05_quant_h32.metal"
        };
        std::ostringstream ss;
        for (int i = 0; i < 6; ++i) {
            std::string p = shader_dir + "/" + files[i];
            std::ifstream ifs(p);
            if (!ifs) {
                std::fprintf(stderr, "[metal] Missing shader file: %s\n", p.c_str());
                return false;
            }
            ss << "// === " << files[i] << " ===\n" << ifs.rdbuf() << "\n";
        }
        std::string src = ss.str();

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 1);
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "[metal] Metal 4.1 compile failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        if (!cache_dir.empty()) {
            NSString* cdir = [NSString stringWithUTF8String:cache_dir.c_str()];
            [[NSFileManager defaultManager] createDirectoryAtPath:cdir
                                      withIntermediateDirectories:YES attributes:nil error:nil];
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : src) { h ^= c; h *= 1099511628211ULL; }
            char buf[64];
            std::snprintf(buf, sizeof(buf), "/m5x_pso_41_%016llx.metallib", (unsigned long long)h);
            cache_path = cache_dir + buf;
            MTLBinaryArchiveDescriptor* bd = [MTLBinaryArchiveDescriptor new];
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path.c_str()]];
            if ([[NSFileManager defaultManager] fileExistsAtPath:url.path]) bd.url = url;
            bin_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            Class cls = [enc class];
            sel_set_pso   = @selector(setComputePipelineState:);
            sel_set_buf   = @selector(setBuffer:offset:atIndex:);
            sel_set_bytes = @selector(setBytes:length:atIndex:);
            sel_disp_tg   = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
            sel_disp_th   = @selector(dispatchThreads:threadsPerThreadgroup:);
            sel_disp_ind  = @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:);
            sel_barrier   = @selector(memoryBarrierWithScope:);
            fn_set_pso   = (SetPsoFn)class_getMethodImplementation(cls, sel_set_pso);
            fn_set_buf   = (SetBufFn)class_getMethodImplementation(cls, sel_set_buf);
            fn_set_bytes = (SetBytesFn)class_getMethodImplementation(cls, sel_set_bytes);
            fn_disp_tg   = (DispTgFn)class_getMethodImplementation(cls, sel_disp_tg);
            fn_disp_th   = (DispThFn)class_getMethodImplementation(cls, sel_disp_th);
            fn_disp_ind  = (DispIndFn)class_getMethodImplementation(cls, sel_disp_ind);
            fn_barrier   = (BarrierFn)class_getMethodImplementation(cls, sel_barrier);
            [enc endEncoding];
        }

        bool dirty = false;
        for (uint32_t i = 0; i < PSO_COUNT; ++i) {
            @autoreleasepool {
                NSString* fn_name = [NSString stringWithUTF8String:kPsoNames[i]];
                id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
                if (!fn) {
                    std::fprintf(stderr, "[metal] Missing shader function: %s\n", kPsoNames[i]);
                    return false;
                }
                MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
                desc.computeFunction = fn;
                desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                if (bin_archive) desc.binaryArchives = @[bin_archive];
                NSError* perr = nil;
                psos[i] = [device newComputePipelineStateWithDescriptor:desc
                                                                options:MTLPipelineOptionNone
                                                             reflection:nil
                                                                  error:&perr];
                if (!psos[i]) {
                    std::fprintf(stderr, "[metal] PSO build failed for %s: %s\n",
                                 kPsoNames[i], perr ? [[perr localizedDescription] UTF8String] : "unknown");
                    return false;
                }
                if (bin_archive) {
                    NSError* aerr = nil;
                    if ([bin_archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                        dirty = true;
                    }
                }
            }
        }
        if (bin_archive && dirty && !cache_path.empty()) {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path.c_str()]];
            [bin_archive serializeToURL:url error:&err];
        }
        std::fprintf(stderr, "[metal] Compiled %u Metal 4.1 PSOs\n", PSO_COUNT);
        return true;
    }

    // Transient staging buffer (NOT added to MTLResidencySet — zero double-pinning!)
    id<MTLBuffer> alloc_staging(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        return [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned
                                              options:MTLResourceStorageModeShared];
        resident_bufs.push_back(b);
        return b;
    }

    id<MTLBuffer> alloc_private_ro(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned
                                              options:MTLResourceStorageModePrivate];
        resident_bufs.push_back(b);
        return b;
    }

    id<MTLBuffer> alloc_private_rw(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned
                                              options:MTLResourceStorageModePrivate];
        resident_bufs.push_back(b);
        return b;
    }

    id<MTLBuffer> upload_private_ro(id<MTLBuffer> staging, size_t bytes) {
        id<MTLBuffer> dst = alloc_private_ro(bytes);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:staging sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return dst;
    }

    void commit_residency() {
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = resident_bufs.size() + 64;
        NSError* err = nil;
        res_set = [device newResidencySetWithDescriptor:rd error:&err];
        if (!res_set) {
            std::fprintf(stderr, "[metal] ResidencySet unavailable: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "none");
            return;
        }
        pinned_bytes = 0;
        for (id<MTLBuffer> b : resident_bufs) {
            [res_set addAllocation:b];
            pinned_bytes += [b length];
        }
        [res_set commit];
        [res_set requestResidency];
        [queue addResidencySet:res_set];

        keepalive_buf = [device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
        keepalive_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
                                                 dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        dispatch_source_set_timer(keepalive_timer,
                                  dispatch_time(DISPATCH_TIME_NOW, 750 * NSEC_PER_MSEC),
                                  750 * NSEC_PER_MSEC, 100 * NSEC_PER_MSEC);
        id<MTLCommandQueue> q = queue;
        id<MTLBuffer> kb = keepalive_buf;
        dispatch_source_set_event_handler(keepalive_timer, ^{
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:kb range:NSMakeRange(0, 64) value:0];
                [bl endEncoding];
                [cb commit];
            }
        });
        dispatch_resume(keepalive_timer);
        std::fprintf(stderr, "[metal] Pinned %zu allocations (%.2f GiB) in MTLResidencySet + 750ms keepalive\n",
                     resident_bufs.size(), double(pinned_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    inline void set_pso(__unsafe_unretained id<MTLComputeCommandEncoder> enc, PsoId id) const {
        fn_set_pso(enc, sel_set_pso, psos[id]);
    }
    inline void set_buf(__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                        __unsafe_unretained id<MTLBuffer> buf, NSUInteger off, NSUInteger idx) const {
        fn_set_buf(enc, sel_set_buf, buf, off, idx);
    }
    inline void set_bytes(__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                          const void* data, NSUInteger len, NSUInteger idx) const {
        fn_set_bytes(enc, sel_set_bytes, data, len, idx);
    }
    inline void disp_tg(__unsafe_unretained id<MTLComputeCommandEncoder> enc, MTLSize g, MTLSize tg) const {
        fn_disp_tg(enc, sel_disp_tg, g, tg);
    }
    inline void disp_th(__unsafe_unretained id<MTLComputeCommandEncoder> enc, MTLSize g, MTLSize tg) const {
        fn_disp_th(enc, sel_disp_th, g, tg);
    }
    inline void disp_ind(__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                         __unsafe_unretained id<MTLBuffer> ind, NSUInteger off, MTLSize tg) const {
        fn_disp_ind(enc, sel_disp_ind, ind, off, tg);
    }
    inline void barrier(__unsafe_unretained id<MTLComputeCommandEncoder> enc) const {
        fn_barrier(enc, sel_barrier, MTLBarrierScopeBuffers);
    }
};

} // namespace m5x
