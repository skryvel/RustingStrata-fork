// The dense prompt GEMM of a BF16 (MXFP8 0) or MXFP8 (MXFP8 1: 33 bytes a block of 32, an E8M0 scale 2^(e - 127), then
// 32 E4M3) matrix on f16 cooperative matrices, in larger tiles than gemm_f: the same f16 inputs (x and the weights
// rounded to f16 to nearest even, summed in f32), y = sc * result as floats. Positions 0 .. nd: row m reads
// x row m (floats, xs apart, a multiple of 4) and writes y row m (ys values apart, a multiple of 4); rows a multiple
// of 8, cols (nk steps of 64) a multiple of 64 (BF16) or 128 (MXFP8: a word past the matrix is never read).
// Workgroup: 256 positions x 128 weight rows, 512 invocations; subgroup w 32 x 64 of it (2 x 4 tiles of 16 x 16 x 16),
// K steps of 64; one shared buffer for X and W, step kb + 1 loaded into registers while kb's products run.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#if MXFP8
#extension GL_EXT_float_e4m3 : require
#endif
layout(local_size_x = 512) in;
#include "common.glsl"
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(push_constant) uniform P { uint64_t w; uint64_t x; F32 y; uint nd; uint xs; uint ys; uint rows; uint nk; float sc; } p;
const uint BM = 256, BN = 128, PS = 36;  // PS: a tile row in words, 64 halves of a K step and 8 of padding
shared uint xa[BM * PS], wb[BN * PS];
uint h2(vec2 v) { return packFloat2x16(f16vec2(v)); }
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

void main() {
    uint tid = gl_LocalInvocationID.x, w = WARP, n0 = gl_WorkGroupID.x * BN, cols = p.nk * 64;
    uint m0 = gl_WorkGroupID.y * BM, cnt = min(BM, p.nd - m0);
    // W: invocation (wr, wq) converts values 16 wq .. 16 wq + 15 of a step in row wr.
    uint wr = tid >> 2, wq = tid & 3;
    bool wok = n0 + wr < p.rows;
#if MXFP8
    // Half a block: its scale byte and the 16 E4M3 bytes from the 5 aligned words around them.
    uint64_t wp = p.w + uint64_t(n0 + wr) * (cols / 32 * 33) + 33 * (wq >> 1);
    uint ds = 1 + 16 * (wq & 1);
    U8 w8 = U8(p.w);
#else
    uint64_t wp = p.w + 2 * (uint64_t(n0 + wr) * cols + 16 * wq);
#endif
    // X: invocation (xr, xh) converts values 32 xh .. 32 xh + 31 of a step in tile row xr.
    uint xr = tid >> 1, xh = tid & 1;
    bool xok = xr < cnt;
    uint64_t xp = p.x + 4 * (uint64_t(xok ? m0 + xr : 0) * p.xs + 32 * xh);
    uint bm = (w >> 1) * 32, bn = (w & 1) * 64;
    ACC c[2][4];
    [[unroll]] for (uint i = 0; i < 2; i++) [[unroll]] for (uint j = 0; j < 4; j++) c[i][j] = ACC(0.0);
    uvec4 xv[8];
#if MXFP8
    uint wv[5], wsh, we;
    #define LOADW(kb) { uint64_t a = wp + 66 * (kb); uint64_t d = a + ds; wsh = 8 * uint(d & 3); \
        we = wok ? uint(U8(a).v[0]) : 127u; \
        [[unroll]] for (uint i = 0; i < 4; i++) wv[i] = wok ? U32(d & ~uint64_t(3)).v[i] : 0u; \
        wv[4] = wok && wsh != 0 ? U32(d & ~uint64_t(3)).v[4] : 0u; }
    // The 16 values times the block scale, rounded to f16.
    #define STOREW() { float sc = uintBitsToFloat(we == 0u ? 0x00400000u : we << 23); \
        [[unroll]] for (uint i = 0; i < 4; i++) { uint u = wsh == 0 ? wv[i] : (wv[i] >> wsh) | (wv[i + 1] << (32 - wsh)); \
            vec4 v = vec4(uintBitsToFloate4m3EXT(unpack8(u))) * sc; \
            wb[wr * PS + 8 * wq + 2 * i] = h2(v.xy); wb[wr * PS + 8 * wq + 2 * i + 1] = h2(v.zw); } }
#else
    uvec4 wv[2];
    #define LOADW(kb) { [[unroll]] for (uint i = 0; i < 2; i++) wv[i] = wok ? UV4(wp + 128 * (kb)).v[i] : uvec4(0); }
    #define STOREW() { [[unroll]] for (uint i = 0; i < 2; i++) [[unroll]] for (uint e = 0; e < 4; e++) { uint u = wv[i][e]; \
            wb[wr * PS + 8 * wq + 4 * i + e] = h2(vec2(uintBitsToFloat(u << 16), uintBitsToFloat(u & 0xFFFF0000u))); } }
#endif
    #define LOAD(kb) { \
        [[unroll]] for (uint i = 0; i < 8; i++) xv[i] = xok ? UV4(xp + 256 * (kb)).v[i] : uvec4(0); \
        LOADW(kb) }
    #define STORE() { \
        [[unroll]] for (uint i = 0; i < 8; i++) { vec4 v = uintBitsToFloat(xv[i]); uint o = xr * PS + 16 * xh + 2 * i; \
            xa[o] = h2(v.xy); xa[o + 1] = h2(v.zw); } \
        STOREW() }
    LOAD(0u);
    for (uint kb = 0; kb < p.nk; kb++) {
        STORE();
        barrier();
        if (kb + 1 < p.nk) LOAD(kb + 1);
        if (bm < cnt) [[unroll]] for (uint h = 0; h < 4; h++) {
            MB b[4];
            MA a[2];
            [[unroll]] for (uint j = 0; j < 4; j++) coopMatLoad(b[j], wb, (bn + 16 * j) * PS + 8 * h, PS, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint i = 0; i < 2; i++) coopMatLoad(a[i], xa, (bm + 16 * i) * PS + 8 * h, PS, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint i = 0; i < 2; i++) [[unroll]] for (uint j = 0; j < 4; j++) c[i][j] = coopMatMulAdd(a[i], b[j], c[i][j]);
        }
        barrier();
    }
    if (bm >= cnt) return;
    // Each 16 x 16 sum through the subgroup's 1 KB of the (now free) X buffer, then 8 adjacent floats of a row at once.
    uint lane = LANE, rr = lane >> 1, cc = 8 * (lane & 1), so = w * 256;
    [[unroll]] for (uint i = 0; i < 2; i++) [[unroll]] for (uint j = 0; j < 4; j++) {
        coopMatStore(c[i][j], xa, so, 16, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        uint r = bm + 16 * i + rr, n = n0 + bn + 16 * j + cc;
        float v[8];
        [[unroll]] for (uint q = 0; q < 8; q++) v[q] = uintBitsToFloat(xa[so + rr * 16 + cc + q]) * p.sc;
        subgroupBarrier();
        if (r >= cnt || n >= p.rows) continue;
        UV4 yp = UV4(uint64_t(p.y) + 4 * (uint64_t(m0 + r) * p.ys + n));
        yp.v[0] = floatBitsToUint(vec4(v[0], v[1], v[2], v[3]));
        yp.v[1] = floatBitsToUint(vec4(v[4], v[5], v[6], v[7]));
    }
}
