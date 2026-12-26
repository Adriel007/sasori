#pragma once

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace fq {

// GGUF value type enums
constexpr uint32_t GGUF_TYPE_UINT8   = 0;
constexpr uint32_t GGUF_TYPE_INT8    = 1;
constexpr uint32_t GGUF_TYPE_UINT16  = 2;
constexpr uint32_t GGUF_TYPE_INT16   = 3;
constexpr uint32_t GGUF_TYPE_UINT32  = 4;
constexpr uint32_t GGUF_TYPE_INT32   = 5;
constexpr uint32_t GGUF_TYPE_FLOAT32 = 6;
constexpr uint32_t GGUF_TYPE_BOOL    = 7;
constexpr uint32_t GGUF_TYPE_STRING  = 8;
constexpr uint32_t GGUF_TYPE_ARRAY   = 9;
constexpr uint32_t GGUF_TYPE_UINT64  = 10;
constexpr uint32_t GGUF_TYPE_INT64   = 11;
constexpr uint32_t GGUF_TYPE_FLOAT64 = 12;

constexpr uint32_t GGML_TYPE_F32   = 0;
constexpr uint32_t GGML_TYPE_F16   = 1;
constexpr uint32_t GGML_TYPE_BF16  = 30;
constexpr uint32_t GGML_TYPE_TCQ64 = 51;

static inline size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
        default: fprintf(stderr, "Unknown GGUF scalar type %u\n", t); abort();
    }
}

struct GgufKvRaw {
    std::string key;
    uint32_t vtype;
    size_t val_off; // byte offset in mmap where value payload starts (after key & vtype)
    size_t val_len; // byte length of value payload
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // ggml order: ne0, ne1, ...
    uint32_t type;
    uint64_t offset; // relative to data_start
    size_t nbytes;
};

struct GgufReader {
    int fd = -1;
    const uint8_t * base = nullptr;
    size_t file_size = 0;
    uint32_t version = 0;
    uint32_t alignment = 32;
    size_t data_start = 0;
    std::vector<GgufKvRaw> kvs;
    std::vector<GgufTensorInfo> tensors;
    std::unordered_map<std::string, size_t> tmap;

    bool open(const std::string & path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) != 0) { ::close(fd); fd = -1; return false; }
        file_size = (size_t)st.st_size;
        void * p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); fd = -1; return false; }
        base = (const uint8_t *)p;
        madvise((void *)base, file_size, MADV_SEQUENTIAL);

        size_t pos = 0;
        auto read_u32 = [&]() -> uint32_t { uint32_t v; memcpy(&v, base + pos, 4); pos += 4; return v; };
        auto read_u64 = [&]() -> uint64_t { uint64_t v; memcpy(&v, base + pos, 8); pos += 8; return v; };
        auto read_str = [&]() -> std::string {
            uint64_t n = read_u64();
            std::string s((const char *)(base + pos), (size_t)n);
            pos += (size_t)n;
            return s;
        };

        if (memcmp(base, "GGUF", 4) != 0) { fprintf(stderr, "Bad GGUF magic\n"); return false; }
        pos = 4;
        version = read_u32();
        if (version != 3) { fprintf(stderr, "Expected GGUF v3, got %u\n", version); return false; }
        uint64_t n_tensors = read_u64();
        uint64_t n_kv = read_u64();

        alignment = 32;
        kvs.reserve((size_t)n_kv);
        for (uint64_t i = 0; i < n_kv; i++) {
            std::string key = read_str();
            uint32_t vtype = read_u32();
            size_t v_start = pos;
            if (vtype == GGUF_TYPE_STRING) {
                uint64_t slen = read_u64();
                pos += (size_t)slen;
            } else if (vtype == GGUF_TYPE_ARRAY) {
                uint32_t etype = read_u32();
                uint64_t cnt = read_u64();
                if (etype == GGUF_TYPE_STRING) {
                    for (uint64_t j = 0; j < cnt; j++) {
                        uint64_t slen = read_u64();
                        pos += (size_t)slen;
                    }
                } else {
                    pos += (size_t)cnt * gguf_scalar_size(etype);
                }
            } else {
                size_t sz = gguf_scalar_size(vtype);
                if (key == "general.alignment" && vtype == GGUF_TYPE_UINT32) {
                    uint32_t a; memcpy(&a, base + pos, 4); alignment = a;
                }
                pos += sz;
            }
            kvs.push_back({std::move(key), vtype, v_start, pos - v_start});
        }

        tensors.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; i++) {
            GgufTensorInfo ti;
            ti.name = read_str();
            uint32_t nd = read_u32();
            ti.dims.resize(nd);
            uint64_t numel = 1;
            for (uint32_t d = 0; d < nd; d++) { ti.dims[d] = read_u64(); numel *= ti.dims[d]; }
            ti.type = read_u32();
            ti.offset = read_u64();
            if (ti.type == GGML_TYPE_F32) ti.nbytes = (size_t)numel * 4;
            else if (ti.type == GGML_TYPE_F16 || ti.type == GGML_TYPE_BF16) ti.nbytes = (size_t)numel * 2;
            else if (ti.type == GGML_TYPE_TCQ64) ti.nbytes = (size_t)(numel / 128) * 34;
            else { fprintf(stderr, "Unexpected tensor type %u for %s\n", ti.type, ti.name.c_str()); return false; }
            tmap[ti.name] = tensors.size();
            tensors.push_back(std::move(ti));
        }

        data_start = (pos + alignment - 1) & ~((size_t)alignment - 1);
        return true;
    }

    const uint8_t * tensor_data(const std::string & name) const {
        auto it = tmap.find(name);
        if (it == tmap.end()) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); abort(); }
        return base + data_start + tensors[it->second].offset;
    }

    const GgufTensorInfo & tensor_info(const std::string & name) const {
        auto it = tmap.find(name);
        if (it == tmap.end()) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); abort(); }
        return tensors[it->second];
    }

    void close() {
        if (base) { munmap((void *)base, file_size); base = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
    }
    ~GgufReader() { close(); }
};

// Minimal SHA-256 (FIPS 180-4) for deterministic_rademacher seed parity with Python hashlib.sha256
static inline void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    uint32_t h[8] = {
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
    };
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
    size_t padded_len = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> buf(padded_len, 0);
    memcpy(buf.data(), data, len);
    buf[len] = 0x80;
    uint64_t bit_len = (uint64_t)len * 8;
    for (int i = 0; i < 8; i++) buf[padded_len - 1 - i] = (uint8_t)(bit_len >> (8 * i));

    for (size_t off = 0; off < padded_len; off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)buf[off + 4*i] << 24) | ((uint32_t)buf[off + 4*i + 1] << 16)
                 | ((uint32_t)buf[off + 4*i + 2] << 8) | ((uint32_t)buf[off + 4*i + 3]);
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    for (int i = 0; i < 8; i++) {
        out[4*i+0] = (uint8_t)(h[i] >> 24);
        out[4*i+1] = (uint8_t)(h[i] >> 16);
        out[4*i+2] = (uint8_t)(h[i] >> 8);
        out[4*i+3] = (uint8_t)(h[i]);
    }
}

// Bit-exact match to ptq_core.deterministic_rademacher(key, n)
static inline std::vector<float> deterministic_rademacher_f32(const std::string & key, int n, std::vector<int32_t> * out_i32 = nullptr) {
    uint8_t digest[32];
    sha256_bytes((const uint8_t *)key.data(), key.size(), digest);
    uint32_t seed = ((uint32_t)digest[0] << 24) | ((uint32_t)digest[1] << 16)
                  | ((uint32_t)digest[2] << 8)  | ((uint32_t)digest[3]);
    std::mt19937 gen(seed);
    std::vector<float> res(n);
    if (out_i32) out_i32->resize(n);
    for (int i = 0; i < n; i++) {
        int32_t s = (int32_t)((gen() & 1u) * 2u) - 1;
        res[i] = (float)s;
        if (out_i32) (*out_i32)[i] = s;
    }
    return res;
}

// Load 1D float32 numpy .npy file (universal_gauss_cb64.npy, 64 floats)
static inline std::vector<float> load_npy_f32_1d(const std::string & path, int expected_len) {
    FILE * fp = fopen(path.c_str(), "rb");
    if (!fp) { fprintf(stderr, "Cannot open npy: %s\n", path.c_str()); abort(); }
    uint8_t magic[8];
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "\x93NUMPY", 6) != 0) {
        fprintf(stderr, "Bad npy magic in %s\n", path.c_str()); abort();
    }
    uint32_t hlen = 0;
    if (magic[6] == 1) {
        uint16_t h16 = 0;
        if (fread(&h16, 2, 1, fp) != 1) abort();
        hlen = h16;
    } else {
        if (fread(&hlen, 4, 1, fp) != 1) abort();
    }
    std::string hdr(hlen, '\0');
    if (fread(hdr.data(), 1, hlen, fp) != hlen) abort();
    bool is_f64 = (hdr.find("<f8") != std::string::npos || hdr.find("float64") != std::string::npos);
    bool is_f32 = (hdr.find("<f4") != std::string::npos || hdr.find("float32") != std::string::npos);
    std::vector<float> out(expected_len);
    if (is_f32) {
        if ((int)fread(out.data(), sizeof(float), expected_len, fp) != expected_len) abort();
    } else if (is_f64) {
        std::vector<double> tmp(expected_len);
        if ((int)fread(tmp.data(), sizeof(double), expected_len, fp) != expected_len) abort();
        for (int i = 0; i < expected_len; i++) out[i] = (float)tmp[i];
    } else {
        fprintf(stderr, "Unsupported npy dtype header: %s\n", hdr.c_str()); abort();
    }
    fclose(fp);
    return out;
}

// Direct GGUF v3 writer matching write_gguf_v3(out_path, kvs, tensors, alignment=64) byte-for-byte
struct GgufOutKv {
    std::string key;
    uint32_t vtype;
    std::vector<uint8_t> raw_payload;
};

static inline void append_u32(std::vector<uint8_t> & v, uint32_t x) {
    size_t p = v.size(); v.resize(p + 4); memcpy(v.data() + p, &x, 4);
}
static inline void append_u64(std::vector<uint8_t> & v, uint64_t x) {
    size_t p = v.size(); v.resize(p + 8); memcpy(v.data() + p, &x, 8);
}
static inline void append_f32(std::vector<uint8_t> & v, float x) {
    size_t p = v.size(); v.resize(p + 4); memcpy(v.data() + p, &x, 4);
}
static inline void append_str(std::vector<uint8_t> & v, const std::string & s) {
    append_u64(v, (uint64_t)s.size());
    size_t p = v.size(); v.resize(p + s.size()); memcpy(v.data() + p, s.data(), s.size());
}

static inline GgufOutKv make_kv_u32(const std::string & k, uint32_t val) {
    GgufOutKv kv{k, GGUF_TYPE_UINT32, {}}; append_u32(kv.raw_payload, val); return kv;
}
static inline GgufOutKv make_kv_f32(const std::string & k, float val) {
    GgufOutKv kv{k, GGUF_TYPE_FLOAT32, {}}; append_f32(kv.raw_payload, val); return kv;
}
static inline GgufOutKv make_kv_bool(const std::string & k, bool val) {
    GgufOutKv kv{k, GGUF_TYPE_BOOL, {(uint8_t)(val ? 1 : 0)}}; return kv;
}
static inline GgufOutKv make_kv_str(const std::string & k, const std::string & val) {
    GgufOutKv kv{k, GGUF_TYPE_STRING, {}}; append_str(kv.raw_payload, val); return kv;
}
static inline GgufOutKv make_kv_i8_arr(const std::string & k, const int8_t * data, size_t n) {
    GgufOutKv kv{k, GGUF_TYPE_ARRAY, {}};
    append_u32(kv.raw_payload, GGUF_TYPE_INT8);
    append_u64(kv.raw_payload, (uint64_t)n);
    size_t p = kv.raw_payload.size(); kv.raw_payload.resize(p + n);
    memcpy(kv.raw_payload.data() + p, data, n);
    return kv;
}
static inline GgufOutKv make_kv_i32_arr(const std::string & k, const int32_t * data, size_t n) {
    GgufOutKv kv{k, GGUF_TYPE_ARRAY, {}};
    append_u32(kv.raw_payload, GGUF_TYPE_INT32);
    append_u64(kv.raw_payload, (uint64_t)n);
    size_t p = kv.raw_payload.size(); kv.raw_payload.resize(p + n * 4);
    memcpy(kv.raw_payload.data() + p, data, n * 4);
    return kv;
}
static inline GgufOutKv make_kv_str_arr(const std::string & k, const std::vector<std::string> & arr) {
    GgufOutKv kv{k, GGUF_TYPE_ARRAY, {}};
    append_u32(kv.raw_payload, GGUF_TYPE_STRING);
    append_u64(kv.raw_payload, (uint64_t)arr.size());
    for (const auto & s : arr) append_str(kv.raw_payload, s);
    return kv;
}

static inline size_t write_tcq64_gguf_v3(
    const std::string & out_path,
    const GgufReader & f16_ref,
    const std::vector<std::string> & weight_names_all,
    const std::unordered_map<std::string, std::vector<uint8_t>> & tcq_blobs,
    const std::vector<int32_t> & sign_widths,
    const std::vector<int32_t> & sign_values,
    const int8_t C_i8[64],
    float escala,
    uint32_t alignment = 64
) {
    // 1) Build exact KV list matching Stage 14C quantize_v24_from_cache.py
    std::vector<GgufOutKv> kvs;
    kvs.reserve(f16_ref.kvs.size() + 12 + weight_names_all.size() * 2);
    for (const auto & kv : f16_ref.kvs) {
        if (kv.key == "general.alignment" || kv.key == "tcq.tail_biting" || kv.key == "tcq.v3_packed" || kv.key == "tcq.sign_sep") continue;
        if (kv.key == "general.file_type") {
            kvs.push_back(make_kv_u32("general.file_type", 32u));
        } else {
            GgufOutKv okv;
            okv.key = kv.key;
            okv.vtype = kv.vtype;
            okv.raw_payload.assign(f16_ref.base + kv.val_off, f16_ref.base + kv.val_off + kv.val_len);
            kvs.push_back(std::move(okv));
        }
    }
    // PRISM KVs
    kvs.push_back(make_kv_u32("prism.hadamard.version", 1u));
    kvs.push_back(make_kv_bool("prism.hadamard.tied_output", false));
    kvs.push_back(make_kv_u32("prism.hadamard.block_size", 128u));
    kvs.push_back(make_kv_str("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard"));
    kvs.push_back(make_kv_str("prism.hadamard.axis", "input-last-dimension"));
    kvs.push_back(make_kv_str("prism.hadamard.sign_mode", "explicit"));
    kvs.push_back(make_kv_i32_arr("prism.hadamard.sign_widths", sign_widths.data(), sign_widths.size()));
    kvs.push_back(make_kv_i32_arr("prism.hadamard.sign_values", sign_values.data(), sign_values.size()));
    kvs.push_back(make_kv_str_arr("prism.hadamard.weight_names", weight_names_all));
    kvs.push_back(make_kv_bool("prism.hadamard.gdn_v_grouped", false));
    // Tail-biting & v3_packed flags + per-tensor codebook & scale
    kvs.push_back(make_kv_bool("tcq.tail_biting", true));
    kvs.push_back(make_kv_bool("tcq.v3_packed", true));
    for (const auto & name : weight_names_all) {
        kvs.push_back(make_kv_i8_arr("tcq.livro." + name, C_i8, 64));
        kvs.push_back(make_kv_f32("tcq.escala." + name, escala));
    }
    kvs.push_back(make_kv_u32("general.alignment", alignment));

    // 2) Precompute tensor table & aligned offsets
    struct OutTensorRef {
        const GgufTensorInfo * orig;
        uint32_t type;
        const uint8_t * ptr;
        size_t nbytes;
        uint64_t offset;
    };
    std::vector<OutTensorRef> trefs;
    trefs.reserve(f16_ref.tensors.size());
    uint64_t cur_off = 0;
    for (const auto & t : f16_ref.tensors) {
        OutTensorRef r;
        r.orig = &t;
        auto it = tcq_blobs.find(t.name);
        if (it != tcq_blobs.end()) {
            r.type = GGML_TYPE_TCQ64;
            r.ptr = it->second.data();
            r.nbytes = it->second.size();
        } else {
            r.type = t.type;
            r.ptr = f16_ref.base + f16_ref.data_start + t.offset;
            r.nbytes = t.nbytes;
        }
        r.offset = cur_off;
        cur_off += r.nbytes;
        uint64_t rem = cur_off % alignment;
        if (rem) cur_off += (alignment - rem);
        trefs.push_back(r);
    }

    // 3) Serialize header in memory then stream tensor payloads with large stdio buffer
    std::vector<uint8_t> hdr;
    hdr.reserve(8 * 1024 * 1024);
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    append_u32(hdr, 3u);
    append_u64(hdr, (uint64_t)trefs.size());
    append_u64(hdr, (uint64_t)kvs.size());
    for (const auto & kv : kvs) {
        append_str(hdr, kv.key);
        append_u32(hdr, kv.vtype);
        hdr.insert(hdr.end(), kv.raw_payload.begin(), kv.raw_payload.end());
    }
    for (const auto & r : trefs) {
        append_str(hdr, r.orig->name);
        append_u32(hdr, (uint32_t)r.orig->dims.size());
        for (uint64_t d : r.orig->dims) append_u64(hdr, d);
        append_u32(hdr, r.type);
        append_u64(hdr, r.offset);
    }
    size_t pad = (alignment - (hdr.size() % alignment)) % alignment;
    hdr.insert(hdr.end(), pad, 0u);

    FILE * fp = fopen(out_path.c_str(), "wb");
    if (!fp) { fprintf(stderr, "Cannot open %s for writing\n", out_path.c_str()); abort(); }
    static std::vector<char> io_buf(1 << 22);
    setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    if (fwrite(hdr.data(), 1, hdr.size(), fp) != hdr.size()) abort();
    static const uint8_t zeros[64] = {0};
    size_t total_written = hdr.size();
    for (const auto & r : trefs) {
        if (fwrite(r.ptr, 1, r.nbytes, fp) != r.nbytes) abort();
        total_written += r.nbytes;
        size_t rem = r.nbytes % alignment;
        if (rem) {
            size_t p = alignment - rem;
            if (fwrite(zeros, 1, p, fp) != p) abort();
            total_written += p;
        }
    }
    fclose(fp);
    return total_written;
}

} // namespace fq
