// include/basalt/remote/protocol.hpp - the wire of the remote expert peers (BSRP v1): the one message framing, the
// message types and the little-endian payloads both sides speak.
//
// Every message is a fixed 16-byte header followed by one contiguous payload, sent as a single write. The encoding
// is explicit little-endian (x86-64 and Arm64 natively, so no byte swaps on either side) and every read is bounds
// checked: a short or oversized message is a protocol error, never an over-read. The hot path (EVAL_BATCH /
// EVAL_RESULT) carries activations as FP32 (v1.0), which is what makes a remote row bitwise the local pool's row.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::remote {

/// "BSRP" little-endian: the first four bytes of every message.
constexpr uint32_t kMagic = 0x50525342u;
constexpr uint16_t kVersion = 1;
constexpr size_t kHeaderBytes = 16;
/// A message past this is a broken peer or a bad length field: never allocate for it.
constexpr uint64_t kMaxMessage = 1ull << 30;

enum MsgType : uint16_t {
    kHello = 1,          ///< host -> worker: protocol version and flags
    kHelloAck = 2,       ///< worker -> host: status, ISA, workers, RAM available
    kInitModel = 3,      ///< host -> worker: the expert geometry and the layers' formats
    kInitModelAck = 4,   ///< worker -> host: status and the RAM budget
    kUploadExpert = 5,   ///< host -> worker: one expert's blob (layer, expert, bytes, blob)
    kLoadLocalExpert = 6, ///< reserved: the worker reads the blob from its own pack (not in v1)
    kLoadDone = 7,       ///< host -> worker: the last upload of the start
    kLoadDoneAck = 8,    ///< worker -> host: status (0: every expert landed)
    kEvalBatch = 9,      ///< host -> worker: one layer's remote share (the hot path)
    kEvalResult = 10,    ///< worker -> host: the rows of that batch (the hot path)
    kPing = 11,          ///< either way: a timestamp, for the RTT of the start
    kPong = 12,          ///< the answer to a PING
    kClose = 13,         ///< host -> worker: a graceful end
};

/// The status codes of the ACK messages (i32). 0 is success; the rest name what refused.
constexpr int kStatusOk = 0;
constexpr int kStatusBadMessage = -1;   ///< a header or payload that does not parse
constexpr int kStatusBudget = -2;       ///< the worker's RAM budget cannot hold what was asked
constexpr int kStatusUnknownExpert = -3; ///< a blob the worker was never sent
constexpr int kStatusNotReady = -4;      ///< the geometry (INIT_MODEL) has not landed yet
constexpr int kStatusInternal = -5;      ///< the worker could not do what was asked

/// HELLO_ACK isa_flags: what the worker's CPUs compute with.
constexpr uint32_t kIsaAvx2 = 1u << 0;
constexpr uint32_t kIsaAvx512 = 1u << 1;
constexpr uint32_t kIsaNeon = 1u << 2;

/// EVAL_BATCH act_flags and EVAL_RESULT out_flags: the sample format of the floats that follow (v1.0: FP32 only).
constexpr uint32_t kActF32 = 1u << 0;

/// The 16 bytes every message starts with.
struct MsgHeader {
    uint32_t magic = kMagic;
    uint16_t version = kVersion;
    uint16_t type = 0;
    uint32_t seq = 0;
    uint32_t payload_bytes = 0;
};

inline void put_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}
inline void put_u32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) ((v >> 8) & 0xff);
    p[2] = (uint8_t) ((v >> 16) & 0xff);
    p[3] = (uint8_t) (v >> 24);
}
inline uint16_t get_u16(const uint8_t* p) { return (uint16_t) (p[0] | ((uint32_t) p[1] << 8)); }
inline uint32_t get_u32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

/// Parses a header from its 16 bytes; false when it is not a BSRP message of this version.
inline bool parse_header(const uint8_t* p, MsgHeader& h) {
    h.magic = get_u32(p);
    h.version = get_u16(p + 4);
    h.type = get_u16(p + 6);
    h.seq = get_u32(p + 8);
    h.payload_bytes = get_u32(p + 12);
    return h.magic == kMagic && h.version == kVersion;
}

/// Builds one message: the payload as it is written, then the header in front of it (one send).
class Writer {
public:
    void begin(MsgType type, uint32_t seq) {
        payload_.clear();
        type_ = type;
        seq_ = seq;
    }
    void u8(uint8_t v) { payload_.push_back(v); }
    void i32(int32_t v) { u32((uint32_t) v); }
    void u32(uint32_t v) {
        payload_.push_back((uint8_t) (v & 0xff));
        payload_.push_back((uint8_t) ((v >> 8) & 0xff));
        payload_.push_back((uint8_t) ((v >> 16) & 0xff));
        payload_.push_back((uint8_t) (v >> 24));
    }
    void i64(int64_t v) { u64((uint64_t) v); }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) payload_.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
    }
    void f32(float v) {
        uint32_t b;
        std::memcpy(&b, &v, 4);
        u32(b);
    }
    void raw(const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*) p;
        payload_.insert(payload_.end(), b, b + n);
    }
    /// The whole message: header first, then the payload.
    std::vector<uint8_t> message() const {
        std::vector<uint8_t> out;
        out.reserve(kHeaderBytes + payload_.size());
        uint8_t h[16];
        put_u32(h, kMagic);
        put_u16(h + 4, kVersion);
        put_u16(h + 6, (uint16_t) type_);
        put_u32(h + 8, seq_);
        put_u32(h + 12, (uint32_t) payload_.size());
        out.insert(out.end(), h, h + 16);
        out.insert(out.end(), payload_.begin(), payload_.end());
        return out;
    }
    size_t payload_bytes() const { return payload_.size(); }

private:
    std::vector<uint8_t> payload_;
    MsgType type_ = kClose;
    uint32_t seq_ = 0;
};

/// Reads one message's payload; every read past its end fails instead of reading on.
class Reader {
public:
    Reader(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    bool u8(uint8_t& v) {
        if (left() < 1) return false;
        v = p_[off_++];
        return true;
    }
    bool u16(uint16_t& v) {
        if (left() < 2) return false;
        v = get_u16(p_ + off_);
        off_ += 2;
        return true;
    }
    bool i32(int32_t& v) {
        uint32_t u;
        if (!u32(u)) return false;
        v = (int32_t) u;
        return true;
    }
    bool u32(uint32_t& v) {
        if (left() < 4) return false;
        v = get_u32(p_ + off_);
        off_ += 4;
        return true;
    }
    bool i64(int64_t& v) {
        uint64_t u;
        if (!u64(u)) return false;
        v = (int64_t) u;
        return true;
    }
    bool u64(uint64_t& v) {
        if (left() < 8) return false;
        v = 0;
        for (int i = 0; i < 8; ++i) v |= ((uint64_t) p_[off_ + i]) << (8 * i);
        off_ += 8;
        return true;
    }
    bool f32(float& v) {
        uint32_t b;
        if (!u32(b)) return false;
        std::memcpy(&v, &b, 4);
        return true;
    }
    bool raw(void* dst, size_t n) {
        if (left() < n) return false;
        std::memcpy(dst, p_ + off_, n);
        off_ += n;
        return true;
    }
    /// The next `n` bytes where they are (no copy): the reader must outlive the view. False past the end.
    const uint8_t* peek(size_t n) {
        if (left() < n) return nullptr;
        const uint8_t* p = p_ + off_;
        off_ += n;
        return p;
    }
    size_t left() const { return n_ - off_; }
    bool done() const { return off_ == n_; }

private:
    const uint8_t* p_;
    size_t n_;
    size_t off_ = 0;
};

/// One layer's format as the host computes it, and (v8) the experts' own types inside it. The worker rebuilds the
/// same NativeFmt from these numbers with the same native_fmt() call, so the arithmetic cannot drift.
struct LayerWire {
    int32_t gu_type = -1, up_type = -1, d_type = -1;
    float clamp = 0, gate_softcap = 0, up_softcap = 0;
    bool gelu = false;
    std::vector<int32_t> expert_gu_type{}, expert_up_type{}, expert_d_type{};   ///< v8 only, n_expert entries each
};

/// What INIT_MODEL carries: the geometry every layer's experts share and the layers' formats.
struct ModelWire {
    int32_t n_layers = 0, n_expert = 0, n_embd = 0, n_ff = 0;
    bool per_expert_v8 = false;
    std::vector<LayerWire> layers;
};

inline void write_model(Writer& w, uint32_t seq, const ModelWire& m) {
    w.begin(kInitModel, seq);
    w.i32(m.n_layers);
    w.i32(m.n_expert);
    w.i32(m.n_embd);
    w.i32(m.n_ff);
    w.u8(m.per_expert_v8 ? 1 : 0);
    for (const LayerWire& l : m.layers) {
        w.i32(l.gu_type);
        w.i32(l.up_type);
        w.i32(l.d_type);
        w.f32(l.clamp);
        w.f32(l.gate_softcap);
        w.f32(l.up_softcap);
        w.u8(l.gelu ? 1 : 0);
        if (m.per_expert_v8)
            for (int32_t e = 0; e < m.n_expert; ++e) {
                w.i32((size_t) e < l.expert_gu_type.size() ? l.expert_gu_type[(size_t) e] : -1);
                w.i32((size_t) e < l.expert_up_type.size() ? l.expert_up_type[(size_t) e] : -1);
                w.i32((size_t) e < l.expert_d_type.size() ? l.expert_d_type[(size_t) e] : -1);
            }
    }
}

/// Reads a ModelWire; false when it does not parse or its counts are out of range.
inline bool read_model(Reader& r, ModelWire& m, uint32_t n_expert_max) {
    uint8_t v8 = 0;
    if (!r.i32(m.n_layers) || !r.i32(m.n_expert) || !r.i32(m.n_embd) || !r.i32(m.n_ff) || !r.u8(v8)) return false;
    m.per_expert_v8 = v8 != 0;
    if (m.n_layers < 0 || m.n_layers > 4096 || m.n_expert < 0 || m.n_expert > (int32_t) n_expert_max || m.n_embd <= 0 ||
        m.n_ff <= 0)
        return false;
    m.layers.clear();
    m.layers.reserve((size_t) m.n_layers);
    for (int32_t l = 0; l < m.n_layers; ++l) {
        LayerWire lw;
        uint8_t gelu;
        if (!r.i32(lw.gu_type) || !r.i32(lw.up_type) || !r.i32(lw.d_type) || !r.f32(lw.clamp) || !r.f32(lw.gate_softcap) ||
            !r.f32(lw.up_softcap) || !r.u8(gelu))
            return false;
        lw.gelu = gelu != 0;
        if (m.per_expert_v8) {
            lw.expert_gu_type.resize((size_t) m.n_expert);
            lw.expert_up_type.resize((size_t) m.n_expert);
            lw.expert_d_type.resize((size_t) m.n_expert);
            for (int32_t e = 0; e < m.n_expert; ++e)
                if (!r.i32(lw.expert_gu_type[(size_t) e]) || !r.i32(lw.expert_up_type[(size_t) e]) ||
                    !r.i32(lw.expert_d_type[(size_t) e]))
                    return false;
        }
        m.layers.push_back(std::move(lw));
    }
    return r.done();
}

}  // namespace basalt::remote
