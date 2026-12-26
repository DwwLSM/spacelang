// Standalone C++20 MinHash + LSH Near-Duplicate Index for SpaceLang training/.
//
// Zero Python.h / pybind11 dependencies — loaded via ctypes from training/_near_dedup_loader.py.
// Keeps the shipped `spacelang` runtime wheel clean while accelerating 50k-500k+ dataset dedup.
//
// Memory & Performance Design:
//   - Single-pass UTF-8 tokenizer + 32-bit FNV-1a + Murmur3 fmix32 n-gram shingling (zero string allocs).
//   - SIMD-friendly MinHash loop order (streams sorted shingles once; sig[0..num_hashes-1] stays in registers).
//   - Flat CSR shingle arena (single contiguous uint32_t vector + doc_offsets_).
//   - Flat intrusive LSH bucket lists (zero per-bucket heap allocations, capped to prevent boilerplate hubs).
//   - Zero-alloc candidate dedup via monotonic visited_epoch_ array + length-ratio & early-exit Jaccard scan.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define ND_EXPORT extern "C" __declspec(dllexport)
#else
#define ND_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr uint32_t kAbiVersion = 1u;
constexpr uint32_t kFnvOffset = 0x811C9DC5u;
constexpr uint32_t kFnvPrime = 0x01000193u;
constexpr uint32_t kNullNode = std::numeric_limits<uint32_t>::max();

inline bool is_ascii_ws(uint8_t b) noexcept {
    return b == 0x20u || (b >= 0x09u && b <= 0x0Du);
}

inline bool is_ascii_alpha(uint8_t b) noexcept {
    return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
}

inline bool is_ascii_digit(uint8_t b) noexcept {
    return b >= '0' && b <= '9';
}

inline bool is_ascii_ident_cont(uint8_t b) noexcept {
    return is_ascii_alpha(b) || is_ascii_digit(b) || b == '_';
}

inline uint8_t to_ascii_lower(uint8_t b) noexcept {
    return (b >= 'A' && b <= 'Z') ? static_cast<uint8_t>(b + ('a' - 'A')) : b;
}

inline uint32_t fmix32(uint32_t h) noexcept {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

inline uint32_t combine_ngram(const uint32_t* tok, size_t count) noexcept {
    uint32_t h = kFnvOffset;
    for (size_t k = 0; k < count; ++k) {
        const uint32_t v = tok[k];
        h ^= v + 0x9E3779B9u + (h << 6) + (h >> 2);
    }
    return fmix32(h);
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct BucketHead {
    uint32_t head = kNullNode;
    uint32_t count = 0;
};

struct BucketNode {
    uint32_t doc_id;
    uint32_t next;
};

class NearDedupEngine {
public:
    NearDedupEngine(
        double threshold,
        uint32_t ngram,
        uint32_t num_hashes,
        uint32_t bands,
        uint32_t max_bucket_size
    )
        : threshold_(threshold),
          ngram_(ngram == 0 ? 5u : ngram),
          num_hashes_(num_hashes == 0 ? 64u : num_hashes),
          bands_(bands == 0 ? 16u : bands),
          rows_per_band_(num_hashes_ / bands_),
          max_bucket_size_(max_bucket_size == 0 ? std::numeric_limits<uint32_t>::max() : max_bucket_size),
          coeffs_a_(num_hashes_),
          coeffs_b_(num_hashes_),
          sig_(num_hashes_),
          band_keys_(bands_),
          band_tables_(bands_) {
        for (uint32_t i = 0; i < num_hashes_; ++i) {
            const uint64_t iu = static_cast<uint64_t>(i);
            coeffs_a_[i] = static_cast<uint32_t>(((iu * 2654435761ULL + 1ULL) | 1ULL) & 0xFFFFFFFFULL);
            coeffs_b_[i] = static_cast<uint32_t>((iu * 2246822519ULL + 3266489917ULL) & 0xFFFFFFFFULL);
        }
        doc_offsets_.push_back(0u);
        tok_hashes_.reserve(2048);
        shingles_.reserve(2048);
    }

    uint64_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return static_cast<uint64_t>(doc_offsets_.size() - 1);
    }

    bool is_duplicate(const uint8_t* data, size_t len) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!build_shingles(data, len)) {
            return false;
        }
        compute_signature_and_bands();
        return has_matching_candidate();
    }

    bool add(const uint8_t* data, size_t len) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!build_shingles(data, len)) {
            return false;
        }
        compute_signature_and_bands();
        if (has_matching_candidate()) {
            return false;
        }

        // Guard against 32-bit doc_id and BucketNode index overflow on extreme inputs.
        constexpr size_t kMaxIndex = static_cast<size_t>(kNullNode) - 1u;
        if (doc_offsets_.size() >= kMaxIndex) {
            return false;
        }
        if (bucket_nodes_.size() > kMaxIndex - static_cast<size_t>(bands_)) {
            return false;
        }
        const uint32_t doc_id = static_cast<uint32_t>(doc_offsets_.size() - 1);
        shingle_pool_.insert(shingle_pool_.end(), shingles_.begin(), shingles_.end());
        doc_offsets_.push_back(static_cast<uint64_t>(shingle_pool_.size()));
        visited_epoch_.push_back(0u);

        for (uint32_t b = 0; b < bands_; ++b) {
            BucketHead& bh = band_tables_[b][band_keys_[b]];
            if (bh.count < max_bucket_size_ && bucket_nodes_.size() < static_cast<size_t>(kNullNode)) {
                const uint32_t node_idx = static_cast<uint32_t>(bucket_nodes_.size());
                bucket_nodes_.push_back(BucketNode{doc_id, bh.head});
                bh.head = node_idx;
                ++bh.count;
            }
        }
        return true;
    }

private:
    bool build_shingles(const uint8_t* data, size_t len) {
        tok_hashes_.clear();
        shingles_.clear();
        if (data == nullptr || len == 0) {
            return false;
        }

        size_t i = 0;
        while (i < len) {
            const uint8_t b = data[i];
            if (is_ascii_ws(b)) {
                ++i;
                continue;
            }
            if (is_ascii_alpha(b) || b == '_') {
                uint32_t h = kFnvOffset;
                while (i < len && is_ascii_ident_cont(data[i])) {
                    h = (h ^ to_ascii_lower(data[i])) * kFnvPrime;
                    ++i;
                }
                tok_hashes_.push_back(h);
            } else if (is_ascii_digit(b)) {
                uint32_t h = kFnvOffset;
                while (i < len && is_ascii_digit(data[i])) {
                    h = (h ^ data[i]) * kFnvPrime;
                    ++i;
                }
                tok_hashes_.push_back(h);
            } else if (b >= 0x80u) {
                uint32_t h = (kFnvOffset ^ b) * kFnvPrime;
                ++i;
                while (i < len && (data[i] & 0xC0u) == 0x80u) {
                    h = (h ^ data[i]) * kFnvPrime;
                    ++i;
                }
                tok_hashes_.push_back(h);
            } else {
                const uint32_t h = (kFnvOffset ^ b) * kFnvPrime;
                tok_hashes_.push_back(h);
                ++i;
            }
        }

        const size_t ntok = tok_hashes_.size();
        if (ntok == 0) {
            return false;
        }
        if (ntok < ngram_) {
            shingles_.push_back(combine_ngram(tok_hashes_.data(), ntok));
            return true;
        }

        const size_t ngrams = ntok - ngram_ + 1;
        shingles_.resize(ngrams);
        const uint32_t* tptr = tok_hashes_.data();
        for (size_t idx = 0; idx < ngrams; ++idx) {
            shingles_[idx] = combine_ngram(tptr + idx, ngram_);
        }
        std::sort(shingles_.begin(), shingles_.end());
        shingles_.erase(std::unique(shingles_.begin(), shingles_.end()), shingles_.end());
        return !shingles_.empty();
    }

    void compute_signature_and_bands() noexcept {
        std::fill(sig_.begin(), sig_.end(), std::numeric_limits<uint32_t>::max());
        const uint32_t* a_ptr = coeffs_a_.data();
        const uint32_t* b_ptr = coeffs_b_.data();
        uint32_t* sig_ptr = sig_.data();
        const uint32_t nh = num_hashes_;

        // Stream shingles once; inner contiguous loop auto-vectorizes across nh hashes.
        for (const uint32_t s : shingles_) {
            for (uint32_t j = 0; j < nh; ++j) {
                const uint32_t v = a_ptr[j] * s + b_ptr[j];
                if (v < sig_ptr[j]) {
                    sig_ptr[j] = v;
                }
            }
        }

        for (uint32_t b = 0; b < bands_; ++b) {
            uint64_t key = 0ULL;
            const uint32_t base = b * rows_per_band_;
            for (uint32_t k = 0; k < rows_per_band_; ++k) {
                key = splitmix64(key ^ static_cast<uint64_t>(sig_ptr[base + k]));
            }
            band_keys_[b] = key;
        }
    }

    uint32_t next_epoch() noexcept {
        ++epoch_;
        if (epoch_ == 0u) {
            std::fill(visited_epoch_.begin(), visited_epoch_.end(), 0u);
            epoch_ = 1u;
        }
        return epoch_;
    }

    bool jaccard_meets_threshold(uint32_t doc_id) const noexcept {
        const size_t len_a = shingles_.size();
        const uint64_t start_b = doc_offsets_[doc_id];
        const uint64_t end_b = doc_offsets_[doc_id + 1];
        const size_t len_b = static_cast<size_t>(end_b - start_b);
        if (len_a == 0 || len_b == 0) {
            return false;
        }

        const size_t min_len = len_a < len_b ? len_a : len_b;
        const size_t max_len = len_a > len_b ? len_a : len_b;
        // Necessary condition: |A cap B| / |A cup B| <= min(|A|, |B|) / max(|A|, |B|).
        if (static_cast<double>(min_len) < threshold_ * static_cast<double>(max_len) - 1e-12) {
            return false;
        }

        const double total_len = static_cast<double>(len_a + len_b);
        const double raw_needed = (threshold_ * total_len) / (1.0 + threshold_);
        const size_t floor_needed = raw_needed > 0.0 ? static_cast<size_t>(std::floor(raw_needed)) : 0u;
        const size_t early_accept = floor_needed + 1u;

        const uint32_t* a = shingles_.data();
        const uint32_t* b = shingle_pool_.data() + start_b;
        size_t ia = 0;
        size_t ib = 0;
        size_t inter = 0;

        while (ia < len_a && ib < len_b) {
            const uint32_t va = a[ia];
            const uint32_t vb = b[ib];
            if (va == vb) {
                ++inter;
                ++ia;
                ++ib;
                if (inter >= early_accept) {
                    return true;
                }
            } else if (va < vb) {
                ++ia;
            } else {
                ++ib;
            }
            const size_t rem_a = len_a - ia;
            const size_t rem_b = len_b - ib;
            const size_t max_possible = inter + (rem_a < rem_b ? rem_a : rem_b);
            if (max_possible < floor_needed) {
                return false;
            }
        }

        const size_t union_len = len_a + len_b - inter;
        return union_len > 0 && (static_cast<double>(inter) / static_cast<double>(union_len)) >= threshold_;
    }

    bool has_matching_candidate() noexcept {
        if (doc_offsets_.size() <= 1) {
            return false;
        }
        const uint32_t ep = next_epoch();
        for (uint32_t b = 0; b < bands_; ++b) {
            const auto& tbl = band_tables_[b];
            auto it = tbl.find(band_keys_[b]);
            if (it == tbl.end()) {
                continue;
            }
            uint32_t node_idx = it->second.head;
            while (node_idx != kNullNode) {
                const BucketNode& node = bucket_nodes_[node_idx];
                const uint32_t doc_id = node.doc_id;
                if (visited_epoch_[doc_id] != ep) {
                    visited_epoch_[doc_id] = ep;
                    if (jaccard_meets_threshold(doc_id)) {
                        return true;
                    }
                }
                node_idx = node.next;
            }
        }
        return false;
    }

    double threshold_;
    uint32_t ngram_;
    uint32_t num_hashes_;
    uint32_t bands_;
    uint32_t rows_per_band_;
    uint32_t max_bucket_size_;

    std::vector<uint32_t> coeffs_a_;
    std::vector<uint32_t> coeffs_b_;
    std::vector<uint32_t> sig_;
    std::vector<uint64_t> band_keys_;

    // Reusable per-query scratch buffers.
    std::vector<uint32_t> tok_hashes_;
    std::vector<uint32_t> shingles_;

    // Flat CSR shingle storage across all indexed documents.
    std::vector<uint32_t> shingle_pool_;
    std::vector<uint64_t> doc_offsets_;

    // Intrusive flat LSH buckets across all bands.
    std::vector<std::unordered_map<uint64_t, BucketHead>> band_tables_;
    std::vector<BucketNode> bucket_nodes_;

    // Zero-alloc per-query candidate deduplication.
    std::vector<uint32_t> visited_epoch_;
    uint32_t epoch_ = 0u;

    // Synchronizes shared scratch buffers and index mutations across concurrent callers.
    mutable std::mutex mu_;
};

}  // namespace

ND_EXPORT uint32_t nd_abi_version(void) {
    return kAbiVersion;
}

ND_EXPORT void* nd_create(
    double threshold,
    uint32_t ngram,
    uint32_t num_hashes,
    uint32_t bands,
    uint32_t max_bucket_size
) {
    try {
        if (!std::isfinite(threshold) || threshold <= 0.0 || threshold > 1.0) {
            return nullptr;
        }
        if (ngram == 0 || bands == 0 || num_hashes == 0 || (num_hashes % bands) != 0) {
            return nullptr;
        }
        return new NearDedupEngine(threshold, ngram, num_hashes, bands, max_bucket_size);
    } catch (...) {
        return nullptr;
    }
}

ND_EXPORT void nd_destroy(void* handle) {
    if (handle == nullptr) {
        return;
    }
    try {
        delete static_cast<NearDedupEngine*>(handle);
    } catch (...) {
    }
}

ND_EXPORT int32_t nd_is_duplicate(void* handle, const uint8_t* data, size_t len) {
    if (handle == nullptr) {
        return -1;
    }
    try {
        return static_cast<NearDedupEngine*>(handle)->is_duplicate(data, len) ? 1 : 0;
    } catch (...) {
        return -1;
    }
}

ND_EXPORT int32_t nd_add(void* handle, const uint8_t* data, size_t len) {
    if (handle == nullptr) {
        return -1;
    }
    try {
        return static_cast<NearDedupEngine*>(handle)->add(data, len) ? 1 : 0;
    } catch (...) {
        return -1;
    }
}

ND_EXPORT uint64_t nd_len(const void* handle) {
    if (handle == nullptr) {
        return 0ULL;
    }
    try {
        return static_cast<const NearDedupEngine*>(handle)->size();
    } catch (...) {
        return 0ULL;
    }
}
