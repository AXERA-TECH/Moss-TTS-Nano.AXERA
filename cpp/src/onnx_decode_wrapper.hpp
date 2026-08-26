#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace moss_tts {

struct OnnxDecodeStats {
    double total_sec = 0.0;
    double run_sec = 0.0;
    int calls = 0;
};

// CPU ONNX Runtime implementation of the [1, 1, 17] decode step.
// It owns the 24 KV inputs and updates them after every run.
class OnnxDecodeWrapper {
public:
    OnnxDecodeWrapper();
    ~OnnxDecodeWrapper();

    OnnxDecodeWrapper(const OnnxDecodeWrapper&) = delete;
    OnnxDecodeWrapper& operator=(const OnnxDecodeWrapper&) = delete;

    void Init(const std::string& model_path, int intra_op_threads = 0);
    void InitPastKv(const std::vector<std::vector<float>>& prefill_kv, int valid_length);
    void Run(const std::vector<int32_t>& next_row,
             int past_valid_length,
             std::vector<float>& global_hidden);

    const OnnxDecodeStats& stats() const { return stats_; }
    void ResetStats();
    bool dynamic_kv() const;
    int kv_capacity() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    OnnxDecodeStats stats_;
};

}  // namespace moss_tts
