#include "onnx_decode_wrapper.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "onnxruntime_cxx_api.h"

namespace moss_tts {
namespace {

constexpr int kGlobalLayers = 12;
constexpr int kGlobalHeads = 12;
constexpr int kHeadDim = 64;
constexpr int kHiddenSize = 768;
constexpr int kRowWidth = 17;
constexpr int kKvTensorCount = kGlobalLayers * 2;
constexpr std::size_t kKvRowElems = kGlobalHeads * kHeadDim;

using Clock = std::chrono::steady_clock;

double now_sec() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

std::vector<std::string> make_input_names() {
    std::vector<std::string> names{"input_ids", "past_valid_lengths"};
    for (int layer = 0; layer < kGlobalLayers; ++layer) {
        names.push_back("past_key_" + std::to_string(layer));
        names.push_back("past_value_" + std::to_string(layer));
    }
    return names;
}

std::vector<std::string> make_output_names() {
    std::vector<std::string> names{"global_hidden"};
    for (int layer = 0; layer < kGlobalLayers; ++layer) {
        names.push_back("present_key_" + std::to_string(layer));
        names.push_back("present_value_" + std::to_string(layer));
    }
    return names;
}

}  // namespace

struct OnnxDecodeWrapper::Impl {
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    Ort::SessionOptions options;
    Ort::MemoryInfo memory_info{nullptr};
    std::vector<std::string> input_names_owned;
    std::vector<std::string> output_names_owned;
    std::vector<const char*> input_names;
    std::vector<const char*> output_names;
    std::vector<std::vector<float>> past_kv;
    bool dynamic_kv = false;
    bool new_kv_only = false;
    int static_kv_seq = 0;
    std::unique_ptr<Ort::IoBinding> binding;
    std::array<int32_t, kRowWidth> bound_input_ids{};
    int32_t bound_past_length = 0;
    std::vector<float> bound_hidden;
    std::vector<std::vector<float>> bound_new_kv;
    std::vector<Ort::Value> bound_inputs;
    std::vector<Ort::Value> bound_outputs;
};

OnnxDecodeWrapper::OnnxDecodeWrapper() = default;
OnnxDecodeWrapper::~OnnxDecodeWrapper() = default;

void OnnxDecodeWrapper::Init(const std::string& model_path, int intra_op_threads) {
    impl_.reset(new Impl());
    impl_->env.reset(new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "moss_tts_decode"));
    if (intra_op_threads > 0) {
        impl_->options.SetIntraOpNumThreads(intra_op_threads);
    }
    impl_->options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    impl_->session.reset(new Ort::Session(*impl_->env, model_path.c_str(), impl_->options));
    if (impl_->session->GetInputCount() != 26 || impl_->session->GetOutputCount() != 25) {
        throw std::runtime_error("unexpected ONNX decode I/O count");
    }
    const std::vector<int64_t> first_kv_input_shape =
        impl_->session->GetInputTypeInfo(2).GetTensorTypeAndShapeInfo().GetShape();
    impl_->dynamic_kv = first_kv_input_shape.size() == 4 && first_kv_input_shape[1] < 0;
    if (!impl_->dynamic_kv) {
        if (first_kv_input_shape.size() != 4 || first_kv_input_shape[0] != 1 ||
            first_kv_input_shape[1] <= 0 || first_kv_input_shape[2] != kGlobalHeads ||
            first_kv_input_shape[3] != kHeadDim) {
            throw std::runtime_error("unexpected static ONNX decode KV input shape");
        }
        impl_->static_kv_seq = static_cast<int>(first_kv_input_shape[1]);
        const std::size_t first_kv_output_elems =
            impl_->session->GetOutputTypeInfo(1).GetTensorTypeAndShapeInfo().GetElementCount();
        if (first_kv_output_elems == kKvRowElems) {
            impl_->new_kv_only = true;
            impl_->binding.reset(new Ort::IoBinding(*impl_->session));
        } else if (first_kv_output_elems !=
                   (static_cast<std::size_t>(impl_->static_kv_seq) + 1) * kKvRowElems) {
            throw std::runtime_error("unexpected ONNX decode KV output shape");
        }
    }
    impl_->memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    impl_->input_names_owned = make_input_names();
    impl_->output_names_owned = make_output_names();
    for (const std::string& name : impl_->input_names_owned) {
        impl_->input_names.push_back(name.c_str());
    }
    for (const std::string& name : impl_->output_names_owned) {
        impl_->output_names.push_back(name.c_str());
    }
    std::printf(
        "loaded %s [onnxruntime CPU] kv_cache=%s kv_capacity=%d "
        "kv_output=%s io_binding=%s\n",
        model_path.c_str(), impl_->dynamic_kv ? "dynamic" : "static",
        impl_->static_kv_seq,
        impl_->new_kv_only ? "new-row" : "full-cache",
        impl_->new_kv_only ? "enabled" : "disabled");
}

void OnnxDecodeWrapper::InitPastKv(
        const std::vector<std::vector<float>>& prefill_kv, int valid_length) {
    if (!impl_ || !impl_->session) throw std::runtime_error("ONNX decode is not initialized");
    if (prefill_kv.size() != kKvTensorCount) {
        throw std::runtime_error("unexpected prefill KV tensor count");
    }
    impl_->past_kv = prefill_kv;
    const std::size_t expected_elems = static_cast<std::size_t>(
        impl_->dynamic_kv ? valid_length : impl_->static_kv_seq) * kKvRowElems;
    for (const std::vector<float>& kv : impl_->past_kv) {
        if (kv.size() != expected_elems) {
            throw std::runtime_error("unexpected prefill KV tensor size");
        }
    }
    if (impl_->dynamic_kv || !impl_->new_kv_only) return;

    const std::array<int64_t, 3> ids_shape{1, 1, kRowWidth};
    const std::array<int64_t, 1> length_shape{1};
    const std::array<int64_t, 4> kv_shape{
        1, impl_->static_kv_seq, kGlobalHeads, kHeadDim};
    const std::array<int64_t, 3> hidden_shape{1, 1, kHiddenSize};
    const std::array<int64_t, 4> new_kv_shape{1, 1, kGlobalHeads, kHeadDim};
    impl_->bound_hidden.assign(kHiddenSize, 0.0f);
    impl_->bound_new_kv.assign(
        kKvTensorCount, std::vector<float>(kKvRowElems, 0.0f));
    impl_->bound_inputs.clear();
    impl_->bound_outputs.clear();
    impl_->bound_inputs.reserve(26);
    impl_->bound_outputs.reserve(25);
    impl_->binding->ClearBoundInputs();
    impl_->binding->ClearBoundOutputs();

    impl_->bound_inputs.emplace_back(Ort::Value::CreateTensor<int32_t>(
        impl_->memory_info, impl_->bound_input_ids.data(), impl_->bound_input_ids.size(),
        ids_shape.data(), ids_shape.size()));
    impl_->bound_inputs.emplace_back(Ort::Value::CreateTensor<int32_t>(
        impl_->memory_info, &impl_->bound_past_length, 1,
        length_shape.data(), length_shape.size()));
    for (std::vector<float>& kv : impl_->past_kv) {
        impl_->bound_inputs.emplace_back(Ort::Value::CreateTensor<float>(
            impl_->memory_info, kv.data(), kv.size(), kv_shape.data(), kv_shape.size()));
    }
    for (std::size_t i = 0; i < impl_->bound_inputs.size(); ++i) {
        impl_->binding->BindInput(impl_->input_names[i], impl_->bound_inputs[i]);
    }

    impl_->bound_outputs.emplace_back(Ort::Value::CreateTensor<float>(
        impl_->memory_info, impl_->bound_hidden.data(), impl_->bound_hidden.size(),
        hidden_shape.data(), hidden_shape.size()));
    impl_->binding->BindOutput(impl_->output_names[0], impl_->bound_outputs.back());
    for (int i = 0; i < kKvTensorCount; ++i) {
        impl_->bound_outputs.emplace_back(Ort::Value::CreateTensor<float>(
            impl_->memory_info, impl_->bound_new_kv[i].data(), impl_->bound_new_kv[i].size(),
            new_kv_shape.data(), new_kv_shape.size()));
        impl_->binding->BindOutput(
            impl_->output_names[static_cast<std::size_t>(i) + 1],
            impl_->bound_outputs.back());
    }
}

void OnnxDecodeWrapper::Run(const std::vector<int32_t>& next_row,
                            int past_valid_length,
                            std::vector<float>& global_hidden) {
    if (!impl_ || !impl_->session) throw std::runtime_error("ONNX decode is not initialized");
    if (next_row.size() != kRowWidth) throw std::runtime_error("unexpected decode input row size");
    if (impl_->past_kv.size() != kKvTensorCount) throw std::runtime_error("ONNX decode KV is not initialized");
    const std::size_t current_kv_seq = impl_->dynamic_kv
        ? impl_->past_kv[0].size() / kKvRowElems
        : static_cast<std::size_t>(impl_->static_kv_seq);
    if (past_valid_length <= 0 ||
        past_valid_length > static_cast<int>(current_kv_seq)) {
        throw std::runtime_error("unexpected decode past_valid_length");
    }

    const double total_t0 = now_sec();
    if (impl_->new_kv_only) {
        std::copy(next_row.begin(), next_row.end(), impl_->bound_input_ids.begin());
        impl_->bound_past_length = past_valid_length;
        const double run_t0 = now_sec();
        impl_->session->Run(Ort::RunOptions{nullptr}, *impl_->binding);
        stats_.run_sec += now_sec() - run_t0;
        global_hidden.assign(impl_->bound_hidden.begin(), impl_->bound_hidden.end());

        const int new_pos = past_valid_length;
        const int dst_pos = std::min(new_pos, impl_->static_kv_seq - 1);
        for (int i = 0; i < kKvTensorCount; ++i) {
            std::vector<float>& past = impl_->past_kv[i];
            if (new_pos >= impl_->static_kv_seq) {
                std::memmove(past.data(), past.data() + kKvRowElems,
                             (impl_->static_kv_seq - 1) * kKvRowElems * sizeof(float));
            }
            std::memcpy(
                past.data() + static_cast<std::size_t>(dst_pos) * kKvRowElems,
                impl_->bound_new_kv[i].data(), kKvRowElems * sizeof(float));
        }
        stats_.total_sec += now_sec() - total_t0;
        stats_.calls += 1;
        return;
    }

    const std::array<int64_t, 3> ids_shape{1, 1, kRowWidth};
    const std::array<int64_t, 1> length_shape{1};
    const std::array<int64_t, 4> kv_shape{
        1, static_cast<int64_t>(current_kv_seq), kGlobalHeads, kHeadDim};
    int32_t past_lengths[1] = {past_valid_length};
    std::vector<Ort::Value> inputs;
    inputs.reserve(26);
    inputs.emplace_back(Ort::Value::CreateTensor<int32_t>(
        impl_->memory_info, const_cast<int32_t*>(next_row.data()), next_row.size(),
        ids_shape.data(), ids_shape.size()));
    inputs.emplace_back(Ort::Value::CreateTensor<int32_t>(
        impl_->memory_info, past_lengths, 1, length_shape.data(), length_shape.size()));
    for (std::vector<float>& kv : impl_->past_kv) {
        inputs.emplace_back(Ort::Value::CreateTensor<float>(
            impl_->memory_info, kv.data(), kv.size(), kv_shape.data(), kv_shape.size()));
    }

    const double run_t0 = now_sec();
    std::vector<Ort::Value> outputs = impl_->session->Run(
        Ort::RunOptions{nullptr}, impl_->input_names.data(), inputs.data(), inputs.size(),
        impl_->output_names.data(), impl_->output_names.size());
    stats_.run_sec += now_sec() - run_t0;
    if (outputs.size() != 25) throw std::runtime_error("unexpected ONNX decode output count");

    const float* hidden = outputs[0].GetTensorData<float>();
    global_hidden.assign(hidden, hidden + kHiddenSize);

    if (impl_->dynamic_kv) {
        const std::size_t expected_output_elems = (current_kv_seq + 1) * kKvRowElems;
        for (int i = 0; i < kKvTensorCount; ++i) {
            const Ort::Value& output = outputs[static_cast<std::size_t>(i) + 1];
            const std::size_t output_elems =
                output.GetTensorTypeAndShapeInfo().GetElementCount();
            if (output_elems != expected_output_elems) {
                throw std::runtime_error("unexpected dynamic ONNX KV output size");
            }
            const float* data = output.GetTensorData<float>();
            impl_->past_kv[i].assign(data, data + output_elems);
        }
        stats_.total_sec += now_sec() - total_t0;
        stats_.calls += 1;
        return;
    }

    const int new_pos = past_valid_length;
    const int dst_pos = std::min(new_pos, impl_->static_kv_seq - 1);
    for (int i = 0; i < kKvTensorCount; ++i) {
        const float* output_kv = outputs[i + 1].GetTensorData<float>();
        const std::size_t output_elems =
            outputs[i + 1].GetTensorTypeAndShapeInfo().GetElementCount();
        const float* new_kv_row = nullptr;
        if (output_elems == kKvRowElems) {
            new_kv_row = output_kv;
        } else if (output_elems ==
                   (static_cast<std::size_t>(impl_->static_kv_seq) + 1) * kKvRowElems) {
            new_kv_row = output_kv +
                static_cast<std::size_t>(impl_->static_kv_seq) * kKvRowElems;
        } else {
            throw std::runtime_error("unexpected ONNX decode KV output size");
        }
        std::vector<float>& past = impl_->past_kv[i];
        if (new_pos >= impl_->static_kv_seq) {
            std::memmove(past.data(), past.data() + kKvRowElems,
                         (impl_->static_kv_seq - 1) * kKvRowElems * sizeof(float));
        }
        std::memcpy(past.data() + static_cast<std::size_t>(dst_pos) * kKvRowElems,
                    new_kv_row,
                    kKvRowElems * sizeof(float));
    }
    stats_.total_sec += now_sec() - total_t0;
    stats_.calls += 1;
}

bool OnnxDecodeWrapper::dynamic_kv() const {
    return impl_ && impl_->dynamic_kv;
}

void OnnxDecodeWrapper::ResetStats() {
    stats_ = OnnxDecodeStats{};
}

int OnnxDecodeWrapper::kv_capacity() const {
    if (!impl_ || impl_->dynamic_kv) return 0;
    return impl_->static_kv_seq;
}

}  // namespace moss_tts
