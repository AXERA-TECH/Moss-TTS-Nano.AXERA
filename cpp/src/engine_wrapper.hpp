#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

#include "ax_engine_api.h"

class EngineWrapper {
public:
    EngineWrapper();
    ~EngineWrapper();

    int Init(const char* model_path, uint32_t npu_type = 0);
    int Release();

    int SetInput(int index, const void* data);
    int SetInputByName(const char* name, const void* data);
    int SetInputSlice(int index, std::size_t offset, const void* data, std::size_t size);
    int SetInputSliceByName(const char* name, std::size_t offset, const void* data, std::size_t size);
    int ZeroInput(int index);
    int ZeroInputByName(const char* name);
    int MoveInputSlice(int index, std::size_t dst_offset, std::size_t src_offset, std::size_t size);
    int RunSync();
    int GetOutput(int index, void* data);
    int GetOutputByName(const char* name, void* data);
    int GetOutputSlice(int index, std::size_t offset, void* data, std::size_t size);
    int CopyOutputSliceToInput(int output_index,
                               std::size_t output_offset,
                               int input_index,
                               std::size_t input_offset,
                               std::size_t size);
    int CopyOutputSliceToOtherInput(int output_index,
                                    std::size_t output_offset,
                                    EngineWrapper& target,
                                    int target_input_index,
                                    std::size_t target_input_offset,
                                    std::size_t size);

    int GetInputIndex(const char* name) const;
    int GetOutputIndex(const char* name) const;
    int GetInputSize(int index) const;
    int GetOutputSize(int index) const;
    int GetInputSizeByName(const char* name) const;
    int GetOutputSizeByName(const char* name) const;
    int GetInputCount() const { return input_num_; }
    int GetOutputCount() const { return output_num_; }
    const char* GetInputName(int index) const;
    const char* GetOutputName(int index) const;
    bool HasInit() const { return has_init_; }

private:
    bool has_init_ = false;
    int input_num_ = 0;
    int output_num_ = 0;
    AX_ENGINE_HANDLE handle_ = nullptr;
    AX_ENGINE_IO_INFO_T* io_info_ = nullptr;
    AX_ENGINE_IO_T io_{};
    std::unordered_map<std::string, int> input_name_to_idx_;
    std::unordered_map<std::string, int> output_name_to_idx_;
};
