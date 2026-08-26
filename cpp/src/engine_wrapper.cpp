#include "engine_wrapper.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

#include "utils/io.hpp"

EngineWrapper::EngineWrapper() = default;

EngineWrapper::~EngineWrapper() {
    Release();
}

int EngineWrapper::Init(const char* model_path, uint32_t npu_type) {
    (void)npu_type;
    AX_BOOL load_model_use_cmm = AX_TRUE;
    AX_CHAR* model_vir = nullptr;
    AX_U64 model_phy = 0;
    AX_U32 model_size = 0;

    if (load_model_use_cmm) {
        if (!moss::read_file(model_path, reinterpret_cast<AX_VOID**>(&model_vir), model_phy, model_size)) {
            std::fprintf(stderr, "read model failed: %s\n", model_path);
            return -1;
        }
    }

    AX_ENGINE_HANDLE handle = nullptr;
    AX_S32 ret = AX_ENGINE_CreateHandle(&handle, model_vir, model_size);
    if (model_phy != 0) {
        AX_SYS_MemFree(model_phy, &model_vir);
    }
    if (ret != 0 || !handle) {
        std::fprintf(stderr, "AX_ENGINE_CreateHandle failed: %s ret=0x%x\n", model_path, ret);
        return -1;
    }

    ret = AX_ENGINE_CreateContext(handle);
    if (ret != 0) {
        std::fprintf(stderr, "AX_ENGINE_CreateContext failed: %s ret=0x%x\n", model_path, ret);
        AX_ENGINE_DestroyHandle(handle);
        return -1;
    }

    ret = AX_ENGINE_GetIOInfo(handle, &io_info_);
    if (ret != 0 || !io_info_) {
        std::fprintf(stderr, "AX_ENGINE_GetIOInfo failed: %s ret=0x%x\n", model_path, ret);
        AX_ENGINE_DestroyHandle(handle);
        return -1;
    }

    input_num_ = static_cast<int>(io_info_->nInputSize);
    output_num_ = static_cast<int>(io_info_->nOutputSize);
    input_name_to_idx_.clear();
    output_name_to_idx_.clear();
    for (int i = 0; i < input_num_; ++i) {
        input_name_to_idx_[std::string(io_info_->pInputs[i].pName)] = i;
    }
    for (int i = 0; i < output_num_; ++i) {
        output_name_to_idx_[std::string(io_info_->pOutputs[i].pName)] = i;
    }

    ret = moss::prepare_io("moss", io_info_, io_, moss::IO_BUFFER_DEFAULT);
    if (ret != 0) {
        std::fprintf(stderr, "prepare io failed: %s ret=0x%x\n", model_path, ret);
        AX_ENGINE_DestroyHandle(handle);
        return -1;
    }

    handle_ = handle;
    has_init_ = true;
    std::printf("loaded %s inputs=%d outputs=%d\n", model_path, input_num_, output_num_);
    for (int i = 0; i < input_num_; ++i) {
        std::printf("  input[%d] %s size=%d\n", i, GetInputName(i), GetInputSize(i));
    }
    for (int i = 0; i < output_num_; ++i) {
        std::printf("  output[%d] %s size=%d\n", i, GetOutputName(i), GetOutputSize(i));
    }
    return 0;
}

int EngineWrapper::Release() {
    if (handle_) {
        moss::free_io(io_);
        AX_ENGINE_DestroyHandle(handle_);
        handle_ = nullptr;
    }
    has_init_ = false;
    input_num_ = 0;
    output_num_ = 0;
    input_name_to_idx_.clear();
    output_name_to_idx_.clear();
    return 0;
}

int EngineWrapper::SetInput(int index, const void* data) {
    if (!has_init_) return -1;
    return moss::copy_to_input(data, index, io_);
}

int EngineWrapper::SetInputByName(const char* name, const void* data) {
    int idx = GetInputIndex(name);
    if (idx < 0) {
        std::fprintf(stderr, "input not found: %s\n", name);
        return -1;
    }
    return SetInput(idx, data);
}

int EngineWrapper::SetInputSlice(int index,
                                 std::size_t offset,
                                 const void* data,
                                 std::size_t size) {
    if (!has_init_ || !data || index < 0 || index >= input_num_) return -1;
    AX_ENGINE_IO_BUFFER_T& input = io_.pInputs[index];
    if (offset > input.nSize || size > input.nSize - offset) return -1;
    auto* dst = reinterpret_cast<std::uint8_t*>(input.pVirAddr) + offset;
    std::memcpy(dst, data, size);
    return 0;
}

int EngineWrapper::SetInputSliceByName(const char* name,
                                       std::size_t offset,
                                       const void* data,
                                       std::size_t size) {
    const int idx = GetInputIndex(name);
    return idx < 0 ? -1 : SetInputSlice(idx, offset, data, size);
}

int EngineWrapper::ZeroInput(int index) {
    if (!has_init_ || index < 0 || index >= input_num_) return -1;
    AX_ENGINE_IO_BUFFER_T& input = io_.pInputs[index];
    std::memset(input.pVirAddr, 0, input.nSize);
    return 0;
}

int EngineWrapper::ZeroInputByName(const char* name) {
    const int idx = GetInputIndex(name);
    return idx < 0 ? -1 : ZeroInput(idx);
}

int EngineWrapper::MoveInputSlice(int index,
                                  std::size_t dst_offset,
                                  std::size_t src_offset,
                                  std::size_t size) {
    if (!has_init_ || index < 0 || index >= input_num_) return -1;
    AX_ENGINE_IO_BUFFER_T& input = io_.pInputs[index];
    if (dst_offset > input.nSize || size > input.nSize - dst_offset) return -1;
    if (src_offset > input.nSize || size > input.nSize - src_offset) return -1;
    auto* base = reinterpret_cast<std::uint8_t*>(input.pVirAddr);
    std::memmove(base + dst_offset, base + src_offset, size);
    return 0;
}

int EngineWrapper::RunSync() {
    if (!has_init_) return -1;
    AX_S32 ret = AX_ENGINE_RunSync(handle_, &io_);
    if (ret != 0) {
        std::fprintf(stderr, "AX_ENGINE_RunSync failed ret=0x%x\n", ret);
    }
    return ret;
}

int EngineWrapper::GetOutput(int index, void* data) {
    if (!has_init_) return -1;
    return moss::copy_from_output(data, index, io_);
}

int EngineWrapper::GetOutputByName(const char* name, void* data) {
    int idx = GetOutputIndex(name);
    if (idx < 0) {
        std::fprintf(stderr, "output not found: %s\n", name);
        return -1;
    }
    return GetOutput(idx, data);
}

int EngineWrapper::GetOutputSlice(int index,
                                  std::size_t offset,
                                  void* data,
                                  std::size_t size) {
    if (!has_init_ || !data || index < 0 || index >= output_num_) return -1;
    AX_ENGINE_IO_BUFFER_T& output = io_.pOutputs[index];
    if (offset > output.nSize || size > output.nSize - offset) return -1;
    const auto* src = reinterpret_cast<const std::uint8_t*>(output.pVirAddr) + offset;
    std::memcpy(data, src, size);
    return 0;
}

int EngineWrapper::CopyOutputSliceToInput(int output_index,
                                          std::size_t output_offset,
                                          int input_index,
                                          std::size_t input_offset,
                                          std::size_t size) {
    if (!has_init_ || output_index < 0 || output_index >= output_num_) return -1;
    if (input_index < 0 || input_index >= input_num_) return -1;
    AX_ENGINE_IO_BUFFER_T& output = io_.pOutputs[output_index];
    AX_ENGINE_IO_BUFFER_T& input = io_.pInputs[input_index];
    if (output_offset > output.nSize || size > output.nSize - output_offset) return -1;
    if (input_offset > input.nSize || size > input.nSize - input_offset) return -1;
    const auto* src = reinterpret_cast<const std::uint8_t*>(output.pVirAddr) + output_offset;
    auto* dst = reinterpret_cast<std::uint8_t*>(input.pVirAddr) + input_offset;
    std::memcpy(dst, src, size);
    return 0;
}

int EngineWrapper::CopyOutputSliceToOtherInput(int output_index,
                                                std::size_t output_offset,
                                                EngineWrapper& target,
                                                int target_input_index,
                                                std::size_t target_input_offset,
                                                std::size_t size) {
    if (!has_init_ || output_index < 0 || output_index >= output_num_) return -1;
    AX_ENGINE_IO_BUFFER_T& output = io_.pOutputs[output_index];
    if (output_offset > output.nSize || size > output.nSize - output_offset) return -1;
    const auto* src = reinterpret_cast<const std::uint8_t*>(output.pVirAddr) + output_offset;
    return target.SetInputSlice(target_input_index, target_input_offset, src, size);
}

int EngineWrapper::GetInputIndex(const char* name) const {
    auto it = input_name_to_idx_.find(std::string(name));
    return it == input_name_to_idx_.end() ? -1 : it->second;
}

int EngineWrapper::GetOutputIndex(const char* name) const {
    auto it = output_name_to_idx_.find(std::string(name));
    return it == output_name_to_idx_.end() ? -1 : it->second;
}

int EngineWrapper::GetInputSize(int index) const {
    if (!has_init_ || index < 0 || index >= input_num_) return -1;
    return static_cast<int>(io_.pInputs[index].nSize);
}

int EngineWrapper::GetOutputSize(int index) const {
    if (!has_init_ || index < 0 || index >= output_num_) return -1;
    return static_cast<int>(io_.pOutputs[index].nSize);
}

int EngineWrapper::GetInputSizeByName(const char* name) const {
    int idx = GetInputIndex(name);
    return idx < 0 ? -1 : GetInputSize(idx);
}

int EngineWrapper::GetOutputSizeByName(const char* name) const {
    int idx = GetOutputIndex(name);
    return idx < 0 ? -1 : GetOutputSize(idx);
}

const char* EngineWrapper::GetInputName(int index) const {
    if (!has_init_ || index < 0 || index >= input_num_) return nullptr;
    return io_info_->pInputs[index].pName;
}

const char* EngineWrapper::GetOutputName(int index) const {
    if (!has_init_ || index < 0 || index >= output_num_) return nullptr;
    return io_info_->pOutputs[index].pName;
}
