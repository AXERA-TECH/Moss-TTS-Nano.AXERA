#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "ax_engine_type.h"
#include "ax_sys_api.h"

#define MOSS_IO_CMM_ALIGN_SIZE 128

namespace moss {

enum IoBufferStrategy {
    IO_BUFFER_DEFAULT = 0,
    IO_BUFFER_CACHED = 1,
};

static inline int alloc_engine_buffer(const std::string& tag,
                                      const AX_ENGINE_IOMETA_T* meta,
                                      AX_ENGINE_IO_BUFFER_T* buf,
                                      IoBufferStrategy strategy = IO_BUFFER_DEFAULT) {
    std::memset(buf, 0, sizeof(AX_ENGINE_IO_BUFFER_T));
    buf->nSize = meta->nSize;
    AX_S32 ret = 0;
    if (strategy == IO_BUFFER_CACHED) {
        ret = AX_SYS_MemAllocCached((AX_U64*)&buf->phyAddr, &buf->pVirAddr,
                                    buf->nSize, MOSS_IO_CMM_ALIGN_SIZE,
                                    (const AX_S8*)tag.c_str());
    } else {
        ret = AX_SYS_MemAlloc((AX_U64*)&buf->phyAddr, &buf->pVirAddr,
                              buf->nSize, MOSS_IO_CMM_ALIGN_SIZE,
                              (const AX_S8*)tag.c_str());
    }
    return ret;
}

static inline void free_engine_buffer(AX_ENGINE_IO_BUFFER_T* buf) {
    if (!buf || !buf->pVirAddr) return;
    if (buf->phyAddr != 0) {
        AX_SYS_MemFree(buf->phyAddr, buf->pVirAddr);
    } else {
        delete[] reinterpret_cast<uint8_t*>(buf->pVirAddr);
    }
    buf->phyAddr = 0;
    buf->pVirAddr = nullptr;
    buf->nSize = 0;
}

static inline void free_io(AX_ENGINE_IO_T& io) {
    if (io.pInputs) {
        for (AX_U32 i = 0; i < io.nInputSize; ++i) free_engine_buffer(&io.pInputs[i]);
        delete[] io.pInputs;
    }
    if (io.pOutputs) {
        for (AX_U32 i = 0; i < io.nOutputSize; ++i) free_engine_buffer(&io.pOutputs[i]);
        delete[] io.pOutputs;
    }
    std::memset(&io, 0, sizeof(io));
}

static inline int prepare_io(const std::string& tag,
                             const AX_ENGINE_IO_INFO_T* info,
                             AX_ENGINE_IO_T& io,
                             IoBufferStrategy strategy = IO_BUFFER_DEFAULT) {
    std::memset(&io, 0, sizeof(io));
    io.nInputSize = info->nInputSize;
    io.nOutputSize = info->nOutputSize;
    io.pInputs = new AX_ENGINE_IO_BUFFER_T[io.nInputSize];
    io.pOutputs = new AX_ENGINE_IO_BUFFER_T[io.nOutputSize];
    std::memset(io.pInputs, 0, sizeof(AX_ENGINE_IO_BUFFER_T) * io.nInputSize);
    std::memset(io.pOutputs, 0, sizeof(AX_ENGINE_IO_BUFFER_T) * io.nOutputSize);

    for (AX_U32 i = 0; i < io.nInputSize; ++i) {
        std::string name = tag + "_input_" + std::to_string(i);
        int ret = alloc_engine_buffer(name, &info->pInputs[i], &io.pInputs[i], strategy);
        if (ret != 0) {
            free_io(io);
            return ret;
        }
    }
    for (AX_U32 i = 0; i < io.nOutputSize; ++i) {
        std::string name = tag + "_output_" + std::to_string(i);
        int ret = alloc_engine_buffer(name, &info->pOutputs[i], &io.pOutputs[i], strategy);
        if (ret != 0) {
            free_io(io);
            return ret;
        }
    }
    return 0;
}

static inline bool read_file(const char* path, AX_VOID** vir, AX_U64& phy, AX_U32& size) {
    std::ifstream fs(path, std::ios::binary);
    if (!fs.is_open()) return false;
    fs.seekg(0, std::ios::end);
    size = static_cast<AX_U32>(fs.tellg());
    fs.seekg(0, std::ios::beg);
    if (AX_SYS_MemAlloc(&phy, vir, size, MOSS_IO_CMM_ALIGN_SIZE, (AX_S8*)"MOSS-MODEL") != 0) {
        return false;
    }
    fs.read(reinterpret_cast<char*>(*vir), size);
    return true;
}

static inline int copy_to_input(const void* src, int index, AX_ENGINE_IO_T& io) {
    if (!src || index < 0 || static_cast<AX_U32>(index) >= io.nInputSize) return -1;
    std::memcpy(io.pInputs[index].pVirAddr, src, io.pInputs[index].nSize);
    return 0;
}

static inline int copy_from_output(void* dst, int index, AX_ENGINE_IO_T& io) {
    if (!dst || index < 0 || static_cast<AX_U32>(index) >= io.nOutputSize) return -1;
    std::memcpy(dst, io.pOutputs[index].pVirAddr, io.pOutputs[index].nSize);
    return 0;
}

}  // namespace moss
