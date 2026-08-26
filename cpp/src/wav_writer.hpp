#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cerrno>
#include <sys/stat.h>
#include <sys/types.h>

static inline void write_le16(std::ofstream& os, uint16_t v) {
    char b[2] = {static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff)};
    os.write(b, 2);
}

static inline void write_le32(std::ofstream& os, uint32_t v) {
    char b[4] = {
        static_cast<char>(v & 0xff),
        static_cast<char>((v >> 8) & 0xff),
        static_cast<char>((v >> 16) & 0xff),
        static_cast<char>((v >> 24) & 0xff),
    };
    os.write(b, 4);
}

static inline bool write_wav_f32_as_pcm16(const std::string& path,
                                          const std::vector<float>& interleaved,
                                          int sample_rate,
                                          int channels) {
    const std::size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) {
        std::string dir = path.substr(0, slash);
        std::string cur;
        if (!dir.empty() && dir[0] == '/') cur = "/";
        std::stringstream ss(dir);
        std::string item;
        while (std::getline(ss, item, '/')) {
            if (item.empty()) continue;
            if (!cur.empty() && cur.back() != '/') cur += "/";
            cur += item;
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
    }
    std::ofstream os(path, std::ios::binary);
    if (!os.is_open()) return false;
    const uint32_t data_bytes = static_cast<uint32_t>(interleaved.size() * sizeof(int16_t));
    const uint32_t riff_size = 36 + data_bytes;
    os.write("RIFF", 4);
    write_le32(os, riff_size);
    os.write("WAVE", 4);
    os.write("fmt ", 4);
    write_le32(os, 16);
    write_le16(os, 1);
    write_le16(os, static_cast<uint16_t>(channels));
    write_le32(os, static_cast<uint32_t>(sample_rate));
    write_le32(os, static_cast<uint32_t>(sample_rate * channels * 2));
    write_le16(os, static_cast<uint16_t>(channels * 2));
    write_le16(os, 16);
    os.write("data", 4);
    write_le32(os, data_bytes);
    for (float x : interleaved) {
        float y = std::max(-1.0f, std::min(1.0f, x));
        int16_t s = static_cast<int16_t>(y >= 0 ? y * 32767.0f + 0.5f : y * 32767.0f - 0.5f);
        write_le16(os, static_cast<uint16_t>(s));
    }
    return true;
}
