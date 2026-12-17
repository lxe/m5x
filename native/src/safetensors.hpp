#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace m5x {

struct TensorInfo {
    int file_idx = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0;
    uint64_t nbytes = 0;
};

class SafetensorsRepo {
public:
    std::string model_dir;
    std::vector<std::string> shard_files;
    std::vector<int> shard_fds;
    std::unordered_map<std::string, TensorInfo> tensors;

    ~SafetensorsRepo() { close_fds(); }

    void close_fds() {
        for (int fd : shard_fds) {
            if (fd >= 0) ::close(fd);
        }
        shard_fds.clear();
    }

    bool load_index(const std::string& dir) {
        close_fds();
        tensors.clear();
        shard_files.clear();
        model_dir = dir;

        // Try consolidated.safetensors.index.json (Mistral 5), fallback to model.safetensors.index.json
        std::string idx_path = dir + "/consolidated.safetensors.index.json";
        FILE* fp = std::fopen(idx_path.c_str(), "rb");
        if (!fp) {
            idx_path = dir + "/model.safetensors.index.json";
            fp = std::fopen(idx_path.c_str(), "rb");
        }
        if (!fp) {
            std::fprintf(stderr, "[safetensors] Cannot open index json in %s\n", dir.c_str());
            return false;
        }
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::string content(size_t(sz), '\0');
        if (std::fread(content.data(), 1, size_t(sz), fp) != size_t(sz)) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        std::unordered_map<std::string, int> shard_to_idx;
        size_t pos = content.find("\"weight_map\"");
        if (pos == std::string::npos) return false;
        pos = content.find('{', pos);
        if (pos == std::string::npos) return false;
        size_t end = content.find('}', pos);
        if (end == std::string::npos) return false;

        size_t p = pos + 1;
        while (p < end) {
            size_t k1 = content.find('"', p);
            if (k1 == std::string::npos || k1 >= end) break;
            size_t k2 = content.find('"', k1 + 1);
            size_t v1 = content.find('"', k2 + 1);
            size_t v2 = content.find('"', v1 + 1);
            if (v2 == std::string::npos || v2 >= end) break;
            std::string shard = content.substr(v1 + 1, v2 - v1 - 1);
            if (shard_to_idx.find(shard) == shard_to_idx.end()) {
                int idx = int(shard_files.size());
                shard_to_idx[shard] = idx;
                shard_files.push_back(shard);
            }
            p = v2 + 1;
        }

        // Open all shard fds once (F_NOCACHE prevents polluting 512 GiB unified page cache!)
        shard_fds.resize(shard_files.size(), -1);
        for (size_t i = 0; i < shard_files.size(); ++i) {
            std::string fp_s = model_dir + "/" + shard_files[i];
            int fd = ::open(fp_s.c_str(), O_RDONLY);
            if (fd < 0) {
                std::fprintf(stderr, "[safetensors] Cannot open shard %s\n", fp_s.c_str());
                return false;
            }
#ifdef F_NOCACHE
            ::fcntl(fd, F_NOCACHE, 1);
#endif
            shard_fds[i] = fd;
            if (!parse_shard_header(int(i), fd)) return false;
        }

        std::fprintf(stderr, "[safetensors] Indexed %zu tensors across %zu shards\n",
                     tensors.size(), shard_files.size());
        return true;
    }

    bool has(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    bool read_tensor(const std::string& name, void* dst, size_t expected_bytes) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        return read_info(it->second, dst, expected_bytes);
    }

    bool read_info(const TensorInfo& ti, void* dst, size_t expected_bytes) const {
        if (ti.nbytes != expected_bytes) {
            std::fprintf(stderr, "[safetensors] Size mismatch: got %llu expected %zu\n",
                         (unsigned long long)ti.nbytes, expected_bytes);
            return false;
        }
        int fd = shard_fds[ti.file_idx];
        size_t done = 0;
        uint8_t* out = (uint8_t*)dst;
        while (done < expected_bytes) {
            size_t chunk = std::min<size_t>(expected_bytes - done, 512ULL << 20);
            ssize_t r = ::pread(fd, out + done, chunk, off_t(ti.data_offset + done));
            if (r <= 0) return false;
            done += size_t(r);
        }
        return true;
    }

    // Parallel pread for 512 stacked expert tensors into a single contiguous staging buffer!
    bool read_stacked_parallel(const std::vector<std::string>& names, void* dst, size_t item_bytes, int n_threads = 8) const {
        const size_t n = names.size();
        std::vector<const TensorInfo*> infos(n);
        for (size_t i = 0; i < n; ++i) {
            auto it = tensors.find(names[i]);
            if (it == tensors.end() || it->second.nbytes != item_bytes) {
                std::fprintf(stderr, "[safetensors] Missing/mismatch stacked tensor %s\n", names[i].c_str());
                return false;
            }
            infos[i] = &it->second;
        }
        bool ok = true;
        int nt = std::min<int>(n_threads, int(n));
        std::vector<std::thread> threads;
        threads.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            threads.emplace_back([&, t]() {
                size_t s = (n * size_t(t)) / size_t(nt);
                size_t e = (n * size_t(t + 1)) / size_t(nt);
                for (size_t i = s; i < e; ++i) {
                    if (!read_info(*infos[i], (uint8_t*)dst + i * item_bytes, item_bytes)) {
                        ok = false;
                        return;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        return ok;
    }

private:
    bool parse_shard_header(int file_idx, int fd) {
        uint64_t hdr_len = 0;
        if (::pread(fd, &hdr_len, 8, 0) != 8) return false;
        std::string hdr(size_t(hdr_len), '\0');
        size_t got = 0;
        while (got < size_t(hdr_len)) {
            ssize_t r = ::pread(fd, hdr.data() + got, size_t(hdr_len) - got, off_t(8 + got));
            if (r <= 0) return false;
            got += size_t(r);
        }

        const uint64_t data_base = 8ULL + hdr_len;
        size_t p = 0;
        const size_t n = hdr.size();
        auto skip_ws = [&]() {
            while (p < n && (hdr[p] == ' ' || hdr[p] == '\n' || hdr[p] == '\r' || hdr[p] == '\t' || hdr[p] == ',' || hdr[p] == ':')) ++p;
        };
        auto read_str = [&]() -> std::string {
            skip_ws();
            if (p >= n || hdr[p] != '"') return {};
            ++p;
            size_t s = p;
            while (p < n && hdr[p] != '"') {
                if (hdr[p] == '\\') ++p;
                ++p;
            }
            std::string out = hdr.substr(s, p - s);
            if (p < n) ++p;
            return out;
        };
        auto read_u64 = [&]() -> uint64_t {
            skip_ws();
            uint64_t v = 0;
            while (p < n && hdr[p] >= '0' && hdr[p] <= '9') {
                v = v * 10 + uint64_t(hdr[p] - '0');
                ++p;
            }
            return v;
        };
        auto skip_value = [&](auto&& self) -> void {
            skip_ws();
            if (p >= n) return;
            if (hdr[p] == '"') { read_str(); return; }
            if (hdr[p] == '{' || hdr[p] == '[') {
                char open = hdr[p], close = (open == '{') ? '}' : ']';
                int depth = 0;
                while (p < n) {
                    if (hdr[p] == '"') { read_str(); continue; }
                    if (hdr[p] == open) ++depth;
                    else if (hdr[p] == close && --depth == 0) { ++p; return; }
                    ++p;
                }
                return;
            }
            while (p < n && hdr[p] != ',' && hdr[p] != '}' && hdr[p] != ']' && hdr[p] != ' ' && hdr[p] != '\n') ++p;
        };

        skip_ws();
        if (p >= n || hdr[p] != '{') return false;
        ++p;
        while (p < n) {
            skip_ws();
            if (p >= n || hdr[p] == '}') break;
            std::string key = read_str();
            skip_ws();
            if (key == "__metadata__") {
                skip_value(skip_value);
                continue;
            }
            if (p >= n || hdr[p] != '{') return false;
            ++p;
            TensorInfo ti;
            ti.file_idx = file_idx;
            while (p < n) {
                skip_ws();
                if (p >= n || hdr[p] == '}') { ++p; break; }
                std::string fk = read_str();
                skip_ws();
                if (fk == "dtype") {
                    ti.dtype = read_str();
                } else if (fk == "shape") {
                    if (p < n && hdr[p] == '[') ++p;
                    while (p < n) {
                        skip_ws();
                        if (hdr[p] == ']') { ++p; break; }
                        ti.shape.push_back(int64_t(read_u64()));
                    }
                } else if (fk == "data_offsets") {
                    if (p < n && hdr[p] == '[') ++p;
                    uint64_t s0 = read_u64();
                    uint64_t s1 = read_u64();
                    skip_ws();
                    if (p < n && hdr[p] == ']') ++p;
                    ti.data_offset = data_base + s0;
                    ti.nbytes = s1 - s0;
                } else {
                    skip_value(skip_value);
                }
            }
            tensors.emplace(std::move(key), std::move(ti));
        }
        return true;
    }
};

} // namespace m5x
