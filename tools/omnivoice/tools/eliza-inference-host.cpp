/* eliza-inference-host — Lightweight Unix Domain Socket host daemon for
 * libelizainference ABI v22 (local PII routing & NER, plus future local ops).
 *
 * Wire protocol (matching packages/os/src/inference/socket.vibe):
 *   - Stream Unix domain socket (`--socket /abs/path.sock`, mode 0600)
 *   - Each frame: 4-byte big-endian uint32 payload length + UTF-8 JSON body
 *   - Max frame size for PII ops: 1,048,576 bytes (1 MiB)
 *   - Ops:
 *     * "warmPii": { op, file, sha256?, routerFile?, routerSha256? }
 *       -> { ok: true }
 *     * "unloadPii": { op }
 *       -> { ok: true }
 *     * "scanPii": { op, file, sha256?, routerFile?, routerSha256?, text,
 *                    routeThreshold?, nerThreshold?, mode?: "recall_first"|"argmax" }
 *       -> { ok: true, routed: bool, routeScores?: [f32...],
 *            spans: [{ kind, value, startByte, endByte, score }] }
 */

#include "eliza-inference-ffi.h"

extern "C" {
#include "sha256.h"
}

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using json = nlohmann::json;

static constexpr uint32_t MAX_FRAME_BYTES = 1048576u; /* 1 MiB */
static constexpr int CLIENT_IO_TIMEOUT_SEC = 5;

static volatile std::sig_atomic_t g_stop = 0;

static void handle_signal(int) {
    g_stop = 1;
}

static bool read_exact(int fd, void * buf, size_t n) {
    uint8_t * p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EINTR && !g_stop) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static bool write_exact(int fd, const void * buf, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::write(fd, p + sent, n - sent);
        if (w < 0) {
            if (errno == EINTR && !g_stop) continue;
            return false;
        }
        if (w == 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

static bool send_frame(int fd, const json & obj) {
    try {
        const std::string body = obj.dump(-1, ' ', false, json::error_handler_t::replace);
        if (body.size() > MAX_FRAME_BYTES) {
            return false;
        }
        const uint32_t len_be = htonl(static_cast<uint32_t>(body.size()));
        return write_exact(fd, &len_be, 4) && write_exact(fd, body.data(), body.size());
    } catch (...) {
        return false;
    }
}

static json make_err(const char * code, const std::string & msg) {
    return json{{"ok", false}, {"code", code}, {"error", msg}};
}

/* Validate absolute model file path, reject NUL bytes / ".." segments / symlink
 * escapes outside `allowed_dir` (with strict path-separator boundary check),
 * and write the resolved canonical path to `out_canon`. */
static bool resolve_valid_model_path(
    const std::string & p,
    const std::string & allowed_dir,
    std::string & out_canon) {
    out_canon.clear();
    if (p.empty() || p[0] != '/') return false;
    if (p.find('\0') != std::string::npos) return false;
    if (p.find("..") != std::string::npos) return false;

    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(p, ec);
    if (ec || !std::filesystem::is_regular_file(canon, ec)) return false;

    const std::string cs = canon.string();
    if (!allowed_dir.empty()) {
        const auto root = std::filesystem::weakly_canonical(allowed_dir, ec);
        if (ec) return false;
        const std::string rs = root.string();
        if (rs != "/") {
            if (cs.size() <= rs.size() || cs.rfind(rs, 0) != 0 || cs[rs.size()] != '/') {
                return false;
            }
        }
    }
    out_canon = cs;
    return true;
}

struct ShaCacheEntry {
    uint64_t dev = 0;
    uint64_t ino = 0;
    int64_t size = 0;
    int64_t mtime_sec = 0;
    int64_t mtime_nsec = 0;
    int64_t ctime_sec = 0;
    int64_t ctime_nsec = 0;
    std::string sha256;
};

static std::unordered_map<std::string, ShaCacheEntry> g_sha_cache;

static bool verify_sha256_if_set(const std::string & canon_path, const std::string & expected_hex, std::string & err) {
    if (expected_hex.empty()) return true;

    struct stat st = {};
    if (::stat(canon_path.c_str(), &st) != 0) {
        err = "failed to stat file for sha256 verification: " + canon_path;
        return false;
    }

    std::string want = expected_hex;
    for (char & c : want) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    const uint64_t fdev = static_cast<uint64_t>(st.st_dev);
    const uint64_t fino = static_cast<uint64_t>(st.st_ino);
    const int64_t fsize = static_cast<int64_t>(st.st_size);
#ifdef __APPLE__
    const int64_t msec  = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    const int64_t mnsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
    const int64_t csec  = static_cast<int64_t>(st.st_ctimespec.tv_sec);
    const int64_t cnsec = static_cast<int64_t>(st.st_ctimespec.tv_nsec);
#else
    const int64_t msec  = static_cast<int64_t>(st.st_mtim.tv_sec);
    const int64_t mnsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
    const int64_t csec  = static_cast<int64_t>(st.st_ctim.tv_sec);
    const int64_t cnsec = static_cast<int64_t>(st.st_ctim.tv_nsec);
#endif

    auto it = g_sha_cache.find(canon_path);
    if (it != g_sha_cache.end() &&
        it->second.dev == fdev &&
        it->second.ino == fino &&
        it->second.size == fsize &&
        it->second.mtime_sec == msec &&
        it->second.mtime_nsec == mnsec &&
        it->second.ctime_sec == csec &&
        it->second.ctime_nsec == cnsec) {
        if (it->second.sha256 != want) {
            err = "sha256 mismatch for " + canon_path + ": got " + it->second.sha256 + ", expected " + want;
            return false;
        }
        return true;
    }

    std::ifstream f(canon_path, std::ios::binary);
    if (!f.good()) {
        err = "failed to open file for sha256 verification: " + canon_path;
        return false;
    }
    sha256_t sha;
    sha256_init(&sha);
    std::vector<unsigned char> buf(65536);
    while (f.good()) {
        f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const std::streamsize n = f.gcount();
        if (n > 0) {
            sha256_update(&sha, buf.data(), static_cast<size_t>(n));
        }
    }
    if (f.bad()) {
        err = "I/O error reading file for sha256 verification: " + canon_path;
        return false;
    }

    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&sha, digest);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < SHA256_DIGEST_SIZE; ++i) {
        oss << std::setw(2) << static_cast<int>(digest[i]);
    }
    const std::string actual = oss.str();
    g_sha_cache[canon_path] = ShaCacheEntry{fdev, fino, fsize, msec, mnsec, csec, cnsec, actual};
    if (actual != want) {
        err = "sha256 mismatch for " + canon_path + ": got " + actual + ", expected " + want;
        return false;
    }
    return true;
}

static json handle_request(
    EliInferenceContext * ctx,
    const json & req,
    const std::string & allowed_dir,
    int32_t n_gpu_layers) {
    if (!req.is_object() || !req.contains("op") || !req["op"].is_string()) {
        return make_err("OP_REFUSED", "missing string field 'op'");
    }
    const std::string op = req["op"].get<std::string>();
    if (op == "unloadPii") {
        eliza_inference_pii_unload(ctx);
        return json{{"ok", true}};
    }
    if (op != "warmPii" && op != "scanPii") {
        return make_err("OP_REFUSED", "unsupported op: " + op);
    }

    const std::string file = req.value("file", std::string());
    const std::string sha256 = req.value("sha256", std::string());
    const std::string router_file = req.value("routerFile", std::string());
    const std::string router_sha256 = req.value("routerSha256", std::string());

    std::string canon_file;
    if (!resolve_valid_model_path(file, allowed_dir, canon_file)) {
        return make_err("PATH_REFUSED", "invalid or missing detector model path: " + file);
    }
    std::string canon_router_file;
    if (!router_file.empty() && !resolve_valid_model_path(router_file, allowed_dir, canon_router_file)) {
        return make_err("PATH_REFUSED", "invalid router model path: " + router_file);
    }

    std::string sha_err;
    if (!verify_sha256_if_set(canon_file, sha256, sha_err)) {
        return make_err("FAILED", sha_err);
    }
    if (!canon_router_file.empty() && !verify_sha256_if_set(canon_router_file, router_sha256, sha_err)) {
        return make_err("FAILED", sha_err);
    }

    char * ffi_err = nullptr;
    int rc = eliza_inference_pii_load(
        ctx,
        canon_router_file.empty() ? nullptr : canon_router_file.c_str(),
        canon_file.c_str(),
        n_gpu_layers,
        &ffi_err);
    if (rc != ELIZA_OK) {
        std::string msg = ffi_err ? ffi_err : ("eliza_inference_pii_load rc=" + std::to_string(rc));
        eliza_inference_free_string(ffi_err);
        return make_err("FAILED", msg);
    }

    if (op == "warmPii") {
        return json{{"ok", true}};
    }

    /* op == "scanPii" */
    if (!req.contains("text") || !req["text"].is_string()) {
        return make_err("FAILED", "scanPii requires string field 'text'");
    }
    const std::string text = req["text"].get<std::string>();
    const float ner_threshold = req.value("nerThreshold", 0.35f);
    const std::string mode = req.value("mode", std::string("recall_first"));
    const bool has_router = !canon_router_file.empty();
    const float route_threshold = has_router ? req.value("routeThreshold", 0.35f) : 0.0f;

    eliza_pii_scan_config_t cfg = {};
    cfg.route_threshold      = route_threshold;
    cfg.route_window_tokens  = 128;
    cfg.route_window_overlap = 32;
    cfg.bypass_non_latin     = 1;
    cfg.force_detect         = has_router ? 0 : 1;
    cfg.detect.threshold       = ner_threshold;
    cfg.detect.recall_first    = (mode == "argmax") ? 0 : 1;
    cfg.detect.window_tokens   = 480;
    cfg.detect.window_overlap  = 64;
    cfg.detect.merge_fragments = 1;
    cfg.detect.clean_spans     = 1;

    eliza_pii_scan_result_t res = {};
    rc = eliza_inference_pii_scan(ctx, text.data(), text.size(), &cfg, &res, &ffi_err);
    if (rc != ELIZA_OK) {
        std::string msg = ffi_err ? ffi_err : ("eliza_inference_pii_scan rc=" + std::to_string(rc));
        eliza_inference_free_string(ffi_err);
        return make_err("FAILED", msg);
    }

    json spans = json::array();
    for (size_t i = 0; i < res.n_spans; ++i) {
        const auto & s = res.spans[i];
        spans.push_back(json{
            {"kind", s.label ? s.label : ""},
            {"value", s.text ? s.text : ""},
            {"startByte", s.start_byte},
            {"endByte", s.end_byte},
            {"score", s.score},
        });
    }

    json out{
        {"ok", true},
        {"routed", res.routed_to_detector != 0},
        {"spans", std::move(spans)},
    };
    if (res.route_scores && res.n_route_scores > 0) {
        json scores = json::array();
        for (size_t i = 0; i < res.n_route_scores; ++i) {
            scores.push_back(res.route_scores[i]);
        }
        out["routeScores"] = std::move(scores);
    }

    eliza_inference_pii_free_scan_result(&res);
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    std::string socket_path;
    std::string bundle_dir = "/tmp";
    std::string allowed_dir;
    int32_t n_gpu_layers = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--socket" && i + 1 < argc) {
            socket_path = argv[++i];
        } else if (arg == "--bundle-dir" && i + 1 < argc) {
            bundle_dir = argv[++i];
        } else if (arg == "--models-dir" && i + 1 < argc) {
            allowed_dir = argv[++i];
        } else if (arg == "--n-gpu-layers" && i + 1 < argc) {
            n_gpu_layers = std::stoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::fprintf(stderr,
                "Usage: eliza-inference-host --socket /abs/path.sock [--models-dir /dir] [--n-gpu-layers -1|0|99]\n");
            return 0;
        }
    }
    if (socket_path.empty()) {
        std::fprintf(stderr, "eliza-inference-host: --socket is required\n");
        return 2;
    }

    struct sigaction sa = {};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* no SA_RESTART so accept() wakes on SIGTERM/SIGINT */
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    char * err = nullptr;
    EliInferenceContext * ctx = eliza_inference_create(bundle_dir.c_str(), &err);
    if (!ctx) {
        std::fprintf(stderr, "eliza-inference-host: init failed: %s\n", err ? err : "unknown");
        eliza_inference_free_string(err);
        return 1;
    }

    ::unlink(socket_path.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) {
        std::perror("socket");
        eliza_inference_destroy(ctx);
        return 1;
    }

    sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof(addr.sun_path)) {
        std::fprintf(stderr, "eliza-inference-host: socket path too long\n");
        ::close(srv);
        eliza_inference_destroy(ctx);
        return 1;
    }
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

    const mode_t old_mask = ::umask(0077);
    const int bind_rc = ::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
    ::umask(old_mask);
    if (bind_rc != 0) {
        std::perror("bind");
        ::close(srv);
        eliza_inference_destroy(ctx);
        return 1;
    }
    if (::chmod(socket_path.c_str(), 0600) != 0) {
        std::perror("chmod");
        ::close(srv);
        ::unlink(socket_path.c_str());
        eliza_inference_destroy(ctx);
        return 1;
    }
    if (::listen(srv, 16) != 0) {
        std::perror("listen");
        ::close(srv);
        ::unlink(socket_path.c_str());
        eliza_inference_destroy(ctx);
        return 1;
    }

    std::fprintf(stderr, "[eliza-inference-host] listening on %s (ABI v%s)\n",
                 socket_path.c_str(), eliza_inference_abi_version());

    while (!g_stop) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;

        struct timeval tv = {};
        tv.tv_sec = CLIENT_IO_TIMEOUT_SEC;
        tv.tv_usec = 0;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        uint32_t len_be = 0;
        if (read_exact(cli, &len_be, 4)) {
            const uint32_t len = ntohl(len_be);
            if (len == 0 || len > MAX_FRAME_BYTES) {
                send_frame(cli, make_err("FRAME_TOO_LARGE",
                    "frame length " + std::to_string(len) + " exceeds limit"));
            } else {
                std::string payload(len, '\0');
                if (read_exact(cli, payload.data(), len)) {
                    json reply;
                    try {
                        json req = json::parse(payload);
                        reply = handle_request(ctx, req, allowed_dir, n_gpu_layers);
                    } catch (const std::exception & ex) {
                        reply = make_err("FAILED", std::string("invalid JSON: ") + ex.what());
                    }
                    send_frame(cli, reply);
                }
            }
        }
        ::close(cli);
    }

    ::close(srv);
    ::unlink(socket_path.c_str());
    eliza_inference_destroy(ctx);
    return 0;
}
