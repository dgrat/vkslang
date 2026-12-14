#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

// SPIR-V core binary layout & opcode constants (SPIR-V 1.6 specification).
inline constexpr std::uint32_t kSpirvMagic               = 0x07230203u;
inline constexpr std::size_t   kSpirvHeaderWords         = 5u;
inline constexpr std::uint16_t kOpName                   = 5u;
inline constexpr std::uint16_t kOpMemberName             = 6u;
inline constexpr std::uint16_t kOpEntryPoint             = 15u;
inline constexpr std::uint16_t kOpExecutionMode          = 16u;
inline constexpr std::uint16_t kOpTypeInt                = 21u;
inline constexpr std::uint16_t kOpTypeFloat              = 22u;
inline constexpr std::uint16_t kOpTypeVector             = 23u;
inline constexpr std::uint16_t kOpTypeArray              = 28u;
inline constexpr std::uint16_t kOpTypeStruct             = 30u;
inline constexpr std::uint16_t kOpTypePointer            = 32u;
inline constexpr std::uint16_t kOpTypeForwardPointer     = 39u;
inline constexpr std::uint16_t kOpConstant               = 43u;
inline constexpr std::uint16_t kOpSpecConstant           = 50u;
inline constexpr std::uint16_t kOpVariable               = 59u;
inline constexpr std::uint16_t kOpMemberDecorate         = 72u;
inline constexpr std::uint16_t kOpExecutionModeId        = 331u;

inline constexpr std::uint32_t kExecModelGLCompute       = 5u;
inline constexpr std::uint32_t kExecModeLocalSize        = 17u;
inline constexpr std::uint32_t kExecModeLocalSizeId      = 38u;
inline constexpr std::uint32_t kStorageFunction          = 7u;
inline constexpr std::uint32_t kStoragePushConstant      = 9u;
inline constexpr std::uint32_t kStoragePhysStorageBuffer = 5349u;
inline constexpr std::uint32_t kDecorationOffset         = 35u;
inline constexpr std::uint32_t kMaxPushBytes             = 160u;
inline constexpr std::uint32_t kMaxFunctionArrayElems    = 64u;
inline constexpr std::size_t   kWordsPerOutputLine       = 8u;

inline constexpr std::uint64_t kFnvOffsetBasis64         = 0xCBF29CE484222325ULL;
inline constexpr std::uint64_t kFnvPrime64               = 0x00000100000001B3ULL;

struct FileCloser {
    // Closes an owned C FILE stream on scope exit.
    void operator()(std::FILE* file) const noexcept {
        if (file != nullptr) std::fclose(file);
    }
};
using UniqueFile = std::unique_ptr<std::FILE, FileCloser>;

enum class SpvKind : std::uint8_t {
    Unknown = 0,
    Int,
    Float,
    Vector,
    Array,
    Struct,
    Pointer,
    ForwardPointer,
};

struct SpvMemberMeta {
    std::uint32_t type_id = 0u;
    std::uint32_t offset = 0u;
    bool has_offset = false;
    std::string name{};
};

struct SpvTypeNode {
    SpvKind kind = SpvKind::Unknown;
    std::uint32_t bit_width = 0u;
    std::uint32_t signedness = 0u;
    std::uint32_t elem_type = 0u;
    std::uint32_t count = 0u;
    std::uint32_t count_id = 0u;
    std::uint32_t storage_class = 0u;
    std::vector<SpvMemberMeta> members{};
};

struct SpvVarNode {
    std::uint32_t ptr_type_id = 0u;
    std::uint32_t storage_class = 0u;
};

struct ResolvedType {
    std::string unqual_cpp{};
    std::string qual_cpp{};
    std::string base_struct_name{};
    std::uint32_t scalar_bytes = 0u;
    std::uint32_t scalar_align = 1u;
    std::uint32_t cpp_sizeof = 0u;
    std::uint32_t cpp_align = 1u;
    bool is_user_struct = false;
};

struct EmittedStruct {
    std::uint32_t type_id = 0u;
    std::uint64_t layout_hash = 0ULL;
    std::string cpp_name{};
    std::string code{};
};

// Updates a 64-bit FNV-1a hash with raw bytes.
[[nodiscard]] constexpr std::uint64_t fnv1a_bytes(std::uint64_t hash, std::string_view text) noexcept {
    for (unsigned char ch : text) {
        hash ^= static_cast<std::uint64_t>(ch);
        hash *= kFnvPrime64;
    }
    return hash;
}

// Updates a 64-bit FNV-1a hash with a 32-bit unsigned integer.
[[nodiscard]] constexpr std::uint64_t fnv1a_u32(std::uint64_t hash, std::uint32_t val) noexcept {
    for (std::uint32_t shift = 0u; shift < 32u; shift += 8u) {
        hash ^= static_cast<std::uint64_t>((val >> shift) & 0xFFu);
        hash *= kFnvPrime64;
    }
    return hash;
}

// Rounds value up to the next power-of-two alignment multiple.
[[nodiscard]] constexpr std::uint32_t align_up_u32(std::uint32_t value, std::uint32_t align) noexcept {
    return (value + align - 1u) & ~(align - 1u);
}

// Reads an entire binary SPIR-V file into a 32-bit little-endian word vector.
[[nodiscard]] bool read_spv_words(const char* path, std::vector<std::uint32_t>& out_words) noexcept {
    UniqueFile file{std::fopen(path, "rb")};
    if (!file) return false;
    if (std::fseek(file.get(), 0, SEEK_END) != 0) return false;
    const long byte_len = std::ftell(file.get());
    if (byte_len <= 0 || (byte_len % 4) != 0) return false;
    if (std::fseek(file.get(), 0, SEEK_SET) != 0) return false;

    out_words.resize(static_cast<std::size_t>(byte_len) / sizeof(std::uint32_t));
    return std::fread(out_words.data(), sizeof(std::uint32_t), out_words.size(), file.get()) == out_words.size();
}

// Extracts a NUL-terminated literal string from a SPIR-V instruction word span, advancing word_idx past it.
[[nodiscard]] std::string decode_spv_string(std::span<const std::uint32_t> inst, std::size_t& word_idx) noexcept {
    std::string result{};
    while (word_idx < inst.size()) {
        const std::uint32_t word = inst[word_idx++];
        for (std::uint32_t byte_i = 0u; byte_i < 4u; ++byte_i) {
            const char ch = static_cast<char>((word >> (byte_i * 8u)) & 0xFFu);
            if (ch == '\0') return result;
            result.push_back(ch);
        }
    }
    return result;
}

// Strips Slang layout suffixes (_natural, _scalar, _std430, _std140, and trailing _0 disambiguators).
[[nodiscard]] std::string strip_slang_suffix(std::string_view raw_name) noexcept {
    std::string clean{raw_name};
    constexpr std::array<std::string_view, 4> kSuffixes{"_natural", "_scalar", "_std430", "_std140"};
    bool changed = true;
    while (changed) {
        changed = false;
        for (std::string_view suf : kSuffixes) {
            if (clean.size() > suf.size() &&
                std::string_view{clean}.substr(clean.size() - suf.size()) == suf) {
                clean.resize(clean.size() - suf.size());
                changed = true;
            }
        }
        // Strip Slang's _<digits> suffix only if preceded by one of the layout tags above.
        const std::size_t under = clean.rfind('_');
        if (under != std::string::npos && under + 1u < clean.size()) {
            const std::string_view tail = std::string_view{clean}.substr(under + 1u);
            const bool all_digits = std::ranges::all_of(tail, [](char ch) { return ch >= '0' && ch <= '9'; });
            if (all_digits) {
                const std::string_view prefix = std::string_view{clean}.substr(0u, under);
                for (std::string_view suf : kSuffixes) {
                    if (prefix.size() > suf.size() && prefix.substr(prefix.size() - suf.size()) == suf) {
                        clean.resize(under);
                        changed = true;
                        break;
                    }
                }
            }
        }
    }
    return clean;
}

// Splits a comma-separated specialization list ("KvK8V8,NoRotation,QuestPages") into tokens.
[[nodiscard]] std::vector<std::string> split_csv(std::string_view csv) noexcept {
    std::vector<std::string> items{};
    std::size_t pos = 0u;
    while (pos < csv.size()) {
        const std::size_t comma = csv.find(',', pos);
        const std::size_t end = (comma == std::string_view::npos) ? csv.size() : comma;
        if (end > pos) items.emplace_back(csv.substr(pos, end - pos));
        if (comma == std::string_view::npos) break;
        pos = comma + 1u;
    }
    return items;
}

// Returns true when name is a valid C++ identifier (letters/digits/underscore, non-empty, not digit-leading).
[[nodiscard]] bool is_valid_cpp_ident(std::string_view name) noexcept {
    if (name.empty()) return false;
    const auto is_start = [](unsigned char ch) noexcept {
        return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_';
    };
    const auto is_cont = [&](unsigned char ch) noexcept {
        return is_start(ch) || (ch >= '0' && ch <= '9');
    };
    if (!is_start(static_cast<unsigned char>(name.front()))) return false;
    return std::ranges::all_of(name, [&](char ch) noexcept { return is_cont(static_cast<unsigned char>(ch)); });
}

// Converts snake_case (or camelCase) to PascalCase matching CMake _slang_to_pascal.
[[nodiscard]] std::string to_pascal(std::string_view ident) noexcept {
    std::string res{};
    res.reserve(ident.size());
    bool cap_next = true;
    for (unsigned char ch : ident) {
        if (ch == '_') {
            cap_next = true;
            continue;
        }
        if (cap_next && ch >= 'a' && ch <= 'z') {
            res.push_back(static_cast<char>(ch - ('a' - 'A')));
        } else {
            res.push_back(static_cast<char>(ch));
        }
        cap_next = false;
    }
    return res;
}

// Extracts <Pascal> stem from VN_IDENT (kSpv<Pascal> -> <Pascal>).
[[nodiscard]] std::string pascal_from_vn(std::string_view vn_ident) noexcept {
    if (vn_ident.starts_with("kSpv") && vn_ident.size() > 4u) {
        return std::string{vn_ident.substr(4u)};
    }
    return std::string{vn_ident};
}

// Derives k<Pascal> from VN_IDENT (kSpv<Pascal> -> k<Pascal>).
[[nodiscard]] std::string kernel_ident_from_vn(std::string_view vn_ident) noexcept {
    if (vn_ident.starts_with("kSpv") && vn_ident.size() > 4u) {
        return "k" + std::string{vn_ident.substr(4u)};
    }
    return std::string{vn_ident} + "Spec";
}

// Returns true if entry_name's Slang signature in src_path declares any `uniform` parameter.
[[nodiscard]] bool source_declares_uniform_params(std::string_view src_path, std::string_view entry_name) noexcept {
    if (src_path.empty() || entry_name.empty()) return false;
    const std::string path_str{src_path};
    UniqueFile file{std::fopen(path_str.c_str(), "rb")};
    if (!file) return false;
    if (std::fseek(file.get(), 0, SEEK_END) != 0) return false;
    const long len = std::ftell(file.get());
    if (len <= 0) return false;
    if (std::fseek(file.get(), 0, SEEK_SET) != 0) return false;

    std::string src(static_cast<std::size_t>(len), '\0');
    if (std::fread(src.data(), 1u, src.size(), file.get()) != src.size()) return false;

    // Blank out comments and string literals in-place while preserving token boundaries.
    for (std::size_t i = 0u; i < src.size();) {
        if (i + 1u < src.size() && src[i] == '/' && src[i + 1u] == '/') {
            while (i < src.size() && src[i] != '\n') src[i++] = ' ';
        } else if (i + 1u < src.size() && src[i] == '/' && src[i + 1u] == '*') {
            src[i++] = ' ';
            src[i++] = ' ';
            while (i < src.size() && !(i + 1u < src.size() && src[i] == '*' && src[i + 1u] == '/')) {
                src[i++] = ' ';
            }
            if (i + 1u < src.size()) {
                src[i++] = ' ';
                src[i++] = ' ';
            }
        } else if (src[i] == '"') {
            src[i++] = ' ';
            while (i < src.size() && src[i] != '"') {
                if (src[i] == '\\' && i + 1u < src.size()) src[i++] = ' ';
                src[i++] = ' ';
            }
            if (i < src.size()) src[i++] = ' ';
        } else {
            ++i;
        }
    }

    const auto is_ident = [](char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    const auto skip_ws = [&](std::size_t p) noexcept {
        while (p < src.size() && static_cast<unsigned char>(src[p]) <= ' ') ++p;
        return p;
    };

    for (std::size_t pos = src.find(entry_name); pos != std::string::npos; pos = src.find(entry_name, pos + 1u)) {
        if (pos > 0u && is_ident(src[pos - 1u])) continue;
        const std::size_t after = pos + entry_name.size();
        if (after < src.size() && is_ident(src[after])) continue;

        // Verify preceded by `void`.
        std::size_t back = pos;
        while (back > 0u && static_cast<unsigned char>(src[back - 1u]) <= ' ') --back;
        if (back < 4u || std::string_view{src}.substr(back - 4u, 4u) != "void") continue;
        if (back > 4u && is_ident(src[back - 5u])) continue;

        std::size_t cur = skip_ws(after);
        if (cur < src.size() && src[cur] == '<') {
            int depth = 1;
            ++cur;
            while (cur < src.size() && depth > 0) {
                if (src[cur] == '<') ++depth;
                else if (src[cur] == '>') --depth;
                ++cur;
            }
            cur = skip_ws(cur);
        }
        if (cur >= src.size() || src[cur] != '(') continue;
        const std::size_t p_open = cur + 1u;
        int p_depth = 1;
        ++cur;
        while (cur < src.size() && p_depth > 0) {
            if (src[cur] == '(') ++p_depth;
            else if (src[cur] == ')') --p_depth;
            ++cur;
        }
        if (p_depth != 0) continue;
        const std::string_view params = std::string_view{src}.substr(p_open, cur - 1u - p_open);
        cur = skip_ws(cur);
        if (cur >= src.size() || src[cur] != '{') continue;

        constexpr std::string_view kUniform = "uniform";
        for (std::size_t up = params.find(kUniform); up != std::string_view::npos;
             up = params.find(kUniform, up + 1u)) {
            const bool left_ok = (up == 0u) || !is_ident(params[up - 1u]);
            const bool right_ok = (up + kUniform.size() >= params.size()) || !is_ident(params[up + kUniform.size()]);
            if (left_ok && right_ok) return true;
        }
        return false;
    }
    return false;
}

// Sanitizes a SPIR-V uniform parameter name into a non-colliding C++ member identifier.
[[nodiscard]] std::string sanitize_param_ident(std::string_view raw, std::size_t idx,
                                               const std::vector<std::string>& used) noexcept {
    constexpr std::array<std::string_view, 63> kReserved{
        "tie",
        "alignas", "alignof", "auto", "bool", "break", "case", "catch", "char", "class",
        "const", "consteval", "constexpr", "constinit", "continue", "default", "delete", "do",
        "double", "else", "enum", "explicit", "export", "extern", "false", "float", "for",
        "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new",
        "noexcept", "nullptr", "operator", "private", "protected", "public", "register",
        "reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static",
        "static_assert", "static_cast", "struct", "switch", "template", "this", "throw",
        "true", "try", "typedef", "typeid", "typename", "union",
    };
    const auto is_free = [&](std::string_view cand) noexcept {
        return is_valid_cpp_ident(cand) &&
               std::ranges::find(kReserved, cand) == kReserved.end() &&
               std::ranges::find(used, cand) == used.end();
    };
    if (is_free(raw)) return std::string{raw};
    std::string fallback = "arg" + std::to_string(idx);
    while (!is_free(fallback)) fallback.push_back('_');
    return fallback;
}

class SpvReflector {
public:
    // Parses SPIR-V instructions into flat ID-indexed tables.
    [[nodiscard]] bool parse(std::span<const std::uint32_t> words, std::string_view specialize_csv) noexcept {
        if (words.size() < kSpirvHeaderWords || words[0] != kSpirvMagic) return false;
        const std::uint32_t bound = words[3];
        if (bound == 0u || bound > (1u << 22)) return false;

        _names.assign(bound, {});
        _types.assign(bound, {});
        _consts.assign(bound, 0u);
        _vars.assign(bound, {});
        _resolved.assign(bound, {});
        _resolved_done.assign(bound, false);
        _spec_tokens = split_csv(specialize_csv);

        std::size_t cursor = kSpirvHeaderWords;
        while (cursor < words.size()) {
            const std::uint32_t inst_hdr = words[cursor];
            const std::uint32_t word_count = inst_hdr >> 16u;
            const std::uint16_t opcode = static_cast<std::uint16_t>(inst_hdr & 0xFFFFu);
            if (word_count == 0u || cursor + word_count > words.size()) return false;
            const std::span<const std::uint32_t> inst = words.subspan(cursor, word_count);
            cursor += word_count;

            if (!handle_instruction(opcode, inst)) return false;
        }
        return finalize_entry_point();
    }

    // Verifies no Function-scope local array has >= 64 elements (preventing register spills to local memory).
    [[nodiscard]] bool check_no_function_spills(std::string_view src_path, std::string_view entry_name) const noexcept {
        for (std::size_t id = 1u; id < _vars.size(); ++id) {
            const SpvVarNode& var = _vars[id];
            if (var.storage_class != kStorageFunction || var.ptr_type_id >= _types.size()) continue;
            const SpvTypeNode& ptr_t = _types[var.ptr_type_id];
            if (ptr_t.kind != SpvKind::Pointer || ptr_t.elem_type >= _types.size()) continue;
            const SpvTypeNode& pointee = _types[ptr_t.elem_type];
            if (pointee.kind == SpvKind::Array && pointee.count >= kMaxFunctionArrayElems) {
                std::fprintf(stderr, "spv_header_gen: Large Function-scope array spill (%u elems, var '%s') in %.*s (%.*s)\n",
                             pointee.count, _names[id].c_str(),
                             static_cast<int>(src_path.size()), src_path.data(),
                             static_cast<int>(entry_name.size()), entry_name.data());
                return false;
            }
        }
        return true;
    }

    // Emits the complete C++23 header containing reflected Slang structs, SPIR-V words, and typed KernelSpec.
    [[nodiscard]] bool emit_header(const char* hdr_path, std::span<const std::uint32_t> words,
                                   std::string_view src_path, std::string_view entry_name,
                                   std::string_view shader_name, std::string_view vn_ident) noexcept {
        std::vector<ResolvedType> param_types{};
        std::vector<std::uint32_t> param_offsets{};
        std::vector<std::string> param_names{};
        std::uint32_t total_push_bytes = 0u;

        if (_push_struct_id != 0u) {
            const SpvTypeNode& push_st = _types[_push_struct_id];
            param_types.reserve(push_st.members.size());
            param_offsets.reserve(push_st.members.size());
            param_names.reserve(push_st.members.size());
            for (std::size_t idx = 0u; idx < push_st.members.size(); ++idx) {
                const SpvMemberMeta& mem = push_st.members[idx];
                ResolvedType resolved{};
                if (!resolve_type(mem.type_id, resolved)) return false;
                if (!resolved.is_user_struct) {
                    std::fprintf(stderr,
                                 "spv_header_gen: Entry point %.*s (%.*s) param '%s' must be an explicit uniform struct\n",
                                 static_cast<int>(entry_name.size()), entry_name.data(),
                                 static_cast<int>(src_path.size()), src_path.data(),
                                 mem.name.c_str());
                    return false;
                }
                param_types.push_back(resolved);
                param_offsets.push_back(mem.offset);
                param_names.push_back(sanitize_param_ident(mem.name, idx, param_names));
            }
            if (!param_types.empty()) {
                total_push_bytes = param_offsets.back() + param_types.back().scalar_bytes;
                if (total_push_bytes > kMaxPushBytes) {
                    std::fprintf(stderr,
                                 "spv_header_gen: Entry point %.*s (%.*s) push constants (%u B) exceed kMaxPushBytes (%u B)\n",
                                 static_cast<int>(entry_name.size()), entry_name.data(),
                                 static_cast<int>(src_path.size()), src_path.data(),
                                 total_push_bytes, kMaxPushBytes);
                    return false;
                }
            }
        } else if (source_declares_uniform_params(src_path, entry_name)) {
            std::fprintf(stderr,
                         "spv_header_gen: Entry point %.*s (%.*s) declares uniform parameter(s) that were eliminated as unused\n",
                         static_cast<int>(entry_name.size()), entry_name.data(),
                         static_cast<int>(src_path.size()), src_path.data());
            return false;
        }

        // Also reflect PhysicalStorageBuffer pointee structs (e.g. device descriptors, headers, metadata)
        // so host code can stage/read device structs directly without hand-written mirrors.
        for (std::size_t id = 1u; id < _types.size(); ++id) {
            const SpvTypeNode& ptr = _types[id];
            if (ptr.kind != SpvKind::Pointer || ptr.storage_class != kStoragePhysStorageBuffer) continue;
            if (ptr.elem_type >= _types.size() || _types[ptr.elem_type].kind != SpvKind::Struct) continue;
            if (_resolved_done[ptr.elem_type]) continue;
            const std::string base = strip_slang_suffix(_names[ptr.elem_type]);
            if (!is_valid_cpp_ident(base) || base == "bf16" || base == "bfloat16_t" ||
                base.starts_with("_Array_") || base == "DeviceView") {
                continue;
            }
            const std::size_t saved_emitted = _emitted_structs.size();
            const std::vector<bool> saved_done = _resolved_done;
            ResolvedType ignored{};
            if (!resolve_type(ptr.elem_type, ignored, /*silent=*/true)) {
                _emitted_structs.resize(saved_emitted);
                _resolved_done = saved_done;
            }
        }

        std::string out{};
        out.reserve(words.size() * 13u + 4096u);
        out += "// Auto-generated from ";
        out += src_path;
        out += " (";
        out += entry_name;
        out += ") via slangc + spv_header_gen (";
        out += std::to_string(words.size());
        out += " words)\n#pragma once\n\n#include <vkrt/slang_abi.hpp>\n\n#include <cstddef>\n#include <cstdint>\n";

        if (!_emitted_structs.empty()) {
            out += "\nnamespace vkrt::slang {\n";
            for (const EmittedStruct& st : _emitted_structs) {
                out += '\n';
                out += st.code;
            }
            out += "\n} // namespace vkrt::slang\n\n";
            for (const EmittedStruct& st : _emitted_structs) {
                if (!st.cpp_name.ends_with("_t")) {
                    out += "#ifndef VKRT_SLANG_ALIAS_" + st.cpp_name + "\n";
                    out += "#define VKRT_SLANG_ALIAS_" + st.cpp_name + "\n";
                    out += "using " + st.cpp_name + "_t = vkrt::slang::" + st.cpp_name + ";\n";
                    out += "#endif\n";
                }
            }
        }

        out += "\ninline constexpr std::uint32_t ";
        out += vn_ident;
        out += '[';
        out += std::to_string(words.size());
        out += "] = {\n    ";

        std::array<char, 16> hex_buf{};
        for (std::size_t idx = 0u; idx < words.size(); ++idx) {
            const int written = std::snprintf(hex_buf.data(), hex_buf.size(), "0x%08xu,", words[idx]);
            out.append(hex_buf.data(), static_cast<std::size_t>(written));
            if ((idx + 1u) % kWordsPerOutputLine == 0u && idx + 1u < words.size()) {
                out += "\n    ";
            }
        }
        out += "\n};\n\n";

        std::string pack_args{};
        std::string tie_members{};
        for (std::size_t idx = 0u; idx < param_types.size(); ++idx) {
            if (idx > 0u) {
                pack_args += ", ";
                tie_members += ", ";
            }
            pack_args += param_types[idx].qual_cpp;
            tie_members += param_names[idx];
        }

        const std::string vn_pascal = pascal_from_vn(vn_ident);
        const std::string kernel_ident = kernel_ident_from_vn(vn_ident);

        if (!param_types.empty()) {
            std::string entry_stem = to_pascal(entry_name);
            if (!is_valid_cpp_ident(entry_stem)) entry_stem = vn_pascal;
            for (const ResolvedType& pt : param_types) {
                if (pt.is_user_struct && !pt.base_struct_name.empty() &&
                    pt.unqual_cpp.size() > pt.base_struct_name.size() &&
                    pt.unqual_cpp.starts_with(pt.base_struct_name)) {
                    entry_stem += pt.unqual_cpp.substr(pt.base_struct_name.size());
                }
            }
            const std::string args_type = entry_stem + "Args";
            std::uint64_t args_hash = kFnvOffsetBasis64;
            args_hash = fnv1a_bytes(args_hash, args_type);
            for (std::size_t idx = 0u; idx < param_types.size(); ++idx) {
                args_hash = fnv1a_bytes(args_hash, param_names[idx]);
                args_hash = fnv1a_bytes(args_hash, param_types[idx].qual_cpp);
            }
            std::array<char, 24> args_hash_hex{};
            std::snprintf(args_hash_hex.data(), args_hash_hex.size(), "0x%016llxULL",
                          static_cast<unsigned long long>(args_hash));

            const std::string args_guard = "VKRT_SLANG_ARGS_" + args_type;
            out += "#ifndef " + args_guard + "\n";
            out += "#define " + args_guard + " " + args_hash_hex.data() + "\n";
            out += "struct " + args_type + " {\n";
            for (std::size_t idx = 0u; idx < param_types.size(); ++idx) {
                out += "    " + param_types[idx].qual_cpp + " " + param_names[idx] + "{};\n";
            }
            out += "    [[nodiscard]] constexpr auto tie() const noexcept { return std::tie(" + tie_members + "); }\n";
            out += "};\n";
            out += "using " + args_type + "_t = " + args_type + ";\n";
            out += "#else\n";
            out += "static_assert(" + args_guard + " == " + args_hash_hex.data() +
                   ", \"ODR layout mismatch across shaders for " + args_type + "\");\n";
            out += "#endif\n";

            const std::string vn_args = vn_pascal + "Args";
            if (vn_args != args_type && is_valid_cpp_ident(vn_args)) {
                out += "#ifndef VKRT_SLANG_ARGS_" + vn_args + "\n";
                out += "#define VKRT_SLANG_ARGS_" + vn_args + "\n";
                out += "using " + vn_args + " = " + args_type + ";\n";
                out += "using " + vn_args + "_t = " + args_type + ";\n";
                out += "#endif\n";
            }
            out += '\n';

            out += "inline constexpr vkrt::Kernel<" + args_type + ", " + pack_args + "> ";
        } else {
            out += "inline constexpr vkrt::KernelSpec<> ";
        }
        out += kernel_ident;
        out += param_types.empty() ? "{\n    " : "{{\n    ";
        out += vn_ident;
        out += ", \"";
        out += shader_name;
        out += "\", true, {";
        out += std::to_string(_wg_size[0]);
        out += "u, ";
        out += std::to_string(_wg_size[1]);
        out += "u, ";
        out += std::to_string(_wg_size[2]);
        out += param_types.empty() ? "u}};\n" : "u}}};\n";

        out += "static_assert(decltype(";
        out += kernel_ident;
        out += ")::kPushBytes == ";
        out += std::to_string(total_push_bytes);
        out += "u);\n";
        for (std::size_t idx = 0u; idx < param_offsets.size(); ++idx) {
            out += "static_assert(decltype(";
            out += kernel_ident;
            out += ")::kOffsets[";
            out += std::to_string(idx);
            out += "] == ";
            out += std::to_string(param_offsets[idx]);
            out += "u);\n";
        }

        UniqueFile hdr_file{std::fopen(hdr_path, "wb")};
        if (!hdr_file) return false;
        return std::fwrite(out.data(), 1u, out.size(), hdr_file.get()) == out.size();
    }

private:
    std::vector<std::string> _names{};
    std::vector<SpvTypeNode> _types{};
    std::vector<std::uint32_t> _consts{};
    std::vector<SpvVarNode> _vars{};
    std::vector<ResolvedType> _resolved{};
    std::vector<bool> _resolved_done{};
    std::vector<std::string> _spec_tokens{};
    std::vector<EmittedStruct> _emitted_structs{};

    std::uint32_t _entry_fn_id = 0u;
    std::vector<std::uint32_t> _entry_iface_ids{};
    std::array<std::uint32_t, 3> _wg_size{1u, 1u, 1u};
    bool _wg_is_id = false;
    std::array<std::uint32_t, 3> _wg_const_ids{0u, 0u, 0u};
    std::uint32_t _push_struct_id = 0u;

    // Ensures struct_id has at least member_idx + 1 slots in _types[struct_id].members.
    void ensure_member_slot(std::uint32_t struct_id, std::uint32_t member_idx) noexcept {
        std::vector<SpvMemberMeta>& members = _types[struct_id].members;
        if (members.size() <= member_idx) members.resize(static_cast<std::size_t>(member_idx) + 1u);
    }

    // Records metadata from one SPIR-V instruction.
    [[nodiscard]] bool handle_instruction(std::uint16_t opcode, std::span<const std::uint32_t> inst) noexcept {
        const std::size_t bound = _types.size();
        switch (opcode) {
            case kOpName: {
                if (inst.size() < 3u || inst[1] >= bound) return true;
                std::size_t str_idx = 2u;
                _names[inst[1]] = decode_spv_string(inst, str_idx);
                return true;
            }
            case kOpMemberName: {
                if (inst.size() < 4u || inst[1] >= bound) return true;
                ensure_member_slot(inst[1], inst[2]);
                std::size_t str_idx = 3u;
                _types[inst[1]].members[inst[2]].name = decode_spv_string(inst, str_idx);
                return true;
            }
            case kOpEntryPoint: {
                if (inst.size() < 4u || inst[1] != kExecModelGLCompute) return true;
                _entry_fn_id = inst[2];
                std::size_t idx = 3u;
                (void)decode_spv_string(inst, idx);
                _entry_iface_ids.assign(inst.begin() + static_cast<std::ptrdiff_t>(idx), inst.end());
                return true;
            }
            case kOpExecutionMode: {
                if (inst.size() >= 6u && inst[2] == kExecModeLocalSize) {
                    _wg_size = {inst[3], inst[4], inst[5]};
                }
                return true;
            }
            case kOpExecutionModeId: {
                if (inst.size() >= 6u && inst[2] == kExecModeLocalSizeId) {
                    _wg_is_id = true;
                    _wg_const_ids = {inst[3], inst[4], inst[5]};
                }
                return true;
            }
            case kOpMemberDecorate: {
                if (inst.size() >= 5u && inst[1] < bound && inst[3] == kDecorationOffset) {
                    ensure_member_slot(inst[1], inst[2]);
                    _types[inst[1]].members[inst[2]].offset = inst[4];
                    _types[inst[1]].members[inst[2]].has_offset = true;
                }
                return true;
            }
            case kOpTypeInt: {
                if (inst.size() < 4u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Int;
                _types[inst[1]].bit_width = inst[2];
                _types[inst[1]].signedness = inst[3];
                return true;
            }
            case kOpTypeFloat: {
                if (inst.size() < 3u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Float;
                _types[inst[1]].bit_width = inst[2];
                return true;
            }
            case kOpTypeVector: {
                if (inst.size() < 4u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Vector;
                _types[inst[1]].elem_type = inst[2];
                _types[inst[1]].count = inst[3];
                return true;
            }
            case kOpTypeArray: {
                if (inst.size() < 4u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Array;
                _types[inst[1]].elem_type = inst[2];
                _types[inst[1]].count_id = inst[3];
                return true;
            }
            case kOpTypeStruct: {
                if (inst.size() < 2u || inst[1] >= bound) return false;
                SpvTypeNode& node = _types[inst[1]];
                node.kind = SpvKind::Struct;
                const std::size_t member_count = inst.size() - 2u;
                if (node.members.size() < member_count) node.members.resize(member_count);
                node.members.resize(member_count);
                for (std::size_t m_idx = 0u; m_idx < member_count; ++m_idx) {
                    node.members[m_idx].type_id = inst[2u + m_idx];
                }
                return true;
            }
            case kOpTypePointer: {
                if (inst.size() < 4u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Pointer;
                _types[inst[1]].storage_class = inst[2];
                _types[inst[1]].elem_type = inst[3];
                return true;
            }
            case kOpTypeForwardPointer: {
                if (inst.size() < 3u || inst[1] >= bound) return false;
                if (_types[inst[1]].kind == SpvKind::Unknown) {
                    _types[inst[1]].kind = SpvKind::ForwardPointer;
                    _types[inst[1]].storage_class = inst[2];
                }
                return true;
            }
            case kOpConstant:
            case kOpSpecConstant: {
                if (inst.size() >= 4u && inst[2] < bound) {
                    _consts[inst[2]] = inst[3];
                }
                return true;
            }
            case kOpVariable: {
                if (inst.size() >= 4u && inst[2] < bound) {
                    _vars[inst[2]] = {inst[1], inst[3]};
                }
                return true;
            }
            default:
                return true;
        }
    }

    // Resolves array lengths, LocalSizeId constants, and the PushConstant interface struct for the entry point.
    [[nodiscard]] bool finalize_entry_point() noexcept {
        if (_entry_fn_id == 0u) return false;
        for (SpvTypeNode& node : _types) {
            if (node.kind == SpvKind::Array && node.count_id < _consts.size()) {
                node.count = _consts[node.count_id];
            }
        }
        if (_wg_is_id) {
            for (std::size_t axis = 0u; axis < 3u; ++axis) {
                const std::uint32_t cid = _wg_const_ids[axis];
                if (cid < _consts.size() && _consts[cid] > 0u) _wg_size[axis] = _consts[cid];
            }
        }
        for (std::uint32_t var_id : _entry_iface_ids) {
            if (var_id >= _vars.size()) continue;
            const SpvVarNode& var = _vars[var_id];
            if (var.storage_class != kStoragePushConstant || var.ptr_type_id >= _types.size()) continue;
            const SpvTypeNode& ptr_t = _types[var.ptr_type_id];
            if (ptr_t.kind == SpvKind::Pointer && ptr_t.elem_type < _types.size() &&
                _types[ptr_t.elem_type].kind == SpvKind::Struct) {
                _push_struct_id = ptr_t.elem_type;
                break;
            }
        }
        return true;
    }

    // Maps a PhysicalStorageBuffer pointee type ID to its C++ view element type (e.g. float, std::uint32_t).
    [[nodiscard]] std::string resolve_view_elem_type(std::uint32_t pointee_id) const noexcept {
        if (pointee_id >= _types.size()) return "std::byte";
        const SpvTypeNode& pt = _types[pointee_id];
        if (pt.kind == SpvKind::Float && pt.bit_width == 32u) return "float";
        if (pt.kind == SpvKind::Float && pt.bit_width == 16u) return "std::uint16_t";
        if (pt.kind == SpvKind::Int && pt.bit_width == 32u) return pt.signedness ? "std::int32_t" : "std::uint32_t";
        if (pt.kind == SpvKind::Int && pt.bit_width == 64u) return pt.signedness ? "std::int64_t" : "std::uint64_t";
        if (pt.kind == SpvKind::Int && pt.bit_width == 16u) return pt.signedness ? "std::int16_t" : "std::uint16_t";
        if (pt.kind == SpvKind::Int && pt.bit_width == 8u) return pt.signedness ? "std::int8_t" : "std::uint8_t";
        if (pt.kind == SpvKind::Struct) {
            const std::string base = strip_slang_suffix(_names[pointee_id]);
            if (base == "bf16") return "std::uint16_t";
        }
        return "std::byte";
    }

    // Maps a PhysicalStorageBuffer pointer type to its readable vkrt::slang::*Ptr alias.
    [[nodiscard]] std::string resolve_bda_ptr_alias(const SpvTypeNode& ptr_node) const noexcept {
        if (ptr_node.kind == SpvKind::ForwardPointer || ptr_node.elem_type >= _types.size()) {
            return "DeviceAddr";
        }
        const SpvTypeNode& pt = _types[ptr_node.elem_type];
        switch (pt.kind) {
            case SpvKind::Float:
                if (pt.bit_width == 32u) return "FloatPtr";
                if (pt.bit_width == 16u) return "HalfPtr";
                return "DeviceAddr";
            case SpvKind::Int:
                if (pt.bit_width == 8u) return "U8Ptr";
                if (pt.bit_width == 16u) return "U16Ptr";
                if (pt.bit_width == 32u) return pt.signedness ? "I32Ptr" : "U32Ptr";
                if (pt.bit_width == 64u) return "U64Ptr";
                return "DeviceAddr";
            case SpvKind::Vector: {
                if (pt.elem_type >= _types.size() || pt.count < 2u || pt.count > 4u) return "DeviceAddr";
                const SpvTypeNode& comp = _types[pt.elem_type];
                if (comp.kind == SpvKind::Float && comp.bit_width == 32u) {
                    return "Float" + std::to_string(pt.count) + "Ptr";
                }
                if (comp.kind == SpvKind::Int && comp.bit_width == 32u && comp.signedness == 0u) {
                    return "Uvec" + std::to_string(pt.count) + "Ptr";
                }
                return "DeviceAddr";
            }
            case SpvKind::Struct: {
                const std::string base = strip_slang_suffix(_names[ptr_node.elem_type]);
                if (base == "bf16" || base == "bfloat16_t") return "Bf16Ptr";
                return "DeviceAddr";
            }
            default:
                return "DeviceAddr";
        }
    }

    // Recursively resolves any SPIR-V push-constant type into its C++23 representation and scalar layout.
    [[nodiscard]] bool resolve_type(std::uint32_t type_id, ResolvedType& out, bool silent = false) noexcept {
        if (type_id >= _types.size()) return false;
        if (_resolved_done[type_id]) {
            out = _resolved[type_id];
            return true;
        }

        const SpvTypeNode& node = _types[type_id];
        switch (node.kind) {
            case SpvKind::Float: {
                if (node.bit_width != 32u) return false;
                out = {"float", "float", {}, 4u, 4u, 4u, 4u, false};
                break;
            }
            case SpvKind::Int: {
                if (node.bit_width == 32u) {
                    const char* name = node.signedness ? "std::int32_t" : "std::uint32_t";
                    out = {name, name, {}, 4u, 4u, 4u, 4u, false};
                } else if (node.bit_width == 64u) {
                    const char* name = node.signedness ? "std::int64_t" : "std::uint64_t";
                    out = {name, name, {}, 8u, 8u, 8u, 8u, false};
                } else {
                    return false;
                }
                break;
            }
            case SpvKind::Vector: {
                if (node.elem_type >= _types.size() || node.count < 2u || node.count > 4u) return false;
                const SpvTypeNode& comp = _types[node.elem_type];
                if (comp.kind == SpvKind::Float && comp.bit_width == 32u) {
                    const std::string name = "Float" + std::to_string(node.count);
                    const std::uint32_t bytes = node.count * 4u;
                    out = {name, "vkrt::slang::" + name, {}, bytes, 4u, bytes, 4u, false};
                } else if (comp.kind == SpvKind::Int && comp.bit_width == 32u) {
                    const std::string prefix = (comp.signedness != 0u) ? "Int" : "Uint";
                    const std::string name = prefix + std::to_string(node.count);
                    const std::uint32_t bytes = node.count * 4u;
                    out = {name, "vkrt::slang::" + name, {}, bytes, 4u, bytes, 4u, false};
                } else {
                    return false;
                }
                break;
            }
            case SpvKind::Array: {
                ResolvedType elem{};
                if (node.count == 0u || !resolve_type(node.elem_type, elem, silent)) return false;
                const std::string unq = "std::array<" + elem.unqual_cpp + ", " + std::to_string(node.count) + ">";
                const std::string qual = "std::array<" + elem.qual_cpp + ", " + std::to_string(node.count) + ">";
                const std::uint32_t cpp_bytes = elem.cpp_sizeof * node.count;
                const std::uint32_t sc_bytes = elem.cpp_sizeof * (node.count - 1u) + elem.scalar_bytes;
                out = {unq, qual, {}, sc_bytes, elem.scalar_align, cpp_bytes, elem.cpp_align, false};
                break;
            }
            case SpvKind::Pointer:
            case SpvKind::ForwardPointer: {
                if (node.storage_class != kStoragePhysStorageBuffer) return false;
                const std::string alias = resolve_bda_ptr_alias(node);
                out = {alias, "vkrt::slang::" + alias, {}, 8u, 8u, 8u, 8u, false};
                break;
            }
            case SpvKind::Struct: {
                if (!resolve_struct_type(type_id, node, out, silent)) return false;
                break;
            }
            default:
                return false;
        }

        _resolved[type_id] = out;
        _resolved_done[type_id] = true;
        return true;
    }

    // Resolves either a canonical vkrt::slang 1D/2D view or emits a hash-guarded user Slang struct.
    [[nodiscard]] bool resolve_struct_type(std::uint32_t type_id, const SpvTypeNode& node,
                                           ResolvedType& out, bool silent = false) noexcept {
        if (node.members.empty()) return false;
        const std::string base = strip_slang_suffix(_names[type_id]);

        // 1. Slang synthetic fixed-size array wrapper (_Array_natural_T<N>).
        if (base.starts_with("_Array_") && node.members.size() == 1u) {
            return resolve_type(node.members[0].type_id, out, silent);
        }

        // 2. Canonical N-D GPU view: DeviceView<T, Rank> { T* data; uint shape[Rank]; }.
        if (base == "DeviceView" && node.members.size() == 2u) {
            const SpvTypeNode& m0 = _types[node.members[0].type_id];
            std::uint32_t m1_id = node.members[1].type_id;
            if (m1_id < _types.size() && _types[m1_id].kind == SpvKind::Struct && _types[m1_id].members.size() == 1u) {
                m1_id = _types[m1_id].members[0].type_id;
            }
            const SpvTypeNode& m1 = _types[m1_id];
            const std::uint32_t rank = (m1.kind == SpvKind::Array) ? m1.count : 1u;
            if (rank >= 1u &&
                (m0.kind == SpvKind::Pointer || m0.kind == SpvKind::ForwardPointer) &&
                m0.storage_class == kStoragePhysStorageBuffer) {
                const std::string unq = "DeviceView<" + resolve_view_elem_type(m0.elem_type) + ", " +
                                        std::to_string(rank) + ">";
                const std::uint32_t sc_bytes = 8u + rank * 4u;
                out = {unq, "vkrt::" + unq, base, sc_bytes, 8u, (sc_bytes + 7u) & ~7u, 8u, false};
                return true;
            }
        }

        // 3. General user-defined Slang struct: resolve all member types first (topological order).
        std::vector<ResolvedType> m_types(node.members.size());
        for (std::size_t idx = 0u; idx < node.members.size(); ++idx) {
            if (!resolve_type(node.members[idx].type_id, m_types[idx], silent)) return false;
        }

        std::string cpp_name = base.empty() ? ("SlangStruct" + std::to_string(type_id)) : base;
        for (const ResolvedType& mt : m_types) {
            if (!mt.base_struct_name.empty() &&
                std::ranges::find(_spec_tokens, mt.base_struct_name) != _spec_tokens.end()) {
                cpp_name += "_" + mt.base_struct_name;
            } else if (mt.is_user_struct && !mt.base_struct_name.empty() &&
                       mt.unqual_cpp.size() > mt.base_struct_name.size() &&
                       mt.unqual_cpp.starts_with(mt.base_struct_name)) {
                cpp_name += mt.unqual_cpp.substr(mt.base_struct_name.size());
            }
        }
        if (silent) {
            if (!is_valid_cpp_ident(cpp_name)) return false;
            for (const SpvMemberMeta& mem : node.members) {
                if (!mem.name.empty() && !is_valid_cpp_ident(mem.name)) return false;
            }
        }

        std::uint32_t scalar_align = 4u;
        std::uint32_t cpp_align = 4u;
        std::uint32_t cpp_cursor = 0u;
        for (std::size_t idx = 0u; idx < node.members.size(); ++idx) {
            const SpvMemberMeta& mem = node.members[idx];
            const ResolvedType& mt = m_types[idx];
            scalar_align = std::max(scalar_align, mt.scalar_align);
            cpp_align = std::max(cpp_align, mt.cpp_align);
            cpp_cursor = align_up_u32(cpp_cursor, mt.cpp_align);
            if (!mem.has_offset || cpp_cursor != mem.offset) {
                if (!silent) {
                    std::fprintf(stderr,
                                 "spv_header_gen: C++ field offset mismatch in %s::%s (C++ %u vs SPIR-V %u)%s\n",
                                 cpp_name.c_str(), mem.name.c_str(), cpp_cursor, mem.offset,
                                 (mem.has_offset && cpp_cursor > mem.offset)
                                     ? "; reorder 4B fields before 8B-aligned Span/structs (or add uint _pad)"
                                     : "");
                }
                return false;
            }
            cpp_cursor += mt.cpp_sizeof;
        }
        const std::uint32_t scalar_bytes = node.members.back().offset + m_types.back().scalar_bytes;
        const std::uint32_t cpp_sizeof = align_up_u32(cpp_cursor, cpp_align);

        std::uint64_t hash = kFnvOffsetBasis64;
        hash = fnv1a_bytes(hash, cpp_name);
        hash = fnv1a_u32(hash, scalar_bytes);
        hash = fnv1a_u32(hash, scalar_align);
        for (std::size_t idx = 0u; idx < node.members.size(); ++idx) {
            hash = fnv1a_bytes(hash, node.members[idx].name);
            hash = fnv1a_bytes(hash, m_types[idx].unqual_cpp);
            hash = fnv1a_u32(hash, node.members[idx].offset);
        }

        std::array<char, 24> hash_hex{};
        std::snprintf(hash_hex.data(), hash_hex.size(), "0x%016llxULL", static_cast<unsigned long long>(hash));

        const std::string guard = "VKRT_SLANG_STRUCT_" + cpp_name;
        std::string code{};
        code += "#ifndef " + guard + "\n";
        code += "#define " + guard + " " + hash_hex.data() + "\n";
        code += "struct " + cpp_name + " {\n";
        code += "    static constexpr std::uint32_t kScalarBytes = " + std::to_string(scalar_bytes) + "u;\n";
        code += "    static constexpr std::uint32_t kScalarAlign = " + std::to_string(scalar_align) + "u;\n";
        for (std::size_t idx = 0u; idx < node.members.size(); ++idx) {
            const std::string m_name = node.members[idx].name.empty()
                ? ("field_" + std::to_string(idx))
                : node.members[idx].name;
            code += "    " + m_types[idx].unqual_cpp + " " + m_name + "{};\n";
        }
        code += "};\n";
        for (std::size_t idx = 0u; idx < node.members.size(); ++idx) {
            const std::string m_name = node.members[idx].name.empty()
                ? ("field_" + std::to_string(idx))
                : node.members[idx].name;
            code += "static_assert(offsetof(" + cpp_name + ", " + m_name + ") == " +
                    std::to_string(node.members[idx].offset) + "u);\n";
        }
        code += "#else\n";
        code += "static_assert(" + guard + " == " + hash_hex.data() +
                ", \"ODR layout mismatch across shaders for Slang struct " + cpp_name + "\");\n";
        code += "#endif\n";
        if (!cpp_name.ends_with("_t")) {
            code += "using " + cpp_name + "_t = " + cpp_name + ";\n";
        }

        const auto existing_it = std::ranges::find_if(
            _emitted_structs, [&](const EmittedStruct& existing) { return existing.cpp_name == cpp_name; });
        if (existing_it != _emitted_structs.end()) {
            if (existing_it->layout_hash != hash) return false;
        } else {
            _emitted_structs.push_back({type_id, hash, cpp_name, std::move(code)});
        }

        out = {cpp_name, "vkrt::slang::" + cpp_name, base, scalar_bytes, scalar_align, cpp_sizeof, cpp_align, true};
        return true;
    }
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 6 || argc > 7) {
        std::fprintf(stderr, "Usage: spv_header_gen <spv_in> <hdr_out> <vn_ident> <src_path> <entry_name> [specialize]\n");
        return 1;
    }

    const char* spv_path = argv[1];
    const char* hdr_path = argv[2];
    const std::string_view vn_ident = argv[3];
    const std::string_view src_path = argv[4];
    const std::string_view entry_name = argv[5];
    const std::string_view specialize_csv = (argc >= 7) ? std::string_view{argv[6]} : std::string_view{};

    // Derive the shader name from the generated header path (".../gemm_bf16.hpp" -> "gemm_bf16").
    std::string_view shader_name = hdr_path;
    if (const std::size_t slash = shader_name.find_last_of("/\\"); slash != std::string_view::npos) {
        shader_name = shader_name.substr(slash + 1u);
    }
    if (shader_name.ends_with(".hpp")) {
        shader_name = shader_name.substr(0u, shader_name.size() - 4u);
    }

    std::vector<std::uint32_t> words{};
    if (!read_spv_words(spv_path, words)) {
        std::fprintf(stderr, "spv_header_gen: Failed to read SPIR-V binary '%s'\n", spv_path);
        return 1;
    }

    SpvReflector reflector{};
    if (!reflector.parse(words, specialize_csv)) {
        std::fprintf(stderr, "spv_header_gen: Failed to parse SPIR-V reflection for '%s'\n", spv_path);
        return 1;
    }
    if (!reflector.check_no_function_spills(src_path, entry_name)) {
        return 1;
    }
    if (!reflector.emit_header(hdr_path, words, src_path, entry_name, shader_name, vn_ident)) {
        std::fprintf(stderr, "spv_header_gen: Failed to emit C++ header '%s'\n", hdr_path);
        return 1;
    }
    return 0;
}
