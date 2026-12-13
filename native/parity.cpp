// SPDX-License-Identifier: Apache-2.0
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

struct Item { std::string id; std::string text; std::vector<llama_token> ids; };

static std::string decode_hex(const std::string & encoded) {
    if (encoded.size() % 2) throw std::runtime_error("hex text payload has odd length");
    std::string out; out.reserve(encoded.size() / 2);
    auto digit = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < encoded.size(); i += 2) {
        int hi = digit(encoded[i]), lo = digit(encoded[i + 1]);
        if (hi < 0 || lo < 0) throw std::runtime_error("invalid hex text payload");
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return out;
}

static std::vector<Item> read_items(const std::string & path, const llama_vocab * vocab) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open prompts file: " + path);
    std::vector<Item> items;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const auto tab = line.find('\t');
        if (tab == std::string::npos) throw std::runtime_error("prompts.tsv rows must be id<TAB>text or id<TAB>@ids:<csv><TAB>text");
        Item item{line.substr(0, tab), {}, {}};
        const auto tab2 = line.find('\t', tab + 1);
        const std::string payload = line.substr(tab + 1, tab2 == std::string::npos ? std::string::npos : tab2 - tab - 1);
        if (payload.rfind("@ids:", 0) == 0) {
            if (tab2 == std::string::npos) throw std::runtime_error("direct token rows require id<TAB>@ids:<csv><TAB>text");
            item.text = line.substr(tab2 + 1);
            if (item.text.rfind("@hex:", 0) == 0) item.text = decode_hex(item.text.substr(5));
            std::istringstream token_stream(payload.substr(5));
            std::string token;
            while (std::getline(token_stream, token, ',')) {
                if (token.empty()) throw std::runtime_error("empty token ID in row " + item.id);
                char * end = nullptr;
                long value = std::strtol(token.c_str(), &end, 10);
                if (!end || *end != '\0' || value < 0 || value > INT32_MAX)
                    throw std::runtime_error("invalid token ID in row " + item.id + ": " + token);
                item.ids.push_back(static_cast<llama_token>(value));
            }
            if (item.ids.empty()) throw std::runtime_error("empty token sequence in row " + item.id);
            items.push_back(std::move(item));
            continue;
        }
        item.text = payload.rfind("@hex:", 0) == 0 ? decode_hex(payload.substr(5)) : line.substr(tab + 1);
        const int32_t n = -llama_tokenize(vocab, item.text.c_str(), static_cast<int32_t>(item.text.size()), nullptr, 0, true, true);
        if (n <= 0) throw std::runtime_error("tokenization failed for " + item.id);
        item.ids.resize(static_cast<size_t>(n));
        if (llama_tokenize(vocab, item.text.c_str(), static_cast<int32_t>(item.text.size()), item.ids.data(), n, true, true) < 0)
            throw std::runtime_error("tokenization failed for " + item.id);
        items.push_back(std::move(item));
    }
    if (items.empty()) throw std::runtime_error("prompts file is empty");
    return items;
}

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "usage: ternarypeft-parity MODEL.gguf prompts.tsv OUTDIR [ADAPTER.gguf [SCALE]]\n";
        return 2;
    }
    const std::string model_path = argv[1], prompts_path = argv[2], out_dir = argv[3];
    const std::string adapter_path = argc >= 5 ? argv[4] : "";
    float scale = argc == 6 ? std::strtof(argv[5], nullptr) : 1.0f;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::cerr << "failed to load base model\n"; llama_backend_free(); return 1; }
    llama_adapter_lora * adapter = nullptr;
    if (!adapter_path.empty()) {
        adapter = llama_adapter_lora_init(model, adapter_path.c_str());
        if (!adapter) { std::cerr << "failed to load LoRA adapter: " << adapter_path << "\n"; llama_model_free(model); llama_backend_free(); return 1; }
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<Item> items;
    try { items = read_items(prompts_path, vocab); }
    catch (const std::exception & e) { std::cerr << e.what() << "\n"; if (adapter) llama_adapter_lora_free(adapter); llama_model_free(model); llama_backend_free(); return 1; }
    size_t max_len = 0;
    for (const auto & item : items) max_len = std::max(max_len, item.ids.size());
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(max_len + 8);
    cp.n_batch = static_cast<uint32_t>(max_len);
    cp.n_ubatch = static_cast<uint32_t>(max_len);
    cp.n_outputs_max = static_cast<uint32_t>(max_len);
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::cerr << "failed to create context\n"; if (adapter) llama_adapter_lora_free(adapter); llama_model_free(model); llama_backend_free(); return 1; }
    if (adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale) != 0) {
        std::cerr << "failed to activate adapter\n"; llama_free(ctx); llama_adapter_lora_free(adapter); llama_model_free(model); llama_backend_free(); return 1;
    }
    std::ofstream logits_out(out_dir + "/logits.f32", std::ios::binary);
    std::ofstream meta_out(out_dir + "/sequences.tsv");
    if (!logits_out || !meta_out) { std::cerr << "failed to open output files\n"; llama_free(ctx); if (adapter) llama_adapter_lora_free(adapter); llama_model_free(model); llama_backend_free(); return 1; }
    meta_out << "id\tlength\toffset\tlatency_ms\ttoken_ids\ttext\n";
    const uint32_t n_vocab = llama_vocab_n_tokens(vocab);
    uint64_t offset = 0;
    double total_ms = 0.0;
    for (const auto & item : items) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        bool batch_ok = batch != nullptr;
        for (size_t i = 0; batch_ok && i < item.ids.size(); ++i) {
            int32_t ix = llama_batch_ext_add_token(batch, 0, item.ids[i]);
            if (ix < 0) { batch_ok = false; break; }
            llama_pos pos = static_cast<llama_pos>(i);
            batch_ok = llama_batch_ext_set_pos(batch, ix, &pos) && llama_batch_ext_set_output_logits(batch, ix, true);
        }
        if (!batch_ok) { std::cerr << "failed to allocate/populate batch for " << item.id << "\n"; llama_batch_ext_free(batch); llama_free(ctx); if (adapter) llama_adapter_lora_free(adapter); llama_model_free(model); llama_backend_free(); return 1; }
        const auto start = std::chrono::steady_clock::now();
        int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        const auto end = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
        total_ms += elapsed_ms;
        if (rc != 0) { std::cerr << "decode failed for " << item.id << ": " << rc << "\n"; llama_batch_ext_free(batch); llama_free(ctx); if (adapter) llama_adapter_lora_free(adapter); llama_model_free(model); llama_backend_free(); return 1; }
        std::ostringstream ids;
        for (size_t i = 0; i < item.ids.size(); ++i) { if (i) ids << ','; ids << item.ids[i]; }
        std::string escaped = item.text;
        for (char & ch : escaped) if (ch == '\t' || ch == '\r' || ch == '\n') ch = ' ';
        meta_out << item.id << '\t' << item.ids.size() << '\t' << offset << '\t' << elapsed_ms << '\t' << ids.str() << '\t' << escaped << '\n';
        for (int32_t t = 0; t < static_cast<int32_t>(item.ids.size()); ++t) {
            float * row = llama_get_logits_ith(ctx, t);
            if (!row) { std::cerr << "missing logits for " << item.id << " position " << t << "\n"; llama_batch_ext_free(batch); llama_free(ctx); if (adapter) llama_adapter_lora_free(adapter); llama_model_free(model); llama_backend_free(); return 1; }
            logits_out.write(reinterpret_cast<const char *>(row), static_cast<std::streamsize>(n_vocab * sizeof(float)));
            if (!logits_out) { std::cerr << "failed to write logits\n"; llama_batch_ext_free(batch); llama_free(ctx); if (adapter) llama_adapter_lora_free(adapter); llama_model_free(model); llama_backend_free(); return 1; }
            ++offset;
        }
        llama_batch_ext_free(batch);
        std::cout << "captured " << item.id << " tokens=" << item.ids.size() << " ms=" << elapsed_ms << "\n";
    }
    logits_out.close(); meta_out.close();
    std::cout << "complete sequences=" << items.size() << " token_positions=" << offset << " vocab=" << n_vocab
              << " adapter=" << (adapter_path.empty() ? "none" : adapter_path) << " scale=" << scale << " model_ms=" << total_ms << "\n";
    llama_free(ctx);
    if (adapter) llama_adapter_lora_free(adapter);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
