// Print the logits of every position of a token sequence as evaluated by llama.cpp on the CPU.
//
// Usage: llama_logits <model.gguf> <token id>...
// Output: one line of space-separated values per token.
#include <cstdio>
#include <cstdlib>

#include "llama.h"

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.gguf> <token id>...\n", argv[0]);
        return 1;
    }
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        return 1;
    }
    auto context_params = llama_context_default_params();
    context_params.n_ctx = 64;
    // Half-precision caches would dominate the difference to an f32 implementation.
    context_params.type_k = GGML_TYPE_F32;
    context_params.type_v = GGML_TYPE_F32;
    llama_context * context = llama_init_from_model(model, context_params);
    if (!context) {
        return 1;
    }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int i = 2; i < argc; ++i) {
        llama_token token = atoi(argv[i]);
        if (llama_decode(context, llama_batch_get_one(&token, 1))) {
            return 1;
        }
        const float * logits = llama_get_logits_ith(context, -1);
        for (int v = 0; v < vocab; ++v) {
            printf(v ? " %.8g" : "%.8g", logits[v]);
        }
        printf("\n");
    }
    llama_free(context);
    llama_model_free(model);
    return 0;
}
