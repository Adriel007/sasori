// teste de paridade do kernel CAN entre arquiteturas (AVX2, NEON, escalar). Uso: test_can_neon SAIDA THREADS CASO...
// Cada CASO e' um prefixo gerado por prep_teste_neon.py. Para cada um: mul_mat com lote 1 e 7 e get_rows. Todos os bytes
// dos resultados vao para SAIDA, na ordem dos casos; a paridade entre dois builds e' `cmp` das SAIDAs (0 bytes diferentes).
// get_rows de todas as linhas reconstroi W (caminho escalar do patch) e da' o produto de referencia em double: o erro
// relativo impresso e' a prova de sanidade de que o kernel calcula o produto, nao so de que os builds concordam.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include "ggml.h"
#include "ggml-cpu.h"

static std::vector<char> ler(const std::string & f) {
    FILE * p = fopen(f.c_str(), "rb"); if (!p) { fprintf(stderr, "sem %s\n", f.c_str()); exit(1); }
    fseek(p, 0, SEEK_END); long n = ftell(p); fseek(p, 0, SEEK_SET);
    std::vector<char> v(n); if (fread(v.data(), 1, n, p) != (size_t) n) { exit(1); } fclose(p); return v;
}

static void grava(FILE * f, const ggml_tensor * t) {
    if (fwrite(t->data, 1, ggml_nbytes(t), f) != ggml_nbytes(t)) { fprintf(stderr, "falha de escrita\n"); exit(1); }
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "uso: %s SAIDA THREADS CASO...\n", argv[0]); return 1; }
    FILE * saida = fopen(argv[1], "wb"); if (!saida) { return 1; }
    const int nt = atoi(argv[2]);
    long total = 0;
    for (int a = 3; a < argc; a++) {
        const std::string pref = argv[a];
        const std::string nome = pref.substr(pref.find_last_of('/') + 1);
        int N, K, M, d8; float esc;
        { FILE * p = fopen((pref + ".meta").c_str(), "r"); if (!p || fscanf(p, "%d %d %d %d %f", &N, &K, &M, &d8, &esc) != 5) { fprintf(stderr, "meta %s\n", pref.c_str()); return 1; } fclose(p); }
        auto bin = ler(pref + ".bin"), liv = ler(pref + ".liv"), xs = ler(pref + ".x");
        const ggml_type tipo = d8 ? (M == 4 ? GGML_TYPE_CAN128D8 : GGML_TYPE_CAN96D8) : (M == 4 ? GGML_TYPE_CAN128 : GGML_TYPE_CAN96);
        ggml_init_params ip = {(size_t) 256 << 20, nullptr, false};
        ggml_context * ctx = ggml_init(ip);
        // nome unico por caso (o registro dos livros e' por nome de tensor)
        char tn[32]; snprintf(tn, sizeof(tn), "caso%d.weight", a);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, tipo, K, N); ggml_set_name(w, tn);
        if (ggml_nbytes(w) != bin.size() || xs.size() != (size_t) 7 * K * 4) { fprintf(stderr, "tamanho %s: %zu != %zu\n", nome.c_str(), ggml_nbytes(w), bin.size()); return 1; }
        memcpy(w->data, bin.data(), bin.size());
        ggml_can_registrar(tn, (const int8_t *) liv.data(), M, esc);
        if (d8) { auto pal = ler(pref + ".pal"); ggml_can_registrar_d8(tn, (const uint16_t *) pal.data()); }

        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
        for (int i = 0; i < N; i++) { ((int32_t *) ids->data)[i] = i; }
        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * x7 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 7);
        memcpy(x1->data, xs.data(), (size_t) K * 4); memcpy(x7->data, xs.data(), xs.size());
        ggml_tensor * W = ggml_get_rows(ctx, w, ids), * y1 = ggml_mul_mat(ctx, w, x1), * y7 = ggml_mul_mat(ctx, w, x7);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, W); ggml_build_forward_expand(gf, y1); ggml_build_forward_expand(gf, y7);
        if (ggml_graph_compute_with_ctx(ctx, gf, nt) != GGML_STATUS_SUCCESS) { fprintf(stderr, "grafo %s\n", nome.c_str()); return 1; }
        grava(saida, W); grava(saida, y1); grava(saida, y7);

        // lote 1 tem de ser igual a coluna 0 do lote 7
        const bool lote = memcmp(y1->data, y7->data, (size_t) N * 4) == 0;
        double num = 0, den = 0; long naofin = 0;
        for (int c = 0; c < 7; c++) for (int r = 0; r < N; r++) {
            const float * wr = (const float *) W->data + (size_t) r * K;
            const float * xc = (const float *) x7->data + (size_t) c * K;
            double s = 0; for (int k = 0; k < K; k++) { s += (double) wr[k] * xc[k]; }
            const float yv = ((const float *) y7->data)[(size_t) c * N + r];
            naofin += !std::isfinite(yv);
            if (c == 0) { const double e = yv - s; num += e * e; den += s * s; }
        }
        printf("RES {\"caso\":\"%s\",\"N\":%d,\"K\":%d,\"M\":%d,\"d8\":%d,\"threads\":%d,\"lote1_igual_col0_lote7\":%s,\"nao_finitos\":%ld,\"erro_rel_col0_vs_double\":%.4e}\n",
               nome.c_str(), N, K, M, d8, nt, lote ? "true" : "false", naofin, std::sqrt(num / den));
        if (!lote || naofin) { fprintf(stderr, "FALHA %s\n", nome.c_str()); return 2; }
        total += N * 8;
        ggml_free(ctx);
    }
    fclose(saida);
    printf("RES {\"fim\":true,\"casos\":%d,\"saidas_de_mul_mat\":%ld,\"threads\":%d}\n", argc - 3, total, nt);
    return 0;
}
