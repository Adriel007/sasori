"""Casos do teste de paridade do kernel CAN (test_can_neon.cpp). Uso: prep_teste_neon.py PASTA_SAIDA

Tres familias: (1) fatias de tensores REAIS do GGUF Phi-3 CAN config-B, baixadas por faixa de bytes (cabecalho + ladrilhos);
(2) as mesmas fatias convertidas para os tipos D8 (indices reais, d na paleta do escritor); (3) dados aleatorios e casos
adversariais (saturacao do int16, empates de arredondamento, d subnormal em fp16).
Cada caso: .meta (N K M d8 escala), .bin, .liv (int8 M*128), .pal (256 x fp16, so d8), .x (7 colunas de K fp32).
"""
import os
import struct
import sys
import urllib.request

import numpy as np

import sasori_gguf as S

URL = ("https://huggingface.co/FardoX/Phi-3-mini-4k-instruct-Sasori-2bit-CPU/resolve/main/"
       "config-B/Phi-3-mini-4k-instruct-CAN-kd-B.gguf")
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TIPOS = {44: (4, 0), 45: (3, 0)}
REAIS = ["token_embd.weight", "output.weight", "blk.0.attn_qkv.weight", "blk.0.ffn_up.weight",
         "blk.15.ffn_down.weight", "blk.15.attn_output.weight", "blk.31.ffn_up.weight", "blk.31.attn_qkv.weight"]
NL = 8  # ladrilhos de 32 linhas por fatia


def faixa(a, n):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{a + n - 1}", "User-Agent": "gguf-slice"})
    r = urllib.request.urlopen(req, timeout=180)
    assert r.status == 206, r.status
    b = r.read()
    assert len(b) == n, (len(b), n)
    return b


def cabecalho():
    buf = faixa(0, 16 << 20)
    pos = 4
    assert buf[:4] == b"GGUF"

    def rd(f):
        nonlocal pos
        v = struct.unpack_from("<" + f, buf, pos)[0]
        pos += struct.calcsize(f)
        return v

    def rs():
        nonlocal pos
        n = rd("Q")
        s = buf[pos:pos + n].decode("utf-8", "replace")
        pos += n
        return s

    def val(t):
        nonlocal pos
        if t == 8:
            return rs()
        if t == 9:
            et, n = rd("I"), rd("Q")
            if et == 8:
                return [rs() for _ in range(n)]
            sz = struct.calcsize(FMT[et])
            raw = buf[pos:pos + n * sz]
            pos += n * sz
            return (et, raw)
        return rd(FMT[t])

    rd("I")
    nt, nkv = rd("Q"), rd("Q")
    kv = {}
    for _ in range(nkv):
        k = rs()
        kv[k] = val(rd("I"))
    ts = {}
    for _ in range(nt):
        nome = rs()
        nd = rd("I")
        ne = [rd("Q") for _ in range(nd)]
        tp, off = rd("I"), rd("Q")
        ts[nome] = (ne, tp, off)
    al = kv.get("general.alignment", 32)
    return kv, ts, (pos + al - 1) // al * al


def ativacoes(K, semente):
    """7 colunas: normal, normal minuscula, normal grande, zeros, um pico dominante, uns, inteiros pequenos."""
    g = np.random.default_rng(semente)
    x = np.zeros((7, K), np.float32)
    x[0] = g.standard_normal(K)
    x[1] = g.standard_normal(K) * 1e-6
    x[2] = g.standard_normal(K) * 1e4
    x[4] = g.standard_normal(K) * 0.01
    x[4, g.integers(0, K, max(1, K // 512))] = 300.0
    x[5] = 1.0
    x[6] = g.integers(-4, 5, K)
    return x


def grava(pasta, nome, N, K, M, d8, esc, dados, liv, pal, x):
    sbb = 32 * M * 32 + (32 if d8 else 64)
    assert len(dados) == N // 32 * (K // 512) * sbb, (nome, len(dados))
    assert len(liv) == M * 128 and x.shape == (7, K) and np.isfinite(x).all()
    p = os.path.join(pasta, nome)
    open(p + ".bin", "wb").write(bytes(dados))
    open(p + ".liv", "wb").write(bytes(liv))
    if d8:
        open(p + ".pal", "wb").write(pal.astype(np.float16).tobytes())
    open(p + ".x", "wb").write(x.astype(np.float32).tobytes())
    open(p + ".meta", "w").write(f"{N} {K} {M} {int(d8)} {float(esc):.9e}\n")
    print(f"caso {nome} N={N} K={K} M={M} d8={int(d8)}", flush=True)


def para_d8(dados, K, M):
    """troca os 64 B de d (fp16) de cada superbloco por 32 codigos na paleta; os indices ficam iguais."""
    NB = 32 * M * 32
    t = np.frombuffer(dados, np.uint8).reshape(-1, NB + 64)
    d = np.ascontiguousarray(t[:, NB:]).view(np.float16)
    assert (d > 0).all() and np.isfinite(d).all()
    pal, cod = S.paleta_d8(d)
    return np.ascontiguousarray(np.concatenate([t[:, :NB], cod.astype(np.uint8)], 1)).tobytes(), pal


def reais(pasta):
    kv, ts, ini = cabecalho()
    sem = 100
    for nome in REAIS:
        (K, N), tipo, off = ts[nome]
        M, _ = TIPOS[tipo]
        tb = (K // 512) * (32 * M * 32 + 64)
        et, raw = kv["can.livros." + nome]
        assert et == 1 and len(raw) == M * 128
        esc = kv["can.escala." + nome]
        for rotulo, l0 in (("ini", 0), ("meio", N // 64)):
            nl = min(NL, N // 32 - l0)
            dados = faixa(ini + off + l0 * tb, nl * tb)
            curto = nome.replace(".weight", "").replace(".", "_")
            x = ativacoes(K, sem)
            sem += 1
            grava(pasta, f"real_{curto}_{rotulo}", nl * 32, K, M, False, esc, dados, raw, None, x)
            d8, pal = para_d8(dados, K, M)
            grava(pasta, f"reald8_{curto}_{rotulo}", nl * 32, K, M, True, esc, d8, raw, pal, x)


def d_aleatorio(g, n):
    """fp16 finitos com sinal, expoentes variados, incluindo subnormais e zeros."""
    u = g.integers(0, 0x4A00, n).astype(np.uint16)          # ate ~12
    sub = g.random(n) < 0.05
    u[sub] = g.integers(0, 0x0400, int(sub.sum())).astype(np.uint16)
    u |= (g.integers(0, 2, n) << 15).astype(np.uint16)
    return u


def monta(g, N, K, M, d8):
    NB = 32 * M * 32
    n_sb = N // 32 * (K // 512)
    idx = g.integers(0, 256, (n_sb, NB)).astype(np.uint8)
    if d8:
        cauda = g.integers(0, 256, (n_sb, 32)).astype(np.uint8)
    else:
        cauda = d_aleatorio(g, n_sb * 32).reshape(n_sb, 32).view(np.uint8)
    return np.ascontiguousarray(np.concatenate([idx, cauda], 1)).tobytes()


def aleatorios(pasta):
    g = np.random.default_rng(7)
    formas = [(32, 512), (64, 1024), (160, 3072), (96, 8192), (32, 11264)]
    for M in (4, 3):
        for d8 in (False, True):
            tag = f"M{M}{'d8' if d8 else ''}"
            for i, (N, K) in enumerate(formas):
                liv = g.integers(-127, 128, M * 128).astype(np.int8).tobytes()
                pal = d_aleatorio(g, 256).view(np.float16) if d8 else None
                esc = float(np.float32(10.0 ** g.uniform(-4, 0)))
                grava(pasta, f"rnd_{tag}_{i}", N, K, M, d8, esc, monta(g, N, K, M, d8), liv, pal, ativacoes(K, 200 + i))
            N, K = 64, 1024
            x = np.ones((7, K), np.float32)
            x[1] = -1.0
            x[2] = 1e-3
            x[3] = 0.0
            x[4] = 3.0
            x[6] = -7.5
            for rot, v in (("satpos", 127), ("satneg", -127)):
                # todas as tabelas T8 saem +-127 -> soma por linha = +-2 * 32M * 127 (o maximo do acumulador int16)
                liv = np.full(M * 128, v, np.int8).tobytes()
                pal = d_aleatorio(g, 256).view(np.float16) if d8 else None
                grava(pasta, f"adv_{rot}_{tag}", N, K, M, d8, 1.0, monta(g, N, K, M, d8), liv, pal, x)
            # empates: com x = e0 + e1 por grupo, max|Tf| = 254 e Tf * 127/254 = Tf/2 cai em n + 0,5 quando Tf e' impar
            liv = g.integers(-60, 61, M * 128).astype(np.int8)
            liv[0] = 127
            liv[1] = 127
            x = np.zeros((7, K), np.float32)
            for c in range(7):
                x[c, 0::8] = 1.0
                x[c, 1::8] = 1.0
            x[1] = -x[1]
            pal = d_aleatorio(g, 256).view(np.float16) if d8 else None
            grava(pasta, f"adv_empate_{tag}", N, K, M, d8, 1.0, monta(g, N, K, M, d8), liv.tobytes(), pal, x)


if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    reais(sys.argv[1])
    aleatorios(sys.argv[1])
