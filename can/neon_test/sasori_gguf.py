import mmap, struct, numpy as np

TS = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


def _str(m, p):
    n = struct.unpack_from("<Q", m, p)[0]
    return bytes(m[p + 8:p + 8 + n]).decode("utf-8", "replace"), p + 8 + n


def _val(m, p, t):
    if t in TS:
        f, sz = TS[t]
        return struct.unpack_from(f, m, p)[0], p + sz
    if t == 8:
        return _str(m, p)
    if t == 9:
        et, n = struct.unpack_from("<IQ", m, p)
        p += 12
        start = p
        if et in TS:
            return ("arr", et, n, start), p + n * TS[et][1]
        for _ in range(n):
            _, p = _val(m, p, et)
        return ("arr", et, n, start), p
    raise ValueError(t)


def ler(path, with_header=False):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert bytes(m[:4]) == b"GGUF"
    ver, nt, nkv = struct.unpack_from("<IQQ", m, 4)
    p = 24
    kv, span, ordem = {}, {}, []
    for _ in range(nkv):
        ini = p
        k, p = _str(m, p)
        t = struct.unpack_from("<I", m, p)[0]
        p += 4
        v0 = p
        v, p = _val(m, p, t)
        kv[k] = (v, v0, t); span[k] = (ini, p); ordem.append(k)
    tens = {}
    for _ in range(nt):
        nome, p = _str(m, p)
        nd = struct.unpack_from("<I", m, p)[0]
        dims = struct.unpack_from(f"<{nd}Q", m, p + 4)
        p += 4 + 8 * nd
        ty, off = struct.unpack_from("<IQ", m, p)
        p += 12
        tens[nome] = dict(dims=tuple(int(x) for x in dims), tipo=ty, off=off)
    al = kv.get("general.alignment", (32,))[0]
    dados = (p + al - 1) // al * al
    cab = bytes(m[:p]) if with_header else None
    m.close(); f.close()
    return dict(kv=kv, span=span, ordem=ordem, tensores=tens, dados=dados, fim_info=p, alinhamento=al, versao=ver, n_kv=nkv,
                tamanho=__import__("os").path.getsize(path), cabecalho=cab)


def geom(tipo):
    return (4 if tipo in (44, 46) else 3), tipo in (46, 47)


def regiao(path, g, nome, modo="r+"):
    t = g["tensores"][nome]
    C, L = t["dims"]
    M, d8 = geom(t["tipo"])
    NP = 32 * M
    nsb = C // 512
    sbb = NP * 32 + (32 if d8 else 64)
    return np.memmap(path, dtype=np.uint8, mode=modo, offset=g["dados"] + t["off"], shape=(L // 32, nsb, sbb)), NP


def grade_d(path, g, bits):
    niv = 2 ** bits - 1
    nt = 0
    pior = 0.0
    for nome, t in g["tensores"].items():
        if t["tipo"] not in (44, 45):
            continue
        mm, NP = regiao(path, g, nome)
        dv = mm[:, :, NP * 32:].view(np.float16)
        ld = np.log2(dv.astype(np.float64))
        lo, hi = float(ld.min()), float(ld.max())
        passo = (hi - lo) / niv if hi > lo else 1.0
        cod = np.rint((ld - lo) / passo)
        dn = np.exp2(lo + cod * passo)
        pior = max(pior, float(np.abs(dn / dv.astype(np.float64) - 1).max()))
        dv[...] = dn.astype(np.float16)
        mm.flush(); del mm
        nt += 1
    return dict(tensores=nt, pior_erro_relativo_d=pior)


def _bf16_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def _f32_bf16(x):
    u = x.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def q8_alfa_beta(path, g):
    n = 0
    err = []
    for nome, t in g["tensores"].items():
        if not (nome.endswith("ssm_alpha.weight") or nome.endswith("ssm_beta.weight")):
            continue
        assert t["tipo"] == 30, (nome, t["tipo"])
        C, L = t["dims"]
        mm = np.memmap(path, dtype=np.uint16, mode="r+", offset=g["dados"] + t["off"], shape=(L, C))
        x = _bf16_f32(np.asarray(mm)).reshape(L, C // 32, 32)
        am = np.abs(x).max(-1, keepdims=True)
        d = (am / 127.0).astype(np.float16).astype(np.float32)
        q = np.rint(x / np.where(d == 0, 1, d)).clip(-127, 127)
        y = (q * d).astype(np.float32)
        err.append(float(((y - x) ** 2).sum() / (x ** 2).sum()))
        mm[...] = _f32_bf16(np.ascontiguousarray(y.reshape(L, C)))
        mm.flush(); del mm
        n += 1
    return dict(tensores=n, nmse_q8_medio=float(np.mean(err)))


def empacotar(K, D, M):
    K = K.astype(np.int64)
    D = D.astype(np.float16)
    L, ng = K.shape
    nsb = ng // 64
    NP = 32 * M
    assert L % 32 == 0
    dig = np.stack([(K >> (4 * (M - 1 - m))) & 15 for m in range(M)], -1)
    nib = dig.reshape(L, nsb, 64 * M).astype(np.uint8)
    by = (nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).astype(np.uint8)
    by = by.reshape(L // 32, 32, nsb, NP).transpose(0, 2, 3, 1)
    dd = D.reshape(L // 32, 32, nsb).transpose(0, 2, 1).copy().view(np.uint8)
    t = np.concatenate([by.reshape(L // 32, nsb, NP * 32), dd.reshape(L // 32, nsb, 64)], -1)
    return np.ascontiguousarray(t).reshape(L, nsb * (NP + 2))


def conferir_embedding(path, g, npz_ptq, passo=32768):
    z = np.load(npz_ptq)
    mm, NP = regiao(path, g, "token_embd.weight", "r")
    L = mm.shape[0] * 32
    ok = True
    for r0 in range(0, L, passo):
        pk = empacotar(z["K"][r0:r0 + passo], z["D"][r0:r0 + passo], 4).reshape(-1, mm.shape[1], mm.shape[2])
        ok &= bool(np.array_equal(pk[:, :, :NP * 32], mm[r0 // 32:(r0 + passo) // 32, :, :NP * 32]))
    return ok


def emb96(path, g, npz96, passo=32768):
    z = np.load(npz96)
    assert int(z["M"]) == 3
    mm, NP = regiao(path, g, "token_embd.weight")
    assert g["tensores"]["token_embd.weight"]["tipo"] == 44
    L = mm.shape[0] * 32
    assert z["K"].shape[0] == L, (z["K"].shape, L)
    for r0 in range(0, L, passo):
        K = (z["K"][r0:r0 + passo].astype(np.uint16) << 4)
        pk = empacotar(K, z["D"][r0:r0 + passo], 4).reshape(-1, mm.shape[1], mm.shape[2])
        mm[r0 // 32:(r0 + passo) // 32] = pk
    mm.flush(); del mm
    liv = np.concatenate([z["Ci"].reshape(-1), np.zeros(128, np.int8)]).astype(np.int8)
    v, off, t = g["kv"]["can.livros.token_embd.weight"]
    assert v[0] == "arr" and v[2] == 512, v
    with open(path, "r+b") as f:
        f.seek(v[3]); f.write(liv.tobytes())
        v2, off2, t2 = g["kv"]["can.escala.token_embd.weight"]
        assert t2 == 6
        f.seek(off2); f.write(struct.pack("<f", float(z["s"])))
    return dict(linhas=L)


def _livros(path, g, nome):
    t = g["tensores"][nome]
    M, _ = geom(t["tipo"])
    v, off, ty = g["kv"][f"can.livros.{nome}"]
    assert v[0] == "arr" and v[2] == M * 128
    with open(path, "rb") as f:
        f.seek(v[3]); Ci = np.frombuffer(f.read(M * 128), dtype=np.int8).reshape(M, 16, 8).copy()
    s = g["kv"][f"can.escala.{nome}"][0]
    return Ci, np.float32(s)


def _paleta(path, g, nome):
    v, off, ty = g["kv"][f"can.d8.{nome}"]
    assert v[0] == "arr" and v[2] == 256
    with open(path, "rb") as f:
        f.seek(v[3]); return np.frombuffer(f.read(512), dtype=np.float16).astype(np.float32)


def decodificar(path, g, nome):
    import torch
    mm, NP = regiao(path, g, nome, "r")
    t = g["tensores"][nome]
    C, L = t["dims"]
    M, d8 = geom(t["tipo"])
    nsb = C // 512
    Ci, s = _livros(path, g, nome)
    x = torch.from_numpy(np.ascontiguousarray(mm[:, :, :NP * 32]).reshape(L // 32, nsb, NP, 32))
    if d8:
        dd = _paleta(path, g, nome)[np.ascontiguousarray(mm[:, :, NP * 32:]).reshape(L // 32, nsb, 32)]
    else:
        dd = np.ascontiguousarray(mm[:, :, NP * 32:]).view(np.float16).reshape(L // 32, nsb, 32)
    x = x.permute(0, 3, 1, 2).reshape(L, nsb, NP)
    nib = torch.empty(L, nsb, 2 * NP, dtype=torch.uint8)
    nib[:, :, 0::2] = x & 15
    nib[:, :, 1::2] = x >> 4
    dig = nib.reshape(L, nsb * 64, M).long()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Cq = torch.from_numpy(Ci.astype(np.float32) * float(s)).to(dev)
    out = torch.empty(L, nsb * 64, 8, device=dev)
    for r0 in range(0, L, 4096):
        d_ = dig[r0:r0 + 4096].to(dev)
        v = sum(Cq[m][d_[..., m]] for m in range(M))
        out[r0:r0 + 4096] = v
    dv = torch.from_numpy(dd.astype(np.float32)).permute(0, 2, 1).reshape(L, nsb).to(dev)
    return (out.reshape(L, nsb, 64, 8) * dv[:, :, None, None]).reshape(L, C)


def patch96(path, g, nome, K, D, Ci, s, passo=32768):
    mm, NP = regiao(path, g, nome)
    L = mm.shape[0] * 32
    assert K.shape[0] == L and g["tensores"][nome]["tipo"] == 44
    for r0 in range(0, L, passo):
        pk = empacotar(K[r0:r0 + passo].astype(np.uint16) << 4, D[r0:r0 + passo], 4).reshape(-1, mm.shape[1], mm.shape[2])
        mm[r0 // 32:(r0 + passo) // 32] = pk
    mm.flush(); del mm
    liv = np.concatenate([Ci.reshape(-1), np.zeros(128, np.int8)]).astype(np.int8)
    v, off, t = g["kv"][f"can.livros.{nome}"]
    assert v[0] == "arr" and v[2] == 512
    with open(path, "r+b") as f:
        f.seek(v[3]); f.write(liv.tobytes())
        f.seek(g["kv"][f"can.escala.{nome}"][1]); f.write(struct.pack("<f", float(s)))


def patch_npz96(path, g, npz):
    z = np.load(npz)
    nomes = sorted({k[:-2] for k in z.files if k.endswith(".K")})
    for n in nomes:
        patch96(path, g, n, z[n + ".K"], z[n + ".D"], z[n + ".Ci"], z[n + ".s"])
    return dict(tensores=len(nomes))


GGML_Q8_0, GGML_BF16, GGML_F16 = 8, 30, 1


def paleta_d8(d):
    ld = np.log2(d.astype(np.float64))
    lo, hi = float(ld.min()), float(ld.max())
    passo = (hi - lo) / 255 if hi > lo else 1.0
    cod = np.clip(np.rint((ld - lo) / passo), 0, 255).astype(np.uint8)
    pal = np.exp2(lo + np.arange(256) * passo).astype(np.float16)
    return pal, cod


def empacotar_d8(K, cod, M):
    K = K.astype(np.int64)
    L, ng = K.shape
    nsb = ng // 64
    NP = 32 * M
    assert L % 32 == 0 and cod.shape == (L, nsb)
    dig = np.stack([(K >> (4 * (M - 1 - m))) & 15 for m in range(M)], -1)
    nib = dig.reshape(L, nsb, 64 * M).astype(np.uint8)
    by = (nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).astype(np.uint8)
    by = by.reshape(L // 32, 32, nsb, NP).transpose(0, 2, 3, 1)
    dd = np.ascontiguousarray(cod.reshape(L // 32, 32, nsb).transpose(0, 2, 1))
    t = np.concatenate([by.reshape(L // 32, nsb, NP * 32), dd], -1)
    return np.ascontiguousarray(t).reshape(L, nsb * (NP + 1))


def tamanho_tensor(tipo, dims):
    C, L = dims[0], (dims[1] if len(dims) > 1 else 1)
    if tipo in (44, 45, 46, 47):
        M, d8 = geom(tipo)
        return L * (C // 512) * (M * 32 + (1 if d8 else 2))
    if tipo == GGML_Q8_0:
        return L * (C // 32) * 34
    return {0: 4, GGML_F16: 2, GGML_BF16: 2}[tipo] * C * L


def _kv_str(k):
    b = k.encode()
    return struct.pack("<Q", len(b)) + b


def kv_array_int8(chave, v):
    return _kv_str(chave) + struct.pack("<IIQ", 9, 1, len(v)) + np.asarray(v, np.int8).tobytes()


def kv_array_u16(chave, v):
    return _kv_str(chave) + struct.pack("<IIQ", 9, 2, len(v)) + np.asarray(v, np.uint16).tobytes()


def kv_f32(chave, x):
    return _kv_str(chave) + struct.pack("<If", 6, float(x))


def _tinfo(nome, dims, tipo, off):
    return _kv_str(nome) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", tipo, off)


def q8_0_de_bf16(u16, L, C):
    x = _bf16_f32(u16).reshape(L, C // 32, 32)
    am = np.abs(x).max(-1)
    d = am / 127.0
    idv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    q = np.rint(x * idv[..., None]).clip(-127, 127).astype(np.int8)
    out = np.empty((L, C // 32, 34), np.uint8)
    out[:, :, :2] = d.astype(np.float16).view(np.uint8).reshape(L, C // 32, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.reshape(L, -1)


def converter_a6(entrada, emb_npz, mtp_npz, saida, log=print):
    import os
    g = ler(entrada)
    assert g["versao"] == 3
    T = sorted(g["tensores"].items(), key=lambda x: x[1]["off"])
    ze, zm = np.load(emb_npz), np.load(mtp_npz)
    mtp_nomes = {k[:-2] for k in zm.files if k.endswith(".K")}
    novo = []
    kv_subst, kv_novos = {}, []
    src = np.memmap(entrada, dtype=np.uint8, mode="r")
    for nome, t in T:
        dims, tipo, off = t["dims"], t["tipo"], g["dados"] + t["off"]
        C, L = dims[0], dims[1] if len(dims) > 1 else 1
        if tipo in (44, 45) or nome in mtp_nomes:
            if nome == "token_embd.weight" or nome in mtp_nomes:
                z = ze if nome == "token_embd.weight" else zm
                pre = "" if nome == "token_embd.weight" else nome
                K, D, Ci, s = (z["K"], z["D"], z["Ci"], z["s"]) if nome == "token_embd.weight" else (z[nome + ".K"], z[nome + ".D"], z[nome + ".Ci"], z[nome + ".s"])
                pal, cod = paleta_d8(D)
                prod = (lambda K=K, cod=cod: empacotar_d8(K, cod, 3).reshape(-1))
                kv_subst[f"can.livros.{nome}"] = kv_array_int8(f"can.livros.{nome}", Ci.reshape(-1))
                kv_subst[f"can.escala.{nome}"] = kv_f32(f"can.escala.{nome}", s)
                novo.append((nome, dims, 47, prod))
            else:
                M, _ = geom(tipo)
                nsb, NP = C // 512, 32 * M
                mm = np.memmap(entrada, dtype=np.uint8, mode="r", offset=off, shape=(L // 32, nsb, NP * 32 + 64))
                pal, cod = paleta_d8(np.ascontiguousarray(mm[:, :, NP * 32:]).view(np.float16))
                prod = (lambda mm=mm, NP=NP, cod=cod: np.concatenate([mm[:, :, :NP * 32], cod], -1).reshape(-1))
                novo.append((nome, dims, 46 if M == 4 else 47, prod))
            kv_novos.append(kv_array_u16(f"can.d8.{nome}", pal.view(np.uint16)))
        elif tipo == GGML_BF16 and (nome.endswith("ssm_alpha.weight") or nome.endswith("ssm_beta.weight")):
            prod = (lambda off=off, L=L, C=C: q8_0_de_bf16(np.frombuffer(src[off:off + 2 * L * C], np.uint16).reshape(L, C), L, C).reshape(-1))
            novo.append((nome, dims, GGML_Q8_0, prod))
        else:
            nb = tamanho_tensor(tipo, dims) if tipo in (0, GGML_F16, GGML_BF16) else None
            assert nb is not None, (nome, tipo)
            novo.append((nome, dims, tipo, (lambda off=off, nb=nb: src[off:off + nb])))
    return _escrever(g, novo, kv_subst, kv_novos, saida, entrada, log)


def _escrever(g, novo, kv_subst, kv_novos, saida, entrada, log):
    import os
    al = g["alinhamento"]
    with open(entrada, "rb") as f:
        raw = f.read(g["fim_info"])
    kvb = []
    for k in g["ordem"]:
        a, b = g["span"][k]
        kvb.append(kv_subst.get(k, raw[a:b]))
    kvb += kv_novos
    pad = lambda x: (x + al - 1) // al * al
    offs, pos = [], 0
    for nome, dims, tipo, prod in novo:
        offs.append(pos)
        pos = pad(pos + tamanho_tensor(tipo, dims))
    info = b"".join(_tinfo(n, d, t, o) for (n, d, t, _), o in zip(novo, offs))
    cab = b"GGUF" + struct.pack("<IQQ", 3, len(novo), len(kvb)) + b"".join(kvb) + info
    ini = pad(len(cab))
    with open(saida, "wb") as f:
        f.write(cab); f.write(b"\0" * (ini - len(cab)))
        for (nome, dims, tipo, prod), o in zip(novo, offs):
            assert f.tell() == ini + o
            dado = np.ascontiguousarray(prod())
            assert dado.nbytes == tamanho_tensor(tipo, dims), (nome, tipo, dado.nbytes, tamanho_tensor(tipo, dims))
            f.write(dado.tobytes())
            f.write(b"\0" * (pad(o + dado.nbytes) - o - dado.nbytes))
    log(f"A6 gravado: {os.path.getsize(saida)} B, {len(novo)} tensores")
    return os.path.getsize(saida)


def converter_f16(entrada, saida, log=print):
    import torch
    g = ler(entrada)
    T = sorted(g["tensores"].items(), key=lambda x: x[1]["off"])
    src = np.memmap(entrada, dtype=np.uint8, mode="r")
    novo = []
    for nome, t in T:
        dims, tipo, off = t["dims"], t["tipo"], g["dados"] + t["off"]
        if tipo in (44, 45, 46, 47):
            novo.append((nome, dims, GGML_F16, (lambda nome=nome: decodificar(entrada, g, nome).to(torch.float16).cpu().numpy().view(np.uint8).reshape(-1))))
        else:
            nb = {0: 4, GGML_F16: 2, GGML_BF16: 2}.get(tipo)
            nb = tamanho_tensor(tipo, dims)
            novo.append((nome, dims, tipo, (lambda off=off, nb=nb: src[off:off + nb])))
    g2 = dict(g)
    g2["ordem"] = [k for k in g["ordem"] if not k.startswith("can.")]
    return _escrever(g2, novo, {}, [], saida, entrada, log)
