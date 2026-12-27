#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""moe-scanner: reads the GGUF files of a model WITHOUT loading it in an engine and measures the weights.

Three measures, all taken from the file alone (CPU, numpy):

  1. What each expert writes. D is the matrix that writes into the inner space (ffn_down_exps, d x m).
       G = D^T D,  eigenvalues l1 >= l2 >= ...
       stable rank     r = ||D||_F^2 / l1                 (how many directions matter in the write)
       effective rank  e = exp(-sum p_i ln p_i), p_i = l_i / sum l
       write direction u_i = D v_i / sqrt(l_i)            (v_i = eigenvector of G)
  2. Lexical signature. O is the output matrix (vocabulary x d).
       s = O u_i ;  keeps the N tokens with the highest and the lowest value (both poles; the sign of u_i is arbitrary).
       Assumption: the write is seen straight through the output matrix, ignoring the layers and the norm in between.
  3. Router geometry. R is the key matrix (ffn_gate_inp, experts x d).
       cosine between keys, nearest neighbor of each one, effective rank of R.

Two more relations, for free with what is already computed:
       |cos(u1_e, u1_nb)| with nb = key neighbor: do experts competing for the same choice write in the same direction?
       nearest neighbor by the write itself.
Weight distribution of each expert (same read): kurtosis, percentiles of |w|, share beyond 3, 4 and 6 deviations,
       peak ratio (max|w| / median|w|), row peak and column peak.
Outliers: robust z of each measure inside the layer, (x - median) / (1.4826 * median absolute deviation).
Simulated quantization (same read): signal/noise in dB = 10 log10(sum w^2 / sum (w - w')^2), with w' the weight
       rounded to INT8 per row, INT4 per group of 128 and FP8 (e4m3). It measures how well the weight in the file
       takes ANOTHER quantization; it does not measure the damage of the quantization the file already has.
Checksum: SHA-256 of each source file, stored with the scan (sources.json).

Usage:
  moe_scanner.py scan MODEL-00001-of-00004.gguf [--out FOLDER] [--processes 8] [--threads 2] [--chunk 32]
                                                [--directions 3] [--tokens 20] [--layers 0,1,2] [--redo] [--no-hash]
  moe_scanner.py show FOLDER                         table per layer
  moe_scanner.py show FOLDER --layer 12 --expert 345 card of one expert
  moe_scanner.py show FOLDER --word " July"          experts that have a word among their most written ones
  moe_scanner.py show FOLDER --dist                  weight distribution per layer
  moe_scanner.py show FOLDER --outliers [30]         experts furthest from the pattern of their own layer
  moe_scanner.py show FOLDER --quant                 signal/noise of the simulated quantization per layer
  moe_scanner.py panel FOLDER [--measure NAME]       layer x expert images (FOLDER/panels/*.png)
  moe_scanner.py check FOLDER [--n 5] [--hash]       recomputes a few experts directly and compares;
                                                     --hash redoes the SHA-256 of the files and says if they changed

Resumes where it stopped: each finished layer becomes a file, renamed into place at the end.
"""
import argparse
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np

try:
    import resource
except ImportError:                                   # no peak memory reading outside Linux
    resource = None

VERSION = 1
WRITE = ('ffn_down_exps', 'ffn_down')               # 3D (experts) or 2D (dense model)
SHARED = 'ffn_down_shexp'
ROUTER = 'ffn_gate_inp'
OUTPUT = ('output.weight', 'token_embd.weight')


def _open(path, mode='r'):
    return open(path, mode, encoding='utf-8')


# ---------------------------------------------------------------- reading the GGUF

def _parts(files):
    """One part of a split file brings the others along."""
    every = []
    for a in files:
        matched = sorted(glob.glob(a)) or [a]
        for x in matched:
            m = re.search(r'-(\d{5})-of-(\d{5})\.gguf$', x)
            if m:
                every += sorted(glob.glob(x[:m.start()] + '-' + '?' * 5 + '-of-' + m.group(2) + '.gguf'))
            else:
                every.append(x)
    seen, out = set(), []
    for x in every:
        r = os.path.realpath(x)
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def gguf_index(files):
    """Reads only the headers: where each tensor is, its type and its dimensions."""
    from gguf import GGUFReader
    tens, meta, tok = {}, {}, None
    for a in files:
        r = GGUFReader(a)
        for k, f in r.fields.items():
            if k in ('general.architecture', 'general.name', 'tokenizer.ggml.model'):
                meta[k] = bytes(f.parts[f.data[0]]).decode('utf-8', 'replace')
            elif k.split('.')[-1] in ('block_count', 'embedding_length', 'expert_count', 'expert_used_count'):
                meta[k.split('.')[-1]] = int(f.parts[f.data[0]][0])
        if 'tokenizer.ggml.tokens' in r.fields:
            tok = a
        for t in r.tensors:
            tens[t.name] = {'name': t.name, 'file': a, 'pos': int(t.data_offset), 'bytes': int(t.n_bytes),
                            'type': t.tensor_type.name, 'qt': int(t.tensor_type),
                            'dims': [int(x) for x in t.data.shape], 'dt': str(t.data.dtype)}
    return tens, meta, tok


def read_tensor(t, i=None, j=None):
    """Tensor weights as F32, straight from disk. With i, j: only slices i..j of the first axis."""
    from gguf import quants, GGMLQuantizationType
    d = np.memmap(t['file'], dtype=np.dtype(t['dt']), mode='r', offset=t['pos'], shape=tuple(t['dims']))
    if i is not None:
        d = d[i:j]
    if t['type'] == 'F32':
        return np.array(d, dtype=np.float32)
    return np.ascontiguousarray(quants.dequantize(np.asarray(d), GGMLQuantizationType(t['qt'])), dtype=np.float32)


def _tokens(file, tok_model):
    from gguf import GGUFReader
    f = GGUFReader(file).fields['tokenizer.ggml.tokens']
    raw = [bytes(f.parts[i]).decode('utf-8', 'replace') for i in f.data]
    if tok_model != 'gpt2':
        return raw
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))   # BPE byte table
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    back = {chr(c): b for b, c in zip(bs, cs)}
    out = []
    for s in raw:
        try:
            out.append(bytes(back[ch] for ch in s).decode('utf-8', 'replace'))
        except KeyError:
            out.append(s)
    return out


def _plan(tens):
    lays = {}
    for n, t in tens.items():
        m = re.match(r'blk\.(\d+)\.(.+?)\.weight$', n)
        if not m:
            continue
        L, f = int(m.group(1)), m.group(2)
        c = lays.setdefault(L, {})
        if f == WRITE[0] or (f == WRITE[1] and 'write' not in c):
            c['write'] = t
        elif f == SHARED:
            c['shared'] = t
        elif f == ROUTER:
            c['router'] = t
    return {L: c for L, c in sorted(lays.items()) if 'write' in c}


# ---------------------------------------------------------------- 1 write

def _as_write(X, d):
    """Arrange the matrices as (c, d, m): rows in the inner space."""
    if X.ndim == 2:
        X = X[None]
    if X.shape[1] != d and X.shape[2] == d:
        X = np.ascontiguousarray(X.transpose(0, 2, 1))
    return X


def spectrum(D, k):
    """D (c, d, m). Returns norm, stable rank, effective rank, share of the energy in the first 8 directions
    and the first k write directions (c, k, d)."""
    c, d, m = D.shape
    small = m <= d
    G = np.matmul(D.transpose(0, 2, 1), D) if small else np.matmul(D, D.transpose(0, 2, 1))
    fro2 = np.maximum(np.einsum('cii->c', G, dtype=np.float64), 1e-30)
    lam, V = np.linalg.eigh(G)
    lam = np.maximum(lam[:, ::-1], 0.0).astype(np.float64)
    V = np.ascontiguousarray(V[:, :, ::-1][:, :, :k])
    p = lam / np.maximum(lam.sum(1), 1e-30)[:, None]
    H = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum(1)
    if small:
        U = np.matmul(D, V) / np.sqrt(np.maximum(lam[:, None, :k], 1e-30)).astype(np.float32)
    else:
        U = V
    e8 = np.zeros((c, 8), np.float32)
    e8[:, :min(8, p.shape[1])] = p[:, :8]
    U = np.ascontiguousarray(U.transpose(0, 2, 1))                   # (c, k, d)
    top = np.take_along_axis(U, np.abs(U).argmax(2)[:, :, None], 2)
    U *= np.where(top < 0, -1.0, 1.0).astype(U.dtype)              # fixed sign: the largest component is positive
    empty = lam[:, 0] <= 0                                           # matrix with no energy: no direction, the ranks are 0
    U[empty] = 0.0                                                   # and no write direction either, in both orientations
    return {'norm': np.where(empty, 0.0, np.sqrt(fro2)).astype(np.float32),
            'stable': np.where(empty, 0.0, fro2 / np.maximum(lam[:, 0], 1e-30)).astype(np.float32),
            'effective': np.where(empty, 0.0, np.exp(H)).astype(np.float32), 'energy': e8, 'u': U}


def dist(D):
    """Distribution of the weights of each write matrix, D (c, d, m).
       kurtosis = m4/m2^2 - 3;  beyond_k = share of the weights with |w - mean| > k deviations;
       p50, p99, p9999 = percentiles of |w|;  peak_ratio = max|w| / p50;
       row_peak = max(a) / median(a), a_i = max_j |w_ij|  (one channel dominating the scale); same for col_peak."""
    c = D.shape[0]
    X = D.reshape(c, -1)
    n = X.shape[1]
    med = X.mean(1, dtype=np.float64)
    Z = X - med[:, None].astype(np.float32)
    A = np.abs(Z)
    np.square(Z, out=Z)
    m2 = Z.sum(1, dtype=np.float64) / n
    m4 = np.einsum('ij,ij->i', Z, Z, dtype=np.float64) / n
    del Z
    sd = np.sqrt(m2)
    beyond = [(A > (k * sd)[:, None].astype(np.float32)).mean(1).astype(np.float32) for k in (3, 4, 6)]
    np.abs(X, out=A)
    q = np.percentile(A, [50, 99, 99.99], axis=1)
    A3 = A.reshape(D.shape)
    al, ac = A3.max(2), A3.max(1)
    absmax = al.max(1)
    return {'mean': med.astype(np.float32), 'std': sd.astype(np.float32),
            'kurtosis': (m4 / np.maximum(m2 * m2, 1e-60) - 3.0).astype(np.float32),
            'beyond3': beyond[0], 'beyond4': beyond[1], 'beyond6': beyond[2],
            'p50': q[0].astype(np.float32), 'p99': q[1].astype(np.float32), 'p9999': q[2].astype(np.float32),
            'absmax': absmax.astype(np.float32), 'peak_ratio': (absmax / np.maximum(q[0], 1e-30)).astype(np.float32),
            'row_peak': (absmax / np.maximum(np.median(al, 1), 1e-30)).astype(np.float32),
            'col_peak': (absmax / np.maximum(np.median(ac, 1), 1e-30)).astype(np.float32)}


def quant(D):
    """Simulated quantization of each write matrix, D (c, d, m). Returns signal/noise in dB (300 = no error).
       INT8: per row, step = max|w| / 127.   INT4: per group of 128 in the row, step = max|w| / 7.
       FP8 e4m3: one scale per matrix (max|w| -> 448), 3 mantissa bits, exponents from 2^-6 to 2^8."""
    c, d, m = D.shape
    signal = np.maximum(np.einsum('cij,cij->c', D, D, dtype=np.float64), 1e-300)
    A = np.abs(D)

    def db(Q):
        Q -= D
        err = np.einsum('cij,cij->c', Q, Q, dtype=np.float64)
        return np.where(err > 0, 10 * np.log10(signal / np.maximum(err, 1e-300)), 300.0).astype(np.float32)

    def snap(step, limit):
        step = np.where(step > 0, step, 1.0).astype(np.float32)
        Q = np.rint(D / step)
        np.clip(Q, -limit, limit, out=Q)
        Q *= step
        return Q

    r = {'sqnr_int8': db(snap(A.max(2, keepdims=True) / 127.0, 127))}
    if m % 128 == 0:
        p4 = A.reshape(c, d, m // 128, 128).max(3, keepdims=True) / 7.0
        r['sqnr_int4'] = db(snap(np.repeat(p4, 128, 3).reshape(c, d, m), 7))
        del p4
    else:
        r['sqnr_int4'] = np.full(c, np.nan, np.float32)
    scale = A.reshape(c, -1).max(1) / 448.0
    scale = np.where(scale > 0, scale, 1.0).astype(np.float32)[:, None, None]
    np.divide(A, scale, out=A)
    _, ex = np.frexp(A)
    step = np.ldexp(np.float32(1.0), np.clip(ex - 1, -6, 8) - 3)
    del ex
    np.divide(A, step, out=A)
    np.rint(A, out=A)
    A *= step
    del step
    np.minimum(A, 448.0, out=A)
    A *= scale
    r['sqnr_fp8'] = db(np.copysign(A, D))
    return r


def _file(out, stage, L):
    return os.path.join(out, '%s_%02d.npz' % (stage, L))


def _save(path, **data):
    tmp = path + '.part'
    with open(tmp, 'wb') as f:
        np.savez(f, **data)
    os.replace(tmp, path)


def _layer_job(arg):
    L, c, d, k, chunk, out = arg
    t0 = time.time()
    te = c['write']
    n = te['dims'][0] if len(te['dims']) == 3 else 1
    tasks = [(q, f) for q, f in (('write', lambda D: spectrum(D, k)), ('dist', dist), ('quant', quant))
              if not os.path.exists(_file(out, q, L))]
    gather = {q: {} for q, _ in tasks}
    for i in range(0, n, chunk):
        X = read_tensor(te, i, min(n, i + chunk)) if len(te['dims']) == 3 else read_tensor(te)
        D = _as_write(X, d)
        for q, f in tasks:
            for name, v in f(D).items():
                gather[q].setdefault(name, []).append(v)
        del X, D
    data = {q: {name: np.concatenate(v) for name, v in jj.items()} for q, jj in gather.items()}
    if 'shared' in c:
        D = _as_write(read_tensor(c['shared']), d)
        for q, f in tasks:
            for name, v in f(D).items():
                data[q]['c_' + name] = v
    for q, dd in data.items():
        for name in ('u', 'c_u'):
            if name in dd:
                dd[name] = dd[name].astype(np.float16)
        _save(_file(out, q, L), **dd)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0
    return L, time.time() - t0, peak


def stage_write(plan, d, out, a):
    todo = [L for L in plan if not all(os.path.exists(_file(out, q, L)) for q in ('write', 'dist', 'quant'))]
    if not todo:
        return 0.0, 0.0
    t0, peak = time.time(), 0.0
    before = {v: os.environ.get(v) for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
    for v in before:
        os.environ[v] = str(a.threads)                 # child processes start with few BLAS threads each
    try:
        jobs = [(L, plan[L], d, a.directions, a.chunk, out) for L in todo]
        with mp.get_context('spawn').Pool(min(a.processes, len(todo))) as p:
            for k, (L, secs, pc) in enumerate(p.imap_unordered(_layer_job, jobs)):
                peak = max(peak, pc)
                print('  weights: layer %d done in %.1f s (%d of %d; peak %.1f GB in the process)'
                      % (L, secs, k + 1, len(todo), pc / 1024), flush=True)
    finally:
        for v, x in before.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x
    return time.time() - t0, peak


# ---------------------------------------------------------------- 3 router

def stage_router(plan, d, out):
    lays = [L for L in plan if 'router' in plan[L]]
    if not lays or os.path.exists(os.path.join(out, 'router.npz')):
        return 0.0
    t0 = time.time()
    nb, cs, n05, norms, eff, stab, keys = [], [], [], [], [], [], []
    for L in lays:
        R = read_tensor(plan[L]['router'])
        if R.shape[1] != d and R.shape[0] == d:
            R = np.ascontiguousarray(R.T)
        nr = np.linalg.norm(R, axis=1)
        Rn = R / np.maximum(nr, 1e-30)[:, None]
        keys.append(Rn)
        C = Rn @ Rn.T
        np.fill_diagonal(C, -2.0)
        nb.append(C.argmax(1).astype(np.int32))
        cs.append(C.max(1).astype(np.float32))
        n05.append((C > 0.5).sum(1).astype(np.int32))
        norms.append(nr.astype(np.float32))
        sv2 = np.linalg.svd(R.astype(np.float64), compute_uv=False) ** 2
        p = sv2 / sv2.sum()
        eff.append(float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())))
        stab.append(float(sv2.sum() / sv2[0]))
    # across layers: the key of expert e in layer i against the key of the SAME index e in layer j
    n = len(lays)
    med, f05 = np.eye(n, dtype=np.float32), np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            if keys[i].shape == keys[j].shape:
                c = np.einsum('ed,ed->e', keys[i], keys[j])
                med[i, j] = med[j, i] = np.median(c)
                f05[i, j] = f05[j, i] = np.mean(c > 0.5)
            else:
                med[i, j] = med[j, i] = f05[i, j] = f05[j, i] = np.nan
    _save(os.path.join(out, 'router.npz'), layers=np.array(lays), nb=np.array(nb), cos=np.array(cs),
           n05=np.array(n05), norm=np.array(norms), effective=np.array(eff), stable=np.array(stab),
           across_median=med, across_above_05=f05)
    return time.time() - t0


# ---------------------------------------------------------------- 2 lexical signature

def _output_matrix(tens, d):
    for n in OUTPUT:
        if n in tens:
            O = read_tensor(tens[n])
            return (O if O.shape[1] == d else np.ascontiguousarray(O.T)), n
    raise SystemExit('output matrix not found (%s)' % ' or '.join(OUTPUT))


def _poles(S, n):
    """For each row of S: the n largest and the n smallest, in order."""
    V = S.shape[1]
    idx = np.argpartition(S, (n - 1, V - n), axis=1)
    neg, pos = idx[:, :n], idx[:, V - n:]
    vneg, vpos = np.take_along_axis(S, neg, 1), np.take_along_axis(S, pos, 1)
    o1, o2 = np.argsort(vneg, 1), np.argsort(-vpos, 1)
    return (np.take_along_axis(pos, o2, 1), np.take_along_axis(vpos, o2, 1),
            np.take_along_axis(neg, o1, 1), np.take_along_axis(vneg, o1, 1))


def stage_lexicon(plan, tens, d, out, a):
    todo = [L for L in plan if not os.path.exists(_file(out, 'lexicon', L))]
    if not todo:
        return 0.0
    t0 = time.time()
    O, name = _output_matrix(tens, d)
    print('  lexicon: output matrix %s read, %d tokens (%.1f s)' % (name, O.shape[0], time.time() - t0), flush=True)
    ctl = os.path.join(out, 'lexicon_control.npz')
    if not os.path.exists(ctl):                                      # control: the same computation with random directions
        Uc = np.random.default_rng(7).standard_normal((512, d)).astype(np.float32)
        Uc /= np.linalg.norm(Uc, axis=1)[:, None]
        S = np.dot(Uc, O.T)
        m, s = S.mean(1), S.std(1)
        _save(ctl, z=np.maximum((S.max(1) - m) / s, (m - S.min(1)) / s).astype(np.float32))
        del S
    for k, L in enumerate(todo):
        t1 = time.time()
        z = np.load(_file(out, 'write', L))
        groups = [z['u']] + ([z['c_u']] if 'c_u' in z.files else [])
        outs = []
        for U in groups:                                             # (c, k, d)
            c, kk, _ = U.shape
            pos = np.empty((c, kk, a.tokens), np.int32)
            neg = np.empty((c, kk, a.tokens), np.int32)
            vpos = np.empty((c, kk, a.tokens), np.float32)
            vneg = np.empty((c, kk, a.tokens), np.float32)
            med = np.empty((c, kk), np.float32)
            sd = np.empty((c, kk), np.float32)
            for i in range(kk):
                S = np.dot(np.ascontiguousarray(U[:, i, :], dtype=np.float32), O.T)   # (c, vocabulary)
                med[:, i], sd[:, i] = S.mean(1), S.std(1)
                pos[:, i], vpos[:, i], neg[:, i], vneg[:, i] = _poles(S, a.tokens)
                del S
            safe = np.maximum(sd, 1e-30)
            zt = np.maximum((vpos[:, :, 0] - med) / safe, (med - vneg[:, :, 0]) / safe)   # most extreme token, in deviations
            outs.append((pos, vpos, neg, vneg, med, sd, zt))
        data = dict(zip(('pos', 'vpos', 'neg', 'vneg', 'mean', 'std', 'ztop'), outs[0]))
        if len(outs) > 1:
            data.update(zip(('c_pos', 'c_vpos', 'c_neg', 'c_vneg', 'c_mean', 'c_std', 'c_ztop'), outs[1]))
        _save(_file(out, 'lexicon', L), **data)
        print('  lexicon: layer %d done in %.1f s (%d of %d)' % (L, time.time() - t1, k + 1, len(todo)), flush=True)
    return time.time() - t0


# ---------------------------------------------------------------- relations and summary

def stage_relations(plan, out):
    t0 = time.time()
    rot = np.load(os.path.join(out, 'router.npz')) if os.path.exists(os.path.join(out, 'router.npz')) else None
    at = {int(L): i for i, L in enumerate(rot['layers'])} if rot is not None else {}
    lays, wkey, wmax, wnb, wrand = [], [], [], [], []
    rng = np.random.default_rng(11)
    for L in plan:
        u = np.load(_file(out, 'write', L))['u'][:, 0, :].astype(np.float32)
        c = len(u)
        if c < 3:
            continue
        A = np.abs(u @ u.T)
        np.fill_diagonal(A, -1.0)
        lays.append(L)
        wmax.append(A.max(1).astype(np.float32))
        wnb.append(A.argmax(1).astype(np.int32))
        per = rng.permutation(c)
        wrand.append(np.abs(np.einsum('ij,ij->i', u[per], u[np.roll(per, 1)])).astype(np.float32))
        if L in at:
            wkey.append(A[np.arange(c), rot['nb'][at[L]]].astype(np.float32))
        else:
            wkey.append(np.full(c, np.nan, np.float32))
    if lays:
        _save(os.path.join(out, 'relations.npz'), layers=np.array(lays), write_key_nb=np.array(wkey),
               write_max=np.array(wmax), write_nb=np.array(wnb), write_random=np.array(wrand))
    return time.time() - t0


def _r(x, n=3):
    x = float(x)
    return None if math.isnan(x) else round(x, n)


def summary(plan, out):
    rot = np.load(os.path.join(out, 'router.npz')) if os.path.exists(os.path.join(out, 'router.npz')) else None
    rel = np.load(os.path.join(out, 'relations.npz')) if os.path.exists(os.path.join(out, 'relations.npz')) else None
    oro = {int(L): i for i, L in enumerate(rot['layers'])} if rot is not None else {}
    ore = {int(L): i for i, L in enumerate(rel['layers'])} if rel is not None else {}
    ctl = os.path.join(out, 'lexicon_control.npz')
    cut = float(np.percentile(np.load(ctl)['z'], 95)) if os.path.exists(ctl) else None
    rows = []
    for L in plan:
        z = np.load(_file(out, 'write', L))
        e = z['energy']
        x = {'layer': L, 'type': plan[L]['write']['type'], 'experts': int(len(z['stable'])),
             'stable_rank': _r(np.median(z['stable']), 2), 'stable_rank_p10': _r(np.percentile(z['stable'], 10), 2),
             'stable_rank_p90': _r(np.percentile(z['stable'], 90), 2), 'effective_rank': _r(np.median(z['effective']), 1),
             'norm': _r(np.median(z['norm'])), 'energy1': _r(100 * np.median(e[:, 0]), 2),
             'sigma2_sigma1': _r(np.median(np.sqrt(e[:, 1] / np.maximum(e[:, 0], 1e-30))))}
        if os.path.exists(_file(out, 'dist', L)):
            f = np.load(_file(out, 'dist', L))
            x.update(kurtosis=_r(np.median(f['kurtosis'])), peak_ratio=_r(np.median(f['peak_ratio']), 1), p99_p50=_r(np.median(f['p99'] / f['p50']), 2),
                     row_peak=_r(np.median(f['row_peak']), 2), col_peak=_r(np.median(f['col_peak']), 2),
                     beyond4=_r(1e6 * np.median(f['beyond4']), 1), std=_r(np.median(f['std']), 5))
        if os.path.exists(_file(out, 'quant', L)):
            q = np.load(_file(out, 'quant', L))
            for name in ('int8', 'int4', 'fp8'):
                v = q['sqnr_' + name]
                x['sqnr_' + name] = _r(np.nanmedian(v), 2)
                x['sqnr_' + name + '_p05'] = _r(np.nanpercentile(v, 5), 2)
        if cut is not None and os.path.exists(_file(out, 'lexicon', L)):
            zt = np.load(_file(out, 'lexicon', L))['ztop'][:, 0]
            x.update(lexicon_z=_r(np.median(zt), 2), lexicon_z_control_p95=_r(cut, 2), lexicon_above_random=_r(100 * np.mean(zt > cut), 1))
        if 'c_stable' in z.files:
            x.update(shared_stable_rank=_r(z['c_stable'][0], 2), shared_effective_rank=_r(z['c_effective'][0], 1),
                     shared_norm=_r(z['c_norm'][0]))
        if L in oro:
            i = oro[L]
            x.update(router_effective_rank=_r(rot['effective'][i], 1), router_stable_rank=_r(rot['stable'][i], 2),
                     key_cos_neighbor=_r(np.median(rot['cos'][i])), key_cos_above_05=_r(100 * np.mean(rot['cos'][i] > 0.5), 1),
                     key_norm=_r(np.median(rot['norm'][i])))
        if L in ore:
            i = ore[L]
            x.update(write_of_key_neighbor=_r(np.nanmedian(rel['write_key_nb'][i])) if L in oro else None,
                     write_closest=_r(np.median(rel['write_max'][i])), write_random=_r(np.median(rel['write_random'][i])))
        rows.append(x)
    return rows


# ---------------------------------------------------------------- commands

def _sha256(file):
    h = hashlib.sha256()
    buf = bytearray(1 << 24)
    with open(file, 'rb', buffering=0) as f:
        while True:
            n = f.readinto(buf)
            if not n:
                break
            h.update(memoryview(buf)[:n])
    return h.hexdigest()


def stage_hash(files, out, redo=False):
    """SHA-256 of each source file. Reuses the stored one if the size and date of the file did not change."""
    from concurrent.futures import ThreadPoolExecutor
    p = os.path.join(out, 'sources.json')
    old = {x['path']: x for x in json.load(_open(p))} if os.path.exists(p) and not redo else {}
    t0 = time.time()

    def one(a):
        st, v = os.stat(a), old.get(a)
        if v and v['bytes'] == st.st_size and v['mtime_ns'] == st.st_mtime_ns:
            return v
        return {'file': os.path.basename(a), 'path': a, 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns,
                'sha256': _sha256(a), 'when': time.strftime('%Y-%m-%d %H:%M')}
    with ThreadPoolExecutor(4) as ex:
        sources = list(ex.map(one, files))
    json.dump(sources, _open(p + '.part', 'w'), ensure_ascii=False, indent=1)
    os.replace(p + '.part', p)
    return sources, time.time() - t0


def _identity(files, a):
    base = [[os.path.basename(x), os.path.getsize(x), os.stat(x).st_mtime_ns] for x in files]
    cfg = {'version': VERSION, 'directions': a.directions, 'tokens': a.tokens}
    return hashlib.sha1(json.dumps([base, cfg], sort_keys=True).encode()).hexdigest()[:16], base, cfg


def cmd_scan(a):
    files = _parts(a.files)
    if not files or not all(os.path.isfile(x) for x in files):
        raise SystemExit('file not found: %s' % ', '.join(a.files))
    t0 = time.time()
    tens, meta, tok_file = gguf_index(files)
    d = meta.get('embedding_length')
    for n in OUTPUT:
        if n in tens:
            d = d or min(tens[n]['dims'][0], tens[n]['dims'][-1])
    plan = _plan(tens)
    if a.layers:
        wanted = {int(x) for x in a.layers.split(',')}
        plan = {L: c for L, c in plan.items() if L in wanted}
    if not plan or not d:
        raise SystemExit('no write matrices (%s) found in this file' % ', '.join(WRITE))
    name = re.sub(r'[^a-z0-9]+', '-', (meta.get('general.name') or os.path.basename(files[0])).lower()).strip('-')
    out = a.out or os.path.join('scans', name)
    os.makedirs(out, exist_ok=True)
    ident, base, cfg = _identity(files, a)
    ind = os.path.join(out, 'index.json')
    if os.path.exists(ind) and not a.redo:
        old = json.load(_open(ind))
        if old.get('identity') != ident:
            raise SystemExit('folder %s holds the scan of another file or of other settings; '
                             'use --out OTHER or --redo' % out)
    if a.redo:
        for f in glob.glob(os.path.join(out, '*.npz')):
            os.remove(f)
    gb = sum(c['write']['bytes'] for c in plan.values()) / 1e9
    print('%s: %d layers, inner size %d, %.1f GB of write matrices; headers in %.1f s'
          % (meta.get('general.name', name), len(plan), d, gb, time.time() - t0), flush=True)
    times = {'headers': round(time.time() - t0, 1)}
    times['router'] = round(stage_router(plan, d, out), 1)
    print('  router: %.1f s' % times['router'], flush=True)
    secs, peak = stage_write(plan, d, out, a)
    times['write'] = round(secs, 1)
    times['lexicon'] = round(stage_lexicon(plan, tens, d, out, a), 1)
    times['relations'] = round(stage_relations(plan, out), 1)
    sources = None
    if not a.no_hash:
        sources, secs = stage_hash(files, out)
        times['hash'] = round(secs, 1)
        print('  checksum (SHA-256) of %d files, %.1f GB: %.0f s'
              % (len(sources), sum(x['bytes'] for x in sources) / 1e9, secs), flush=True)
    if tok_file and not os.path.exists(os.path.join(out, 'tokens.json')):
        json.dump(_tokens(tok_file, meta.get('tokenizer.ggml.model')), _open(os.path.join(out, 'tokens.json'), 'w'), ensure_ascii=False)
    rows = summary(plan, out)
    times['total'] = round(time.time() - t0, 1)
    json.dump({'version': VERSION, 'identity': ident, 'files': base, 'paths': files, 'config': cfg, 'model': meta,
               'inner_size': d, 'layers': sorted(plan), 'times_s': times, 'peak_gb_per_process': round(peak / 1024, 2),
               'when': time.strftime('%Y-%m-%d %H:%M'), 'sources': sources, 'tensors': {L: {q: c[q]['name'] for q in c} for L, c in plan.items()}},
              _open(ind + '.part', 'w'), ensure_ascii=False, indent=1)
    os.replace(ind + '.part', ind)
    json.dump(rows, _open(os.path.join(out, 'summary.json'), 'w'), ensure_ascii=False, indent=1)
    print('done in %.0f s: %s' % (times['total'], os.path.abspath(out)), flush=True)
    print('  ' + ', '.join('%s %.0f s' % (q, v) for q, v in times.items() if q != 'total'), flush=True)


def _fmt(x, n=2):
    return '-' if x is None else ('%.*f' % (n, x))


MEASURES = (('write', 'stable', 'stable rank'), ('write', 'effective', 'effective rank'), ('write', 'norm', 'norm'),
           ('dist', 'kurtosis', 'kurtosis'), ('dist', 'peak_ratio', 'peak ratio'), ('dist', 'row_peak', 'row peak'),
           ('dist', 'col_peak', 'column peak'), ('dist', 'beyond4', 'weights beyond 4 deviations (per million)'),
           ('quant', 'sqnr_int8', 'signal-to-noise INT8 (dB)'), ('quant', 'sqnr_int4', 'signal-to-noise INT4 (dB)'),
           ('quant', 'sqnr_fp8', 'signal-to-noise FP8 (dB)'),
           ('lexicon', 'ztop', 'extreme token'), ('router', 'cos', 'neighbor key cosine'),
           ('relations', 'write_max', 'closest write'))


def _measures(folder, layers):
    """{name: {layer: values per expert}} of everything measured per expert."""
    loose = {}
    for q in ('router', 'relations'):
        p = os.path.join(folder, q + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            loose[q] = (z, {int(L): i for i, L in enumerate(z['layers'])})
    out = {}
    for L in layers:
        cache = {}
        for stage, field, name in MEASURES:
            if stage in loose:
                z, at = loose[stage]
                if L in at:
                    out.setdefault(name, {})[L] = np.asarray(z[field][at[L]], np.float64)
                continue
            if stage not in cache:
                cache[stage] = np.load(_file(folder, stage, L)) if os.path.exists(_file(folder, stage, L)) else None
            if cache[stage] is not None and field in cache[stage].files:
                v = cache[stage][field]
                out.setdefault(name, {})[L] = np.asarray(v[:, 0] if v.ndim > 1 else v, np.float64) * (1e6 if field == 'beyond4' else 1.0)
    return out


def _outliers(folder, layers, n):
    """Experts furthest from the pattern of their own layer: robust z = (x - median) / (1.4826 * median absolute deviation)."""
    found = {}
    for name, by_layer in _measures(folder, layers).items():
        for L, x in by_layer.items():
            med = np.median(x)
            mad = 1.4826 * np.median(np.abs(x - med))
            if not mad > 0:
                continue
            z = (x - med) / mad
            for e in np.nonzero(np.abs(z) > 6)[0]:
                found.setdefault((L, int(e)), []).append((abs(float(z[e])), name, float(x[e]), float(med), float(z[e])))
    order = sorted(found.items(), key=lambda kv: (-len(kv[1]), -max(v[0] for v in kv[1])))
    print('%d experts with some measure more than 6 robust deviations from the layer median; the %d with the most measures out:'
          % (len(order), min(n, len(order))))
    for (L, e), vs in order[:n]:
        vs.sort(reverse=True)
        print('  layer %2d expert %3d: %d measures out; %s' % (L, e, len(vs), '; '.join(
            '%s %s (median %s, z %s)' % (name, _fmt(x, 3), _fmt(med, 3), _fmt(z, 1)) for _, name, x, med, z in vs[:3])))
    by_layer = {}
    for (L, e) in found:
        by_layer[L] = by_layer.get(L, 0) + 1
    print('per layer: ' + ', '.join('%d:%d' % (L, by_layer[L]) for L in sorted(by_layer)))


def _word(folder, layers, text):
    """The reverse of the card: which experts have this token in the lists of their main directions. text = exact token or its number."""
    p = os.path.join(folder, 'tokens.json')
    if not os.path.exists(p):
        raise SystemExit('this scan has no tokens.json: the file has no vocabulary')
    tok = json.load(_open(p))
    ids = [i for i, x in enumerate(tok) if x == text]
    if not ids and text.isdecimal() and int(text) < len(tok):
        ids = [int(text)]
    if not ids:
        near = [x for x in tok if x.strip().lower() == text.strip().lower()][:8]
        raise SystemExit('no token is exactly %r%s' % (text, '; did you mean ' + ', '.join(map(repr, near)) if near else ''))
    hits = []
    for L in layers:
        if os.path.exists(_file(folder, 'lexicon', L)):
            lx = np.load(_file(folder, 'lexicon', L))
            for pole in ('pos', 'neg'):
                m = lx[pole]
                hits += [(int(i) + 1, L, int(e), int(k) + 1, '+' if pole == 'pos' else '-', [tok[x] for x in m[e][k][:8]])
                         for e, k, i in np.argwhere(np.isin(m, ids))]
    print('%s: token %s, in %d lists' % (', '.join(repr(tok[i]) for i in ids[:1]), ', '.join(map(str, ids)), len(hits)))
    for place, L, e, k, pole, words in sorted(hits, key=lambda x: (x[3], x[0], x[1], x[2])):
        print('  layer %2d expert %3d direction %d%s place %2d: %s' % (L, e, k, pole, place, '  '.join(map(repr, words))))


def cmd_show(a):
    ind = json.load(_open(os.path.join(a.folder, 'index.json')))
    if a.word is not None:
        return _word(a.folder, ind['layers'], a.word)
    if a.outliers:
        return _outliers(a.folder, ind['layers'], a.outliers)
    if a.dist:
        rows = json.load(_open(os.path.join(a.folder, 'summary.json')))
        print('%s: distribution of the write weights (median of the experts of each layer)' % ind['model'].get('general.name', ''))
        print('lay type       std kurtosis  p99/p50 pk_ratio   row_peak     col_peak beyond_4(per million)')
        for x in rows:
            print('%3d %-6s %7s %8s %8s %7s %11s %12s %14s' % (
                x['layer'], x['type'], _fmt(x.get('std'), 5), _fmt(x.get('kurtosis'), 3), _fmt(x.get('p99_p50')), _fmt(x.get('peak_ratio'), 1),
                _fmt(x.get('row_peak')), _fmt(x.get('col_peak')), _fmt(x.get('beyond4'), 1)))
        print('kurtosis: m4/m2^2 - 3 (0 = bell curve; high = few very large weights). pk_ratio: largest |weight| over the median |weight|.')
        print('row/col_peak: largest peak of a row (column) over the median peak (high = one channel dominates the scale).')
        return
    if a.quant:
        rows = json.load(_open(os.path.join(a.folder, 'summary.json')))
        print('%s: signal/noise (dB) if the write of each expert were quantized again' % ind['model'].get('general.name', ''))
        print('lay type     INT8  (worst 5%)     INT4   (worst 5%)      FP8   (worst 5%)')
        for x in rows:
            print('%3d %-6s %6s  %11s %8s  %11s %8s  %11s' % (
                x['layer'], x['type'], _fmt(x.get('sqnr_int8')), _fmt(x.get('sqnr_int8_p05')), _fmt(x.get('sqnr_int4')),
                _fmt(x.get('sqnr_int4_p05')), _fmt(x.get('sqnr_fp8')), _fmt(x.get('sqnr_fp8_p05'))))
        print('median of the experts of the layer; in parentheses, the value only 5% of the experts fall below.')
        print('every 6 dB more = half the error. INT8: per row. INT4: per group of 128. FP8: e4m3, one scale per matrix.')
        print('measures the weight in the file against a NEW quantization; it is not the damage of the current one.')
        return
    if a.layer is None:
        rows = json.load(_open(os.path.join(a.folder, 'summary.json')))
        print('%s  (scanned on %s, %s s)' % (ind['model'].get('general.name', ''), ind['when'], _fmt(ind['times_s']['total'], 0)))
        print('lay type   stable_rk  (p10-p90)     effect_rk   energy1%  s2/s1  shared_rk  rout_eff    key_cos   wr_nb   wr_max random  lex_z lex>random%')
        for x in rows:
            print('%3d %-6s %9s  (%5s-%5s) %9s %9s %6s %10s %8s %10s %8s %8s %6s %6s %11s' % (
                x['layer'], x['type'], _fmt(x['stable_rank']), _fmt(x['stable_rank_p10'], 1), _fmt(x['stable_rank_p90'], 1),
                _fmt(x['effective_rank'], 1), _fmt(x['energy1']), _fmt(x.get('sigma2_sigma1')), _fmt(x.get('shared_stable_rank')),
                _fmt(x.get('router_effective_rank'), 1), _fmt(x.get('key_cos_neighbor'), 3), _fmt(x.get('write_of_key_neighbor'), 3),
                _fmt(x.get('write_closest'), 3), _fmt(x.get('write_random'), 3), _fmt(x.get('lexicon_z')),
                _fmt(x.get('lexicon_above_random'), 1)))
        print('stable/effect_rk: median of the experts of the layer (write). energy1: share of the energy in the 1st direction.')
        print('s2/s1: 2nd singular value over the 1st (near 1 = the 1st direction does not stand out).')
        print('shared_rk: stable rank of the shared expert. rout_eff: effective rank of the router keys.')
        print('key_cos: cosine between a key and the most similar key. wr_nb: |cos| between the write of an expert and that of its')
        print('key neighbor. wr_max: |cos| with the most similar write in the layer. random: |cos| between randomly paired writes.')
        print('lex_z: most extreme token of the 1st direction, in deviations. lex>random%: experts above 95% of random directions'
              + (' (cut %s).' % _fmt(rows[0].get('lexicon_z_control_p95')) if rows else '.'))
        rp = os.path.join(a.folder, 'router.npz')
        if os.path.exists(rp):
            rot = np.load(rp)
            if 'across_median' in rot.files and len(rot['layers']) > 1:
                M, F, lays = rot['across_median'].copy(), rot['across_above_05'], rot['layers']
                np.fill_diagonal(M, np.nan)
                beyond = M[~np.isnan(M)]
                pairs = [(M[i, j], F[i, j], int(lays[i]), int(lays[j])) for i in range(len(lays)) for j in range(i + 1, len(lays))
                         if not np.isnan(M[i, j]) and M[i, j] > 0.3]
                print()
                print('Keys with the SAME index across layers (cosine; median over all layer pairs: %s)' % _fmt(np.median(beyond), 3))
                if not pairs:
                    print('  no pair of layers with a median above 0.3')
                for m, f, i, j in sorted(pairs, reverse=True)[:24]:
                    print('  layer %2d and layer %2d (distance %2d): median %s, %s%% of the experts above 0.5'
                          % (i, j, j - i, _fmt(m, 3), _fmt(100 * f, 0)))
        return
    L, e = a.layer, a.expert or 0
    z = np.load(_file(a.folder, 'write', L))
    lx = np.load(_file(a.folder, 'lexicon', L)) if os.path.exists(_file(a.folder, 'lexicon', L)) else None
    tok = json.load(_open(os.path.join(a.folder, 'tokens.json'))) if os.path.exists(os.path.join(a.folder, 'tokens.json')) else None
    print('layer %d, expert %d of %d' % (L, e, len(z['stable'])))
    print('  stable rank %s, effective rank %s, norm %s' % (_fmt(z['stable'][e]), _fmt(z['effective'][e], 1), _fmt(z['norm'][e], 3)))
    if os.path.exists(_file(a.folder, 'dist', L)):
        f = np.load(_file(a.folder, 'dist', L))
        print('  kurtosis %s, peak ratio %s, row peak %s, column peak %s, %s per million beyond 4 deviations'
              % (_fmt(f['kurtosis'][e], 3), _fmt(f['peak_ratio'][e], 1), _fmt(f['row_peak'][e]), _fmt(f['col_peak'][e]), _fmt(1e6 * f['beyond4'][e], 1)))
    if os.path.exists(_file(a.folder, 'quant', L)):
        q = np.load(_file(a.folder, 'quant', L))
        print('  signal/noise if quantized again: INT8 %s dB, INT4 %s dB, FP8 %s dB'
              % (_fmt(q['sqnr_int8'][e]), _fmt(q['sqnr_int4'][e]), _fmt(q['sqnr_fp8'][e])))
    place = []
    for name, by_layer in _measures(a.folder, [L]).items():
        if L in by_layer:
            x = by_layer[L]
            place.append('%s %.0f%%' % (name, 100 * np.mean(x < x[e])))
    if place:
        print('  place in the layer (share of the experts below it): ' + ', '.join(place))
    rp = os.path.join(a.folder, 'router.npz')
    if os.path.exists(rp):
        rot = np.load(rp)
        i = list(rot['layers']).index(L) if L in rot['layers'] else None
        if i is not None:
            print('  most similar key: expert %d (cosine %s); %d keys with cosine above 0.5'
                  % (rot['nb'][i][e], _fmt(rot['cos'][i][e], 3), rot['n05'][i][e]))
    lp = os.path.join(a.folder, 'relations.npz')
    if os.path.exists(lp):
        rel = np.load(lp)
        if L in rel['layers']:
            i = list(rel['layers']).index(L)
            print('  most similar write: expert %d (|cos| %s); with the key neighbor: |cos| %s'
                  % (rel['write_nb'][i][e], _fmt(rel['write_max'][i][e], 3), _fmt(rel['write_key_nb'][i][e], 3)))
    if lx is not None and tok:
        for k in range(lx['pos'].shape[1]):
            print('  direction %d (%s%% of the energy)' % (k + 1, _fmt(100 * z['energy'][e][k])))
            for pole, ids, vs in (('+', lx['pos'][e][k], lx['vpos'][e][k]), ('-', lx['neg'][e][k], lx['vneg'][e][k])):
                zs = (vs - lx['mean'][e][k]) / max(float(lx['std'][e][k]), 1e-9)
                print('    %s  %s' % (pole, '  '.join('%r(%s)' % (tok[t], _fmt(v, 1)) for t, v in zip(ids, zs))))


BLUE, MID, RED, PAPER, INK, INK2 = (23, 87, 172), (239, 239, 239), (192, 48, 47), (255, 255, 255), (25, 25, 25), (102, 102, 102)
PANEL_CUT = 6.0


def _colors(Z):
    """Z in [-1, 1] -> color: blue (below), gray (at the median), red (above). No value = paper."""
    t = np.nan_to_num(Z, nan=0.0)[..., None].astype(np.float32)
    mid = np.array(MID, np.float32)
    pole = np.where(t < 0, np.array(BLUE, np.float32), np.array(RED, np.float32))
    C = mid + np.abs(t) * (pole - mid)
    C[np.isnan(Z)] = PAPER
    return C.round().astype(np.uint8)


def _num(x):
    return ('%.3g' % x)


def _font(ImageFont, size):
    for file in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
                'C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf'):
        if os.path.exists(file):
            return ImageFont.truetype(file, size)
    return ImageFont.load_default(size=size)


def cmd_panel(a):
    """One image per measure: row = layer, column = expert, color = robust z inside the layer."""
    from PIL import Image, ImageDraw, ImageFont
    ind = json.load(_open(os.path.join(a.folder, 'index.json')))
    med = _measures(a.folder, ind['layers'])
    if a.measure:
        every = sorted(med)
        med = {n: v for n, v in med.items() if a.measure.lower() in n.lower()}
        if not med:
            raise SystemExit('measure not found; available: ' + ', '.join(every))
    out = a.out or os.path.join(a.folder, 'panels')
    os.makedirs(out, exist_ok=True)
    f_tit, f_txt, f_peq = (_font(ImageFont, t) for t in (18, 13, 11))
    lw, lh = a.width, 13
    py = lh + 1
    model = ind['model'].get('general.name', '')
    done = []
    for name, by in med.items():
        cs = [L for L in ind['layers'] if L in by]
        ne = max(len(by[L]) for L in cs)
        if ne < 2:
            continue
        Z, meds = np.full((len(cs), ne), np.nan), []
        for i, L in enumerate(cs):
            x = by[L]
            m = np.nanmedian(x)
            mad = 1.4826 * np.nanmedian(np.abs(x - m))
            meds.append(m)
            if mad > 0:
                Z[i, :len(x)] = np.clip((x - m) / mad / PANEL_CUT, -1, 1)
        C = _colors(Z)
        ml, mt, mr, mb = 64, 76, 96, 84
        W, H = ml + ne * lw + mr, mt + len(cs) * py + mb
        im = Image.new('RGB', (W, H), PAPER)
        g = ImageDraw.Draw(im)
        g.text((ml, 12), '%s  \u00b7  %s' % (name, model), fill=INK, font=f_tit)
        g.text((ml, 38), 'each cell is one expert; the color says how far it is from the median of its own layer',
               fill=INK2, font=f_txt)
        g.text((ml - 8, mt - 8), 'layer', fill=INK2, font=f_peq, anchor='rs')
        g.text((ml + ne * lw + 10, mt - 8), 'median', fill=INK2, font=f_peq, anchor='ls')
        for i, L in enumerate(cs):
            y = mt + i * py
            im.paste(Image.fromarray(np.repeat(np.repeat(C[i:i + 1], lw, 1), lh, 0)), (ml, y))
            g.text((ml - 8, y + lh // 2), str(L), fill=INK2, font=f_peq, anchor='rm')
            g.text((ml + ne * lw + 10, y + lh // 2), _num(meds[i]), fill=INK, font=f_peq, anchor='lm')
        yb = mt + len(cs) * py
        for e in sorted(set(list(range(0, ne, 64)) + [ne - 1])):
            if e != ne - 1 and ne - 1 - e < 24:
                continue
            x = ml + e * lw + lw // 2
            g.line((x, yb + 1, x, yb + 5), fill=(194, 194, 194))
            g.text((x, yb + 8), str(e), fill=INK2, font=f_peq, anchor='mt')
        g.text((ml + ne * lw // 2, yb + 24), 'expert (index in the layer)', fill=INK2, font=f_peq, anchor='mt')
        lx, lyy, ll = ml, H - 36, 240
        bar = _colors(np.linspace(-1, 1, ll)[None, :])
        im.paste(Image.fromarray(np.repeat(bar, 10, 0)), (lx, lyy))
        for t, r in ((0, '\u2212%g' % PANEL_CUT), (ll // 2, '0'), (ll, '+%g' % PANEL_CUT)):
            g.text((lx + t, lyy + 14), r, fill=INK2, font=f_peq, anchor='mt')
        g.text((lx + ll + 16, lyy + 5), 'robust deviations from the layer median: blue below, gray at the median, red above',
               fill=INK2, font=f_peq, anchor='lm')
        file = os.path.join(out, re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-') + '.png')
        im.save(file)
        done.append(file)
        print('  %s (%d x %d)' % (file, W, H))
    print('%d panels in %s' % (len(done), os.path.abspath(out)))


def _quant_direct(D):
    """The same computation as quant(), written another way and in 64 bits, for one expert (d, m)."""
    signal = (D ** 2).sum()

    def db(Q):
        return 10 * math.log10(signal / ((Q - D) ** 2).sum())
    s = np.abs(D).max(1)[:, None] / 127
    s[s == 0] = 1
    r = [db(np.clip(np.round(D / s), -127, 127) * s)]
    if D.shape[1] % 128 == 0:
        G = D.reshape(D.shape[0], -1, 128)
        s = np.abs(G).max(2)[:, :, None] / 7
        s[s == 0] = 1
        r.append(db((np.clip(np.round(G / s), -7, 7) * s).reshape(D.shape)))
    else:
        r.append(float('nan'))
    tab = np.array(sorted({k / 8 * 2.0 ** -6 for k in range(8)}
                          | {(1 + k / 8) * 2.0 ** (E - 7) for E in range(1, 16) for k in range(8) if not (E == 15 and k == 7)}))
    scale = np.abs(D).max() / 448
    x = np.abs(D) / scale
    i = np.clip(np.searchsorted(tab, x), 1, len(tab) - 1)
    q = np.where(x - tab[i - 1] <= tab[i] - x, tab[i - 1], tab[i])
    r.append(db(np.sign(D) * q * scale))
    return r


def cmd_check(a):
    ind = json.load(_open(os.path.join(a.folder, 'index.json')))
    if a.hash:
        p = os.path.join(a.folder, 'sources.json')
        if not os.path.exists(p):
            raise SystemExit('this scan did not store the checksum; run scan again')
        all_same = True
        for v in json.load(_open(p)):
            now = _sha256(v['path']) if os.path.isfile(v['path']) else None
            all_same &= now == v['sha256']
            print('%s  %s  %s' % ('SAME    ' if now == v['sha256'] else ('MISSING ' if now is None else 'CHANGED '), v['sha256'], v['file']))
        print('the files are the same as in the scan' if all_same else 'WARNING: the files are NOT the same as in the scan')
        return
    tens, meta, _ = gguf_index(ind['paths'])
    plan = {L: c for L, c in _plan(tens).items() if L in ind['layers']}
    d, k, nt = ind['inner_size'], ind['config']['directions'], ind['config']['tokens']
    rng = np.random.default_rng(a.seed)
    O, _ = _output_matrix(tens, d)
    worst = {'stable_rank': 0.0, 'effective_rank': 0.0, 'direction': 0.0, 'tokens': 0.0}
    for _ in range(a.n):
        L = int(rng.choice(sorted(plan)))
        te = plan[L]['write']
        n = te['dims'][0] if len(te['dims']) == 3 else 1
        e = int(rng.integers(n))
        D = _as_write(read_tensor(te, e, e + 1) if len(te['dims']) == 3 else read_tensor(te), d)[0].astype(np.float64)
        Us, sv, _vt = np.linalg.svd(D, full_matrices=False)
        p = sv ** 2 / (sv ** 2).sum()
        stab, eff = (sv ** 2).sum() / sv[0] ** 2, math.exp(-(p[p > 0] * np.log(p[p > 0])).sum())
        z = np.load(_file(a.folder, 'write', L))
        lx = np.load(_file(a.folder, 'lexicon', L))
        cs = abs(float(z['u'][e, 0].astype(np.float64) @ Us[:, 0]))
        s = O @ Us[:, 0].astype(np.float32)
        if float(z['u'][e, 0].astype(np.float32) @ Us[:, 0].astype(np.float32)) < 0:
            s = -s
        best = set(np.argsort(-s)[:nt].tolist())
        same = len(best & set(lx['pos'][e, 0].tolist())) / nt
        r1, r2 = abs(z['stable'][e] / stab - 1), abs(z['effective'][e] / eff - 1)
        worst = {'stable_rank': max(worst['stable_rank'], r1), 'effective_rank': max(worst['effective_rank'], r2),
                'direction': max(worst['direction'], 1 - cs), 'tokens': max(worst['tokens'], 1 - same),
                'dist': worst.get('dist', 0.0), 'quant': worst.get('quant', 0.0)}
        if os.path.exists(_file(a.folder, 'dist', L)):
            f = np.load(_file(a.folder, 'dist', L))
            w = D.reshape(-1)
            cz = w - w.mean()
            kurt = (cz ** 4).mean() / (cz ** 2).mean() ** 2 - 3
            p99 = np.percentile(np.abs(w), 99)
            pl = np.abs(D).max() / np.median(np.abs(D).max(1))
            errs = (abs(f['kurtosis'][e] - kurt) / max(abs(kurt), 1e-9), abs(f['p99'][e] / p99 - 1), abs(f['row_peak'][e] / pl - 1))
            worst['dist'] = max(worst['dist'], *errs)
        if os.path.exists(_file(a.folder, 'quant', L)):
            q = np.load(_file(a.folder, 'quant', L))
            for name, v in zip(('sqnr_int8', 'sqnr_int4', 'sqnr_fp8'), _quant_direct(D)):
                if not math.isnan(v):
                    worst['quant'] = max(worst.get('quant', 0.0), abs(float(q[name][e]) - v))
        print('layer %2d expert %3d: stable rank %s (direct SVD %s), effective rank %s (%s), direction |cos| %.6f, same tokens %d of %d'
              % (L, e, _fmt(z['stable'][e], 3), _fmt(stab, 3), _fmt(z['effective'][e], 2), _fmt(eff, 2), cs, round(same * nt), nt))
    print('worst relative error: stable rank %.2e, effective rank %.2e; worst 1-|cos| %.2e; worst share of different tokens %.0f%%; '
          'distribution (kurtosis, p99, row peak) %.2e; signal/noise: worst difference %.4f dB'
          % (worst['stable_rank'], worst['effective_rank'], worst['direction'], 100 * worst['tokens'], worst.get('dist', 0.0),
             worst.get('quant', 0.0)))


def main():
    ap = argparse.ArgumentParser(description='Scans the weights of a GGUF model without loading the model.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('scan')
    v.add_argument('files', nargs='+')
    v.add_argument('--out')
    v.add_argument('--processes', type=int, default=8)
    v.add_argument('--threads', type=int, default=2, help='BLAS threads per process')
    v.add_argument('--chunk', type=int, default=32, help='experts read at a time')
    v.add_argument('--directions', type=int, default=3)
    v.add_argument('--tokens', type=int, default=20)
    v.add_argument('--layers')
    v.add_argument('--redo', action='store_true')
    v.add_argument('--no-hash', dest='no_hash', action='store_true', help='do not compute the SHA-256 of the files')
    v.set_defaults(f=cmd_scan)
    w = sub.add_parser('show')
    w.add_argument('folder')
    w.add_argument('--layer', type=int)
    w.add_argument('--expert', type=int)
    w.add_argument('--word', help='experts that have this word among the most written ones: the exact token, with its space, or its number')
    w.add_argument('--dist', action='store_true', help='weight distribution table per layer')
    w.add_argument('--quant', action='store_true', help='signal/noise of the simulated quantization per layer')
    w.add_argument('--outliers', type=int, nargs='?', const=30, default=0, help='experts furthest from the pattern of the layer')
    w.set_defaults(f=cmd_show)
    c = sub.add_parser('check')
    c.add_argument('folder')
    c.add_argument('--n', type=int, default=5)
    c.add_argument('--seed', type=int, default=1)
    c.add_argument('--hash', action='store_true', help='redo the SHA-256 of the files and compare with the scan')
    c.set_defaults(f=cmd_check)
    q = sub.add_parser('panel')
    q.add_argument('folder')
    q.add_argument('--measure', help='part of the measure name; without it, all of them')
    q.add_argument('--out')
    q.add_argument('--width', type=int, default=3, help='pixels per expert')
    q.set_defaults(f=cmd_panel)
    a = ap.parse_args()
    a.f(a)


if __name__ == '__main__':
    main()
