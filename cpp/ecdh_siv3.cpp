// ECDH-SIV/3 C++17 implementation and benchmark (OpenSSL >= 3.2; the paper uses OpenSSL 4.0.2).
//
//   ./ecdh_siv3 vectors <flat_vectors.txt>      check every positive and negative test vector
//   ./ecdh_siv3 bench <rounds> <sizes...>        interleaved benchmark, CSV on stdout
//   ./ecdh_siv3 breakdown <rounds> <L>           mean (95% CI) and median time of each step of one encryption
//   ./ecdh_siv3 mem <rounds> <suite> <H> <W> <C> <B>   encrypt + decrypt one image <rounds> times; mean, 95% CI, peak RSS
//
// The specification is in ../ecdhsiv/core.py; this file follows it step by step (E1-E7, D1-D7).
#include <openssl/core_names.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/kdf.h>
#include <openssl/params.h>
#include <openssl/param_build.h>
#include <openssl/bn.h>
#include <openssl/crypto.h>
#include <openssl/rand.h>
#include <cmath>
#include <sys/resource.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;
static const char VERSION[] = "ECDH-SIV/3";
static const size_t VLEN = 10, TAG = 32, NLEN = 16;
static const uint64_t MAX_DIM = 1ull << 31, MAX_HW = 1ull << 37, MAX_LEN = 1ull << 37;

struct Reject : std::runtime_error { using std::runtime_error::runtime_error; };
static void die(const char* m) { ERR_print_errors_fp(stderr); throw std::runtime_error(m); }

struct Suite { int id; const char* group; size_t plen; size_t rlen() const { return 1 + plen; }
               size_t hdrlen() const { return VLEN + 1 + 4 + 4 + 2 + 1 + rlen() + NLEN; } };
static const Suite SUITE1{1, "brainpoolP512r1", 64}, SUITE2{2, "P-256", 32};
static const Suite& suite_of(int id) { if (id == 1) return SUITE1; if (id == 2) return SUITE2; throw Reject("unknown suite"); }

static Bytes lab(const Suite& s, const char* x) { Bytes b(VERSION, VERSION + VLEN); b.push_back((uint8_t)s.id); b.insert(b.end(), x, x + strlen(x)); return b; }
static void put32(Bytes& b, uint32_t v) { for (int i = 3; i >= 0; i--) b.push_back(v >> (8 * i)); }
static void put16(Bytes& b, uint16_t v) { b.push_back(v >> 8); b.push_back(v & 255); }
static uint32_t get32(const uint8_t* p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

// ------------------------------------------------------------------ primitives
struct Hmac {
  EVP_MAC* mac; EVP_MAC_CTX* ctx;
  Hmac() { mac = EVP_MAC_fetch(nullptr, "HMAC", nullptr); ctx = EVP_MAC_CTX_new(mac); }
  ~Hmac() { EVP_MAC_CTX_free(ctx); EVP_MAC_free(mac); }
  void init(const uint8_t* k, size_t kl) {
    OSSL_PARAM p[] = {OSSL_PARAM_construct_utf8_string("digest", (char*)"SHA256", 0), OSSL_PARAM_construct_end()};
    if (!EVP_MAC_init(ctx, k, kl, p)) die("hmac init");
  }
  void update(const uint8_t* d, size_t n) { if (n && !EVP_MAC_update(ctx, d, n)) die("hmac update"); }
  void final(uint8_t out[32]) { size_t ol; if (!EVP_MAC_final(ctx, out, &ol, 32)) die("hmac final"); }
};
static thread_local Hmac* HM = nullptr;
static Hmac& hm() { if (!HM) HM = new Hmac(); return *HM; }

static Bytes hkdf_extract(const Bytes& salt, const Bytes& ikm) {
  Bytes o(32); hm().init(salt.data(), salt.size()); hm().update(ikm.data(), ikm.size()); hm().final(o.data()); return o;
}
static Bytes hkdf_expand(const uint8_t* prk, const Bytes& info, size_t n) {   // RFC 5869
  Bytes out, t; uint8_t ctr = 1, blk[32];
  while (out.size() < n) {
    hm().init(prk, 32); hm().update(t.data(), t.size()); hm().update(info.data(), info.size()); hm().update(&ctr, 1); hm().final(blk);
    t.assign(blk, blk + 32); out.insert(out.end(), blk, blk + 32); ctr++;
  }
  out.resize(n); return out;
}
static void chacha20_xor(const uint8_t key[32], const uint8_t iv16[16], const uint8_t* in, uint8_t* out, size_t n) {
  static thread_local EVP_CIPHER* C = EVP_CIPHER_fetch(nullptr, "ChaCha20", nullptr);
  EVP_CIPHER_CTX* x = EVP_CIPHER_CTX_new(); int l;
  if (!EVP_EncryptInit_ex2(x, C, key, iv16, nullptr)) die("chacha init");
  size_t off = 0;
  while (off < n) { int m = (int)std::min<size_t>(n - off, 1 << 30); if (!EVP_EncryptUpdate(x, out + off, &l, in + off, m)) die("chacha"); off += m; }
  EVP_CIPHER_CTX_free(x);
}

// ------------------------------------------------------------------ EC
static EVP_PKEY* pub_from_bytes(const Suite& s, const uint8_t* b, size_t n) {
  OSSL_PARAM p[] = {OSSL_PARAM_construct_utf8_string("group", (char*)s.group, 0),
                    OSSL_PARAM_construct_octet_string("pub", (void*)b, n), OSSL_PARAM_construct_end()};
  EVP_PKEY_CTX* c = EVP_PKEY_CTX_new_from_name(nullptr, "EC", nullptr); EVP_PKEY* k = nullptr;
  if (EVP_PKEY_fromdata_init(c) <= 0 || EVP_PKEY_fromdata(c, &k, EVP_PKEY_PUBLIC_KEY, p) <= 0) { EVP_PKEY_CTX_free(c); ERR_clear_error(); throw Reject("invalid point"); }
  EVP_PKEY_CTX_free(c); return k;
}
static EVP_PKEY* keypair_from(const Suite& s, const Bytes& priv, const Bytes& pub) {
  BIGNUM* d = BN_bin2bn(priv.data(), (int)priv.size(), nullptr);
  OSSL_PARAM_BLD* bld = OSSL_PARAM_BLD_new();
  OSSL_PARAM_BLD_push_utf8_string(bld, "group", s.group, 0);
  OSSL_PARAM_BLD_push_BN(bld, "priv", d);
  OSSL_PARAM_BLD_push_octet_string(bld, "pub", pub.data(), pub.size());
  OSSL_PARAM* p = OSSL_PARAM_BLD_to_param(bld);
  EVP_PKEY_CTX* c = EVP_PKEY_CTX_new_from_name(nullptr, "EC", nullptr); EVP_PKEY* k = nullptr;
  if (EVP_PKEY_fromdata_init(c) <= 0 || EVP_PKEY_fromdata(c, &k, EVP_PKEY_KEYPAIR, p) <= 0) die("keypair");
  EVP_PKEY_CTX_free(c); OSSL_PARAM_free(p); OSSL_PARAM_BLD_free(bld); BN_free(d); return k;
}
static EVP_PKEY* keygen(const Suite& s) { EVP_PKEY* k = EVP_PKEY_Q_keygen(nullptr, nullptr, "EC", s.group); if (!k) die("keygen"); return k; }
static Bytes enc_pub(EVP_PKEY* k) {
  EVP_PKEY_set_utf8_string_param(k, "point-format", "compressed");
  size_t n = 0; EVP_PKEY_get_octet_string_param(k, "encoded-pub-key", nullptr, 0, &n);
  Bytes b(n); EVP_PKEY_get_octet_string_param(k, "encoded-pub-key", b.data(), n, &n); b.resize(n);
  if (b.size() > 1 && b[0] == 0x04) {          // some keys ignore point-format: compress 04||X||Y by hand
    size_t pl = (b.size() - 1) / 2; Bytes c(1 + pl); c[0] = 0x02 | (b.back() & 1); memcpy(&c[1], &b[1], pl); return c;
  }
  return b;
}
static Bytes ecdh(EVP_PKEY* priv, EVP_PKEY* peer) {
  EVP_PKEY_CTX* c = EVP_PKEY_CTX_new_from_pkey(nullptr, priv, nullptr); size_t n = 0;
  if (EVP_PKEY_derive_init(c) <= 0 || EVP_PKEY_derive_set_peer_ex(c, peer, 1) <= 0 || EVP_PKEY_derive(c, nullptr, &n) <= 0) { EVP_PKEY_CTX_free(c); ERR_clear_error(); throw Reject("derive"); }
  Bytes s(n); if (EVP_PKEY_derive(c, s.data(), &n) <= 0) die("derive2"); EVP_PKEY_CTX_free(c); return s;   // I2OSP(x(S), Lp)
}

// random bytes for test images; aborts if the generator fails
static void rand_or_die(uint8_t* p, size_t n) {
  for (size_t off = 0; off < n; off += (1u << 30)) {
    int chunk = (int)std::min<size_t>(n - off, 1u << 30);
    if (RAND_bytes(p + off, chunk) != 1) { fprintf(stderr, "RAND_bytes failed\n"); exit(2); }
  }
}

// ------------------------------------------------------------------ scheme
struct Receiver { const Suite* s; EVP_PKEY* sk; Bytes pk; };
struct KemOut { Bytes enc, N, k_mac, k_enc; };

static KemOut encap(const Suite& s, const Bytes& pkR, EVP_PKEY* peerR, EVP_PKEY* eph_fixed = nullptr, const Bytes* Nfix = nullptr) {
  EVP_PKEY* eph = eph_fixed ? eph_fixed : keygen(s);                         // E1
  KemOut o; o.enc = enc_pub(eph); Bytes xs = ecdh(eph, peerR);                  // E2
  o.N = Nfix ? *Nfix : Bytes(NLEN);
  if (!Nfix && RAND_bytes(o.N.data(), NLEN) != 1) { fprintf(stderr, "nonce generation failed\n"); exit(2); }
  Bytes prk = hkdf_extract(o.N, xs);
  Bytes info = lab(s, "kem"); info.insert(info.end(), o.enc.begin(), o.enc.end()); info.insert(info.end(), pkR.begin(), pkR.end());
  Bytes k = hkdf_expand(prk.data(), info, 64);
  o.k_mac.assign(k.begin(), k.begin() + 32); o.k_enc.assign(k.begin() + 32, k.end());
  OPENSSL_cleanse(xs.data(), xs.size()); OPENSSL_cleanse(prk.data(), 32);
  if (!eph_fixed) EVP_PKEY_free(eph);
  return o;
}
static Bytes make_hdr(const Suite& s, uint32_t H, uint32_t W, uint16_t C, uint8_t B, const Bytes& enc, const Bytes& N) {
  Bytes h(VERSION, VERSION + VLEN); h.push_back((uint8_t)s.id); put32(h, H); put32(h, W); put16(h, C); h.push_back(B);
  h.insert(h.end(), enc.begin(), enc.end()); h.insert(h.end(), N.begin(), N.end()); return h;
}
static uint64_t check_dims(uint64_t H, uint64_t W, uint64_t C, uint64_t B) {   // D1, uint64 throughout
  if (H < 1 || W < 1 || H > MAX_DIM || W > MAX_DIM) throw Reject("H or W out of range");
  if (C < 1 || C > 0xFFFF || (B != 8 && B != 16)) throw Reject("C or B out of range");
  uint64_t hw = H * W; if (hw > MAX_HW) throw Reject("H*W too large");       // H*W <= 2^62
  uint64_t L = hw * C * (B / 8); if (L > MAX_LEN) throw Reject("L too large"); // <= 2^54
  return L;
}
static const uint8_t ZERO16[16] = {0};

static Bytes encrypt(const Receiver& rk, EVP_PKEY* peerR, uint32_t H, uint32_t W, uint16_t C, uint8_t B,
                     const uint8_t* P, size_t L, EVP_PKEY* eph = nullptr, const Bytes* N = nullptr) {
  const Suite& s = *rk.s;
  if (check_dims(H, W, C, B) != L) throw Reject("length");
  KemOut k = encap(s, rk.pk, peerR, eph, N);
  Bytes pkt = make_hdr(s, H, W, C, B, k.enc, k.N);                             // E3
  size_t hl = pkt.size(); pkt.resize(hl + TAG + L);
  hm().init(k.k_mac.data(), 32); hm().update(pkt.data(), hl); hm().update(P, L); hm().final(&pkt[hl]);   // E4
  Bytes info = lab(s, "dem"); info.insert(info.end(), &pkt[hl], &pkt[hl] + TAG);
  Bytes kd = hkdf_expand(k.k_enc.data(), info, 32);                            // E5
  chacha20_xor(kd.data(), ZERO16, P, &pkt[hl + TAG], L);                        // E6
  OPENSSL_cleanse(kd.data(), 32);
  return pkt;                                                                   // E7
}
static Bytes decrypt(const Receiver& rk, const Bytes& pkt, uint32_t dims[4] = nullptr) {
  if (pkt.size() < VLEN + 1 || memcmp(pkt.data(), VERSION, VLEN)) throw Reject("unknown version");
  const Suite& s = suite_of(pkt[VLEN]);
  if (s.id != rk.s->id) throw Reject("suite mismatch");
  size_t hl = s.hdrlen(); if (pkt.size() < hl + TAG) throw Reject("short packet");
  uint64_t H = get32(&pkt[11]), W = get32(&pkt[15]), C = (pkt[19] << 8) | pkt[20], B = pkt[21];
  uint64_t L = check_dims(H, W, C, B);                                          // D1
  if (pkt.size() - hl - TAG != L) throw Reject("length mismatch");
  EVP_PKEY* R = pub_from_bytes(s, &pkt[22], s.rlen());                          // D2
  Bytes xs = ecdh(rk.sk, R); EVP_PKEY_free(R);                                  // D3
  Bytes N(&pkt[22 + s.rlen()], &pkt[hl]);
  Bytes prk = hkdf_extract(N, xs);
  Bytes info = lab(s, "kem"); info.insert(info.end(), &pkt[22], &pkt[22] + s.rlen()); info.insert(info.end(), rk.pk.begin(), rk.pk.end());
  Bytes k = hkdf_expand(prk.data(), info, 64);
  Bytes dinfo = lab(s, "dem"); dinfo.insert(dinfo.end(), &pkt[hl], &pkt[hl] + TAG);
  Bytes kd = hkdf_expand(k.data() + 32, dinfo, 32);                             // D4
  Bytes P(L); chacha20_xor(kd.data(), ZERO16, &pkt[hl + TAG], P.data(), L);    // D5
  uint8_t t[32]; hm().init(k.data(), 32); hm().update(pkt.data(), hl); hm().update(P.data(), L); hm().final(t);
  if (CRYPTO_memcmp(t, &pkt[hl], 32)) { OPENSSL_cleanse(P.data(), L); throw Reject("tag mismatch"); }   // D6
  if (dims) { dims[0] = H; dims[1] = W; dims[2] = C; dims[3] = B; }
  return P;                                                                     // D7
}

// ------------------------------------------------------------------ ECDH-SIV-BC data layer (504-bit words)
struct U504 { uint64_t l[8]; };
static void u_load(U504& x, const uint8_t* b, size_t n) { memset(x.l, 0, 64); for (size_t i = 0; i < n; i++) x.l[i / 8] |= (uint64_t)b[i] << (8 * (i % 8)); }
static void u_store(const U504& x, uint8_t* b, size_t n) { for (size_t i = 0; i < n; i++) b[i] = x.l[i / 8] >> (8 * (i % 8)); }
static void u_mask(U504& x, unsigned w) { for (unsigned i = 0; i < 8; i++) { unsigned lo = 64 * i; if (lo >= w) x.l[i] = 0; else if (w - lo < 64) x.l[i] &= (1ull << (w - lo)) - 1; } }
static void u_add(U504& a, const U504& b) { unsigned __int128 c = 0; for (int i = 0; i < 8; i++) { c += (unsigned __int128)a.l[i] + b.l[i]; a.l[i] = (uint64_t)c; c >>= 64; } }
static void u_sub(U504& a, const U504& b) { unsigned __int128 br = 0; for (int i = 0; i < 8; i++) { unsigned __int128 t = (unsigned __int128)a.l[i] - b.l[i] - br; a.l[i] = (uint64_t)t; br = (t >> 64) ? 1 : 0; } }
static void u_mul(U504& r, const U504& a, const U504& b) {   // a*b mod 2^512
  uint64_t o[8] = {0};
  for (int i = 0; i < 8; i++) { unsigned __int128 c = 0; for (int j = 0; i + j < 8; j++) { c += (unsigned __int128)a.l[i] * b.l[j] + o[i + j]; o[i + j] = (uint64_t)c; c >>= 64; } }
  memcpy(r.l, o, 64);
}
static void u_shl(U504& r, const U504& a, unsigned s) { uint64_t o[8] = {0}; unsigned q = s / 64, m = s % 64;
  for (int i = 7; i >= 0; i--) { int src = i - (int)q; if (src < 0) continue; uint64_t v = a.l[src] << m; if (m && src > 0) v |= a.l[src - 1] >> (64 - m); o[i] = v; } memcpy(r.l, o, 64); }
static void u_shr(U504& r, const U504& a, unsigned s) { uint64_t o[8] = {0}; unsigned q = s / 64, m = s % 64;
  for (int i = 0; i < 8; i++) { unsigned src = i + q; if (src > 7) continue; uint64_t v = a.l[src] >> m; if (m && src < 7) v |= a.l[src + 1] << (64 - m); o[i] = v; } memcpy(r.l, o, 64); }
static void u_rotl251(U504& r, const U504& x) { U504 a, b; u_shl(a, x, 251); u_shr(b, x, 253); for (int i = 0; i < 8; i++) r.l[i] = a.l[i] | b.l[i]; u_mask(r, 504); }
static void u_inv(U504& inv, const U504& mu) {   // mu^{-1} mod 2^504 by Newton iteration
  U504 x = mu, t, two{}; two.l[0] = 2;
  for (int it = 0; it < 9; it++) { u_mul(t, mu, x); U504 s = two; u_sub(s, t); u_mul(x, x, s); }
  u_mask(x, 504); inv = x;
}
struct BcKeys { uint8_t kd[32]; U504 iv1, iv2, mu, muinv; };
static BcKeys bc_keys(const Suite& s, const uint8_t* k_enc, const uint8_t* tau) {
  Bytes info = lab(s, "bcdem"); info.insert(info.end(), tau, tau + 32);
  Bytes o = hkdf_expand(k_enc, info, 32 + 3 * 63); BcKeys k;
  memcpy(k.kd, o.data(), 32); u_load(k.iv1, &o[32], 63); u_load(k.iv2, &o[95], 63); u_load(k.mu, &o[158], 63); k.mu.l[0] |= 1;
  u_inv(k.muinv, k.mu); return k;
}
static void bc_chain(const BcKeys& k, uint8_t* buf, size_t n, bool inverse) {
  static const uint8_t NF[16] = {0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,1}, NB[16] = {0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,2};
  Bytes kf(n), kb(n), z(n, 0); chacha20_xor(k.kd, NF, z.data(), kf.data(), n); chacha20_xor(k.kd, NB, z.data(), kb.data(), n);
  size_t m = (n + 62) / 63; auto len = [&](size_t j) { return std::min<size_t>(63, n - 63 * j); };
  U504 prev, x, ks, rp, t;
  if (!inverse) {
    prev = k.iv1;
    for (size_t j = 0; j < m; j++) { size_t L = len(j); unsigned w = 8 * L; u_load(x, buf + 63 * j, L); u_load(ks, &kf[63 * j], L);
      for (int i = 0; i < 8; i++) { x.l[i] ^= ks.l[i]; } u_rotl251(rp, prev); u_add(x, rp); u_mul(t, x, k.mu); u_mask(t, w); u_store(t, buf + 63 * j, L); prev = t; }
    prev = k.iv2;
    for (size_t jj = m; jj-- > 0;) { size_t L = len(jj); unsigned w = 8 * L; u_load(x, buf + 63 * jj, L); u_load(ks, &kb[63 * jj], L);
      for (int i = 0; i < 8; i++) { x.l[i] ^= ks.l[i]; } u_rotl251(rp, prev); u_add(x, rp); u_mul(t, x, k.mu); u_mask(t, w); u_store(t, buf + 63 * jj, L); prev = t; }
  } else {
    U504 cur;
    for (size_t jj = 0; jj < m; jj++) {   // backward pass inverse: D_j -> F_j, needs D_{j+1} (original values)
      size_t L = len(jj); unsigned w = 8 * L; u_load(cur, buf + 63 * jj, L);
      if (jj + 1 < m) u_load(prev, buf + 63 * (jj + 1), len(jj + 1)); else prev = k.iv2;
      u_mul(t, cur, k.muinv); u_rotl251(rp, prev); u_sub(t, rp); u_mask(t, w); u_load(ks, &kb[63 * jj], L);
      for (int i = 0; i < 8; i++) { t.l[i] ^= ks.l[i]; } u_store(t, buf + 63 * jj, L);
    }
    for (size_t jj = m; jj-- > 0;) {      // forward pass inverse: F_j -> B_j, needs F_{j-1}
      size_t L = len(jj); unsigned w = 8 * L; u_load(cur, buf + 63 * jj, L);
      if (jj > 0) u_load(prev, buf + 63 * (jj - 1), 63); else prev = k.iv1;
      u_mul(t, cur, k.muinv); u_rotl251(rp, prev); u_sub(t, rp); u_mask(t, w); u_load(ks, &kf[63 * jj], L);
      for (int i = 0; i < 8; i++) { t.l[i] ^= ks.l[i]; } u_store(t, buf + 63 * jj, L);
    }
  }
}
static Bytes bc_encrypt(const Receiver& rk, EVP_PKEY* peerR, uint32_t H, uint32_t W, uint16_t C, uint8_t B, const uint8_t* P, size_t L) {
  const Suite& s = *rk.s; check_dims(H, W, C, B);
  KemOut k = encap(s, rk.pk, peerR);
  Bytes pkt = make_hdr(s, H, W, C, B, k.enc, k.N); size_t hl = pkt.size(); pkt.resize(hl + TAG + L);
  hm().init(k.k_mac.data(), 32); hm().update(pkt.data(), hl); hm().update(P, L); hm().final(&pkt[hl]);
  BcKeys bk = bc_keys(s, k.k_enc.data(), &pkt[hl]); memcpy(&pkt[hl + TAG], P, L); bc_chain(bk, &pkt[hl + TAG], L, false);
  return pkt;
}

// ------------------------------------------------------------------ KEM + AEAD baselines (same KEM, header as AD)
static Bytes kem_aead(const Receiver& rk, EVP_PKEY* peerR, const char* alg, uint32_t H, uint32_t W, uint16_t C, uint8_t B, const uint8_t* P, size_t L) {
  const Suite& s = *rk.s; KemOut k = encap(s, rk.pk, peerR);
  Bytes pkt = make_hdr(s, H, W, C, B, k.enc, k.N); size_t hl = pkt.size();
  bool siv = !strcmp(alg, "AES-256-SIV"); size_t taglen = 16;
  pkt.resize(hl + taglen + L);
  EVP_CIPHER* ci = EVP_CIPHER_fetch(nullptr, alg, nullptr); if (!ci) die(alg);
  EVP_CIPHER_CTX* x = EVP_CIPHER_CTX_new(); int l; uint8_t iv[12] = {0};
  Bytes key = k.k_enc; if (siv) { Bytes k2 = hkdf_expand(k.k_enc.data(), lab(s, "siv64"), 64); key = k2; }
  if (!EVP_EncryptInit_ex2(x, ci, key.data(), siv ? nullptr : iv, nullptr)) die("aead init");
  if (!EVP_EncryptUpdate(x, nullptr, &l, pkt.data(), (int)hl)) die("aad");
  size_t off = 0; while (off < L) { int m = (int)std::min<size_t>(L - off, 1 << 30); if (!EVP_EncryptUpdate(x, &pkt[hl + taglen + off], &l, P + off, m)) die("aead upd"); off += m; }
  if (!EVP_EncryptFinal_ex(x, nullptr, &l)) die("aead final");
  if (!EVP_CIPHER_CTX_ctrl(x, EVP_CTRL_AEAD_GET_TAG, 16, &pkt[hl])) die("tag");
  EVP_CIPHER_CTX_free(x); EVP_CIPHER_free(ci); return pkt;
}

// ------------------------------------------------------------------ helpers
static Bytes unhex(const std::string& h) { Bytes b(h.size() / 2); for (size_t i = 0; i < b.size(); i++) b[i] = (uint8_t)std::stoul(h.substr(2 * i, 2), nullptr, 16); return b; }
static std::string hex(const Bytes& b) { static const char* d = "0123456789abcdef"; std::string s; for (auto c : b) { s += d[c >> 4]; s += d[c & 15]; } return s; }
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); size_t n = v.size(); return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }
static double mean(const std::vector<double>& v) { double a = 0; for (double x : v) a += x; return a / v.size(); }
static double ci95(const std::vector<double>& v) {   // half-width of the 95% confidence interval of the mean (normal approximation, n >= 100)
  double m = mean(v), q = 0; for (double x : v) q += (x - m) * (x - m); return 1.96 * std::sqrt(q / (v.size() - 1)) / std::sqrt((double)v.size()); }
static double pct(std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, (size_t)(p * v.size()))]; }
static long peak_rss_kb() { struct rusage u; getrusage(RUSAGE_SELF, &u); return u.ru_maxrss; }

// flat vectors: one record per line, "key=value" separated by spaces
static int run_vectors(const char* path) {
  std::ifstream f(path); std::string line; int ok = 0, bad = 0;
  if (!f) { fprintf(stderr, "vectors: cannot open %s\n", path); return 2; }
  while (std::getline(f, line)) {
    std::map<std::string, std::string> m; std::istringstream is(line); std::string kv;
    while (is >> kv) { auto e = kv.find('='); m[kv.substr(0, e)] = kv.substr(e + 1); }
    const Suite& s = suite_of(std::stoi(m["suite"]));
    if (m["type"] == "bc") { m["d"] = "01"; }
    Receiver rk{&s, m["type"] == "bc" ? nullptr : keypair_from(s, unhex(m["d"]), unhex(m["pk"])), unhex(m["pk"])};
    if (m["type"] == "bc") {
      Bytes ke = unhex(m["kenc"]), tau = unhex(m["tau"]), P = unhex(m["P"]); BcKeys bk = bc_keys(s, ke.data(), tau.data());
      Bytes x = P; bc_chain(bk, x.data(), x.size(), false); bool e1 = hex(x) == m["out"]; bc_chain(bk, x.data(), x.size(), true); bool e2 = x == P;
      printf("%-28s chain %s inverse %s\n", m["name"].c_str(), e1 ? "OK" : "MISMATCH", e2 ? "OK" : "MISMATCH"); (e1 && e2) ? ok++ : bad++; continue;
    }
    if (m["type"] == "pos") {
      EVP_PKEY* eph = keypair_from(s, unhex(m["r"]), unhex(m["R"])); Bytes N = unhex(m["N"]), P = unhex(m["P"]);
      EVP_PKEY* peer = pub_from_bytes(s, rk.pk.data(), rk.pk.size());
      Bytes pkt = encrypt(rk, peer, std::stoul(m["H"]), std::stoul(m["W"]), std::stoul(m["C"]), std::stoul(m["B"]), P.data(), P.size(), eph, &N);
      bool e1 = hex(pkt) == m["packet"]; if(!e1){ std::string a=hex(pkt), b=m["packet"]; size_t i=0; while(i<a.size()&&a[i]==b[i]) i++; fprintf(stderr,"len %zu %zu first diff at hex %zu\n",a.size(),b.size(),i);} Bytes back = decrypt(rk, unhex(m["packet"])); bool e2 = back == P;
      printf("%-28s encrypt %s decrypt %s\n", m["name"].c_str(), e1 ? "OK" : "MISMATCH", e2 ? "OK" : "MISMATCH");
      (e1 && e2) ? ok++ : bad++;
    } else {
      try { decrypt(rk, unhex(m["packet"])); printf("%-28s ACCEPTED (error)\n", m["name"].c_str()); bad++; }
      catch (Reject& e) { printf("%-28s rejected: %s\n", m["name"].c_str(), e.what()); ok++; }
    }
  }
  printf("vectors: %d ok, %d failed\n", ok, bad);
  if (ok + bad == 0) { fprintf(stderr, "vectors: no test vector was run\n"); return 2; }
  return bad != 0;
}

static int run_bench(int rounds, std::vector<size_t> sizes) {
  struct Cfg { std::string name; int suite; int kind; const char* alg; };
  std::vector<Cfg> cfgs = {{"ECDH-SIV enc", 1, 0, ""}, {"ECDH-SIV dec", 1, 1, ""}, {"ECDH-SIV-BC enc", 1, 2, ""},
    {"KEM+AES-256-GCM", 1, 3, "AES-256-GCM"}, {"KEM+ChaCha20-Poly1305", 1, 3, "ChaCha20-Poly1305"},
    {"KEM+AES-256-GCM-SIV", 1, 3, "AES-256-GCM-SIV"}, {"KEM+AES-256-SIV", 1, 3, "AES-256-SIV"},
    {"ECDH-SIV enc P-256", 2, 0, ""}, {"ECDH-SIV dec P-256", 2, 1, ""}, {"KEM only", 1, 4, ""}};
  std::mt19937 rng(7); printf("config,suite,L,rounds,mean_ms,ci95_ms,median_ms,p95_ms,MBps\n");
  for (size_t L : sizes) {
    Bytes P(L); rand_or_die(P.data(), L); uint32_t H = 1, W = (uint32_t)L;
    std::map<int, Receiver> rk; std::map<int, EVP_PKEY*> peer; std::map<int, Bytes> pkt;
    for (int sid : {1, 2}) { const Suite& s = suite_of(sid); EVP_PKEY* k = keygen(s); rk[sid] = Receiver{&s, k, enc_pub(k)}; peer[sid] = pub_from_bytes(s, rk[sid].pk.data(), rk[sid].pk.size());
      pkt[sid] = encrypt(rk[sid], peer[sid], H, W, 1, 8, P.data(), L); }
    std::vector<std::vector<double>> t(cfgs.size()); std::vector<int> order(cfgs.size()); for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
    for (int r = -10; r < rounds; r++) {
      std::shuffle(order.begin(), order.end(), rng);
      for (int i : order) { const Cfg& c = cfgs[i]; double t0 = now();
        if (c.kind == 0) encrypt(rk[c.suite], peer[c.suite], H, W, 1, 8, P.data(), L);
        else if (c.kind == 1) decrypt(rk[c.suite], pkt[c.suite]);
        else if (c.kind == 2) bc_encrypt(rk[c.suite], peer[c.suite], H, W, 1, 8, P.data(), L);
        else if (c.kind == 3) kem_aead(rk[c.suite], peer[c.suite], c.alg, H, W, 1, 8, P.data(), L);
        else encap(*rk[c.suite].s, rk[c.suite].pk, peer[c.suite]);
        double dt = now() - t0; if (r >= 0) t[i].push_back(dt); }
    }
    for (size_t i = 0; i < cfgs.size(); i++) { double mn = mean(t[i]); printf("%s,%d,%zu,%d,%.4f,%.4f,%.4f,%.4f,%.1f\n", cfgs[i].name.c_str(), cfgs[i].suite, L, rounds, mn, ci95(t[i]), median(t[i]), pct(t[i], 0.95), L / mn / 1e3); }
    fflush(stdout);
  }
  return 0;
}

static int run_breakdown(int rounds, size_t L) {
  const Suite& s = SUITE1; EVP_PKEY* k = keygen(s); Receiver rk{&s, k, enc_pub(k)}; EVP_PKEY* peer = pub_from_bytes(s, rk.pk.data(), rk.pk.size());
  Bytes P(L), out(L); rand_or_die(P.data(), L); std::vector<double> a, b, c, d;
  for (int r = -10; r < rounds; r++) {
    double t0 = now(); KemOut ko = encap(s, rk.pk, peer); double t1 = now();
    Bytes hdr = make_hdr(s, 1, (uint32_t)L, 1, 8, ko.enc, ko.N); uint8_t tau[32];
    hm().init(ko.k_mac.data(), 32); hm().update(hdr.data(), hdr.size()); hm().update(P.data(), L); hm().final(tau); double t2 = now();
    Bytes info = lab(s, "dem"); info.insert(info.end(), tau, tau + 32); Bytes kd = hkdf_expand(ko.k_enc.data(), info, 32); double t3 = now();
    chacha20_xor(kd.data(), ZERO16, P.data(), out.data(), L); double t4 = now();
    if (r >= 0) { a.push_back(t1 - t0); b.push_back(t2 - t1); c.push_back(t3 - t2); d.push_back(t4 - t3); }
  }
  printf("step,mean_ms,ci95_ms,median_ms\n");
  const char* nm[4] = {"KEM (keygen+ECDH+HKDF)", "HMAC tag", "DEM key", "ChaCha20"}; std::vector<double>* v[4] = {&a, &b, &c, &d};
  for (int i = 0; i < 4; i++) printf("%s,%.5f,%.5f,%.5f\n", nm[i], mean(*v[i]), ci95(*v[i]), median(*v[i]));
  return 0;
}

static int run_mem(int rounds, int sid, uint32_t H, uint32_t W, uint16_t C, uint8_t B) {
  const Suite& s = suite_of(sid); EVP_PKEY* k = keygen(s); Receiver rk{&s, k, enc_pub(k)}; EVP_PKEY* peer = pub_from_bytes(s, rk.pk.data(), rk.pk.size());
  size_t L = check_dims(H, W, C, B); long base = peak_rss_kb();
  Bytes P(L); rand_or_die(P.data(), std::min<size_t>(L, 1 << 30));
  std::vector<double> te, td; bool ok = true; long peak1 = 0;
  // Peak memory is that of the first encryption + decryption in a fresh process; in later runs the allocator's
  // reuse of freed blocks can add one more image-sized block that the scheme itself does not need.
  for (int r = -3; r < rounds; r++) {          // three warm-up runs, then the timed runs
    double t0 = now(); Bytes pkt = encrypt(rk, peer, H, W, C, B, P.data(), L); double t1 = now();
    Bytes back = decrypt(rk, pkt); double t2 = now();
    if (r == -3) peak1 = peak_rss_kb();
    if (r >= 0) { te.push_back(t1 - t0); td.push_back(t2 - t1); ok = ok && back == P; }
  }
  printf("suite=%d H=%u W=%u C=%u B=%u L=%zu rounds=%d enc_ms=%.3f enc_ci95_ms=%.3f dec_ms=%.3f dec_ci95_ms=%.3f peak_rss_MiB=%.1f base_MiB=%.1f ok=%d\n",
         sid, H, W, C, B, L, rounds, mean(te), ci95(te), mean(td), ci95(td), peak1 / 1024.0, base / 1024.0, ok);
  fflush(stdout);
  return 0;
}

int main(int argc, char** argv) {
  try {
    std::string m = argc > 1 ? argv[1] : "";
    if (m == "vectors") return run_vectors(argv[2]);
    if (m == "bench") { std::vector<size_t> sz; for (int i = 3; i < argc; i++) sz.push_back(std::stoull(argv[i])); return run_bench(std::stoi(argv[2]), sz); }
    if (m == "breakdown") return run_breakdown(std::stoi(argv[2]), std::stoull(argv[3]));
    if (m == "mem") return run_mem(std::stoi(argv[2]), std::stoi(argv[3]), std::stoul(argv[4]), std::stoul(argv[5]), std::stoul(argv[6]), std::stoul(argv[7]));
    fprintf(stderr, "usage: see header\n"); return 2;
  } catch (std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
