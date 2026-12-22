"""Generate numbers.tex and every results table of the paper from results/*.json, so that each number
appears once and comes from the raw results (paper/numbers.tex, paper/tables/*.tex)."""
import collections
import csv
import json
import os
import sys

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "..", "paper")
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
J = lambda n: json.load(open(os.path.join(R, n)))  # noqa: E731
macros = {}


def M(name, val):
    macros[name] = val


def fmt(x, d=2):
    return f"{x:,.{d}f}"



WARNINGS = []


def check(cond, what):
    """Report, but never suppress, a result that differs from what the paper's text states."""
    if not cond:
        WARNINGS.append(what)
        print(f"WARNING: the results differ from the paper's text: {what}", file=sys.stderr)

def sep(n):
    return f"{n:,}".replace(",", "{,}")


# ----------------------------------------------------------------- statistics
st = J("stats.json")
ca = J("corr_all.json")
rows_wu, rows_st = [], []
seen = set()
group_name = {"standard": "Standard", "highres": "High-resolution", "medical16": "16-bit medical"}
tot = collections.Counter()
for r in st:
    F = 65535 if r["B"] == 16 else 255
    key = (r["H"], r["W"], F)
    i = r["ideal"]
    if key not in seen:
        seen.add(key)
        rows_wu.append(f"{r['H']} $\\times$ {r['W']} & {r['B']} & {i['npcr_threshold']*100:.4f} & "
                       f"[{i['uaci_interval'][0]*100:.4f}, {i['uaci_interval'][1]*100:.4f}] \\\\")
    ent = r["entropy"]
    ent_s = f"{min(ent):.4f}" if max(ent) - min(ent) < 5e-5 else f"{min(ent):.4f}--{max(ent):.4f}"
    le = r.get("local_entropy")
    le_s = f"{sum(7.89939 <= x <= 7.90557 for x in le)}/{len(le)}" if le else "--"
    chi = r["chi2"]
    below = sum(x < r["chi2_crit"] for x in chi)
    chi_s = f"{min(chi):.1f}" if len(chi) == 1 else f"{min(chi):.1f}--{max(chi):.1f}"
    corr = ca[r["image"]]["max_abs"]
    dims = f"{r['H']}$\\times${r['W']}" + (f"$\\times${r['C']}" if r["C"] > 1 else "")
    rows_st.append(f"{r['image']} & {dims} & {r['B']} & {ent_s} & {le_s} & {below}/{len(chi)} ({chi_s}) & {corr:.4f} & "
                   f"{r['npcr_mean']*100:.4f} / {r['npcr_pass']}/{r['tests']} [{i['npcr_95'][0]}, {i['npcr_95'][1]}] & "
                   f"{r['uaci_mean']*100:.4f} / {r['uaci_pass']}/{r['tests']} [{i['uaci_95'][0]}, {i['uaci_95'][1]}] \\\\")
    g = r["group"]
    tot[g, "np"] += r["npcr_pass"]
    tot[g, "up"] += r["uaci_pass"]
    tot[g, "n"] += r["tests"]
    tot[g, "nd"] = tot.get((g, "nd"), np.zeros(4000, int)) + np.array(i["npcr_draws"])
    tot[g, "ud"] = tot.get((g, "ud"), np.zeros(4000, int)) + np.array(i["uaci_draws"])
    if r["image"] == "Baboon":
        M("cmpEnt", f"{np.mean(ent):.4f}")
        M("cmpCorr", f"{corr:.4f}")
        M("cmpNPCR", f"{r['npcr_mean']*100:.4f}")
        M("cmpUACI", f"{r['uaci_mean']*100:.4f}")
    if r["image"].startswith("CR-2"):
        M("crTwoNPCRpass", f"{r['npcr_pass']}/{r['tests']}")
        M("crTwoIdeal", f"[{i['npcr_95'][0]}, {i['npcr_95'][1]}]")
cx = J("cr2_extra.json")
M("crTwoExtra", f"{cx['trials']} further trials on CR-2 gave on average "
  f"{cx['equal_mean']:.2f} equal samples per trial against {cx['equal_expected']:.2f} expected, and {cx['npcr_pass']}/{cx['trials']} NPCR passes, "
  f"inside the ideal range [{cx['npcr_pass_95'][0]}, {cx['npcr_pass_95'][1]}]")
M("crTwoTrials", str(cx["trials"]))
q = lambda a: f"[{int(np.percentile(a, 2.5))}, {int(np.percentile(a, 97.5))}]"  # noqa: E731
tot_rows = []
for g in ("standard", "highres", "medical16"):
    tot_rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{group_name[g]} images, all tests}}}} & {tot[g,'np']}/{tot[g,'n']} {q(tot[g,'nd'])} & "
                    f"{tot[g,'up']}/{tot[g,'n']} {q(tot[g,'ud'])} \\\\")
    gm = {"standard": "Std", "highres": "Hr", "medical16": "Med"}[g]
    M(f"pass{gm}", f"{tot[g,'np']}/{tot[g,'n']} and {tot[g,'up']}/{tot[g,'n']}")
    M(f"ideal{gm}", f"{q(tot[g,'nd'])} and {q(tot[g,'ud'])}")
open(os.path.join(OUT, "tables", "wu.tex"), "w").write("\n".join(rows_wu) + "\n")
open(os.path.join(OUT, "tables", "stats.tex"), "w").write("\n".join(rows_st) + "\n\\midrule\n" + "\n".join(tot_rows) + "\n")
M("chiCritSixteen", f"{[r for r in st if r['B']==16][0]['chi2_crit']:.1f}")

# ----------------------------------------------------------------- NIST
ni = J("nist.json")["tests"]
nrows = []
for name, t in ni.items():
    nrows.append(f"{name}{' (' + str(t['statistics']) + ')' if t['statistics'] > 1 else ''} & {t['min_pass']}/{t['sequences']} & "
                 f"{t['min_PT']:.4f} & {'Pass' if t['passed'] else 'Fail'} \\\\")
open(os.path.join(OUT, "tables", "nist.tex"), "w").write("\n".join(nrows) + "\n")
nstat = sum(t["statistics"] for t in ni.values())
allpass = all(t["passed"] for t in ni.values())
re_ = [t for n, t in ni.items() if n.startswith("Random excursions")]
other = [t for n, t in ni.items() if not n.startswith("Random excursions")]
M("NISTsummary", f"{'All' if allpass else 'Not all'} {nstat} statistics pass (Table~S4): the lowest pass count is "
  f"{min(t['min_pass'] for t in other)}/100 for the tests other than the random excursions, and "
  f"{min(t['min_pass'] for t in re_)}/{re_[0]['sequences']} for the random-excursion tests, whose threshold is "
  f"{re_[0]['threshold']}/{re_[0]['sequences']}; the lowest uniformity P-value is {min(t['min_PT'] for t in ni.values()):.4f}.")
val = J("nist_validation.json")
lx = J("nist_longest_extra.json")
M("NISTvalid", "on 300 sequences from the operating system's generator every test passes except the longest-run test, at "
  f"{val['urandom']['Longest run of ones']['min_pass']}/300; on {sep(lx['sequences'])} further sequences its pass rate is "
  f"{lx['pass_rate']*100:.1f}\\%, and that of an ideal source, given the discrete statistic, is {lx['ideal_pass_prob']*100:.2f}\\%")

# ----------------------------------------------------------------- security
se = J("security.json")
t = se["tamper"]
M("NTAMPER", sep(se["all_modified_packets"][1]))
M("NTAMPERok", "all" if se["all_modified_packets"][0] == se["all_modified_packets"][1] else sep(se["all_modified_packets"][0]))
M("Nflips", sep(t["header_tag_bit_flips"][1]))
M("Nstruct", str(len(t["structural"])))
M("Nrandom", sep(t["random_byte_mods"][1]))
M("Ntamper", sep(t["tamper_total"][1]))
M("Npoints", str(se["points"]["total"][1]))
M("Nfixes", str(se["fixes"]["total"][1]))
M("packetBytes", sep(t["packet_bytes"]))
ks = se["key_sensitivity"]
M("ksR", f"{ks['r_bit'][0]*100:.2f}\\% / {ks['r_bit'][1]*100:.2f}\\%")
M("ksN", f"{ks['N_bit'][0]*100:.2f}\\% / {ks['N_bit'][1]*100:.2f}\\%")
M("ksPSNR", f"{ks['dB_bit_psnr_unverified']:.2f}")
M("kpaPSNR", f"{ks['kpa_mask_psnr']:.2f}")
M("cpaPSNR", f"{ks['cpa_lut_psnr']:.2f}")
av = se["avalanche"]
M("avIn", f"{av['input_mean']*100:.2f}")
M("avSD", f"{av['input_sd']*100:.2f}")
M("avR", f"{av['r_mean']*100:.2f}")
rb = se["robustness"]
M("robNoiseA", f"{rb['saltpepper_0.01']['psnr']:.2f}")
M("robNoiseB", f"{rb['saltpepper_0.05']['psnr']:.2f}")
M("robNoiseC", f"{rb['saltpepper_0.1']['psnr']:.2f}")
M("robCropA", f"{rb['occlusion_0.016']['psnr']:.2f}")
M("robCropB", f"{rb['occlusion_0.063']['psnr']:.2f}")
M("robCropC", f"{rb['occlusion_0.25']['psnr']:.2f}")
pr = se["predictable_r"]
M("predSec", f"{pr['seconds']:.1f}")
sr = se["session_reuse"]
rrows = []
names = {"AES-256-GCM": "KEM + AES-256-GCM", "ChaCha20-Poly1305": "KEM + ChaCha20-Poly1305",
         "AES-256-GCM-SIV": "KEM + AES-256-GCM-SIV", "AES-256-SIV": "KEM + AES-256-SIV", "ECDH-SIV": "\\textbf{ECDH-SIV}"}
for sch, cases in sr.items():
    cells = []
    for case in ("N repeated, r fresh", "r repeated, N fresh", "r and N repeated"):
        v = cases[case]
        cells.append(f"{v['corr']:.4f}{'\\textsuperscript{*}' if v['exact_xor'] else ''} & {v['npcr']*100:.4f}")
    rrows.append(f"{names[sch]} & " + " & ".join(cells) + " \\\\")
open(os.path.join(OUT, "tables", "reuse.tex"), "w").write("\n".join(rrows) + "\n")

# ----------------------------------------------------------------- chaining and published designs
ch = J("chaining.json")
nu = ch["npcr_uaci"]
for k, nm in (("xor", "xor"), ("bc_siv", "bc"), ("bc_fixed", "bcf")):
    M(f"{nm}NPCR", f"{nu[k][0]*100:.2f}")
    M(f"{nm}UACI", f"{nu[k][1]*100:.2f}")
pdj = J("pubdiff.json")
ex = pdj["exact_bitflip_npcr_percent"]
for nm, mac in (("Gao 2021", "Gao"), ("Li 2024", "Li"), ("Haider 2025", "Ha")):
    p = pdj[nm]
    d = 4 if p["npcr_mean"] < 0.01 else 2
    M(f"pub{mac}NU", f"{p['npcr_mean']*100:.{d}f} / {p['uaci_mean']*100:.{d}f}")
    M(f"pub{mac}Wu", f"{p['wu_n']} / {p['wu_u']} / {p['wu_both']}")
    M(f"pub{mac}BF", f"{p['bitflip_npcr_mean']*100:.{d}f} / {ex[nm]:.{4 if ex[nm] < 0.01 else 2}f}")

# ----------------------------------------------------------------- C++ benchmark
rows = list(csv.DictReader(open(os.path.join(R, "cpp_bench.csv"))))
cb = collections.defaultdict(list)
cbx = {}
for r in rows:
    cb[(r["config"].split("-")[0], r["scheme"], int(r["L"]))].append(float(r["mean_ms"]))
    cbx[(r["config"].split("-")[0], r["scheme"], int(r["L"]))] = r
C = lambda cfg, s, L: float(np.mean(cb[(cfg, s, L)]))  # noqa: E731
M("cppSIVenc", f"{C('on','ECDH-SIV enc',786432):.2f}")
M("cppSIVdec", f"{C('on','ECDH-SIV dec',786432):.2f}")
M("cppBCenc", f"{C('on','ECDH-SIV-BC enc',786432):.2f}")
ex_ = C('on', 'ECDH-SIV-BC enc', 786432) - C('on', 'ECDH-SIV enc', 786432)
M("cppBCextra", f"{ex_:.1f} ms ({ex_ / C('on','ECDH-SIV enc',786432) * 100:.0f}\\%)")
rat = [C("alloff", "KEM+AES-256-GCM-SIV", L) / C("alloff", "ECDH-SIV enc", L) for L in (786432, 3145728, 12582912)]
M("gcmsivAllOffRange", f"{min(rat):.1f} to {max(rat):.1f}")
rat2 = [C("aesoff", "KEM+AES-256-GCM-SIV", L) / C("aesoff", "ECDH-SIV enc", L) for L in (786432, 3145728, 12582912)]
M("gcmsivAesOffRange", f"{min(rat2):.1f} to {max(rat2):.1f}")
rat3 = [C("noasm", "KEM+AES-256-GCM-SIV", L) / C("noasm", "ECDH-SIV enc", L) for L in (786432, 3145728, 12582912)]
M("gcmsivNoasmRange", f"{min(rat3):.1f} to {max(rat3):.1f}")
rat4 = [C("on", "KEM+AES-256-GCM-SIV", L) / C("on", "ECDH-SIV enc", L) for L in (786432, 3145728, 12582912)]
M("gcmsivOnRange", f"{min(rat4):.1f} to {max(rat4):.1f}")
schemes = ["ECDH-SIV enc", "ECDH-SIV dec", "ECDH-SIV enc P-256", "ECDH-SIV-BC enc", "KEM+AES-256-GCM-SIV",
           "KEM+AES-256-SIV", "KEM+AES-256-GCM", "KEM+ChaCha20-Poly1305", "KEM only"]
label = {"ECDH-SIV enc": "\\textbf{ECDH-SIV} encryption", "ECDH-SIV dec": "\\textbf{ECDH-SIV} decryption",
         "ECDH-SIV enc P-256": "ECDH-SIV encryption, suite 2 (P-256)", "ECDH-SIV-BC enc": "ECDH-SIV-BC encryption",
         "KEM+AES-256-GCM-SIV": "KEM + AES-256-GCM-SIV", "KEM+AES-256-SIV": "KEM + AES-256-SIV",
         "KEM+AES-256-GCM": "KEM + AES-256-GCM", "KEM+ChaCha20-Poly1305": "KEM + ChaCha20-Poly1305", "KEM only": "KEM only (suite 1)"}
cr = []
for s in schemes:
    cells = [f"{C(cfg, s, L):.2f}" for L in (786432, 12582912) for cfg in ("on", "aesoff", "alloff", "noasm")]
    cr.append(f"{label[s]} & " + " & ".join(cells) + " \\\\")
open(os.path.join(OUT, "tables", "cppbench.tex"), "w").write("\n".join(cr) + "\n")
# scaling data for the figure
scal = {cfg: {s: [(L, C(cfg, s, L)) for L in (65536, 786432, 3145728, 12582912, 50331648)] for s in schemes} for cfg in ("on", "aesoff", "alloff", "noasm")}
json.dump(scal, open(os.path.join(R, "scaling.json"), "w"), indent=1)
# precision of the means: largest 95% CI half-width and largest mean/median gap, relative to the mean
_ci = [float(r["ci95_ms"]) / float(r["mean_ms"]) for r in cbx.values()]
check(all(int(r["rounds"]) == 1000 for r in cbx.values()), "the paper states 1,000 runs for every C++ timing")
_cib = [float(r["ci95_ms"]) / float(r["mean_ms"]) for r in cbx.values() if int(r["L"]) > 12582912]
_mm = [abs(float(r["mean_ms"]) - float(r["median_ms"])) / float(r["mean_ms"]) for r in cbx.values() if int(r["L"]) <= 12582912]
M("cppRounds", f"{int([r for r in cbx.values() if int(r['L']) == 786432][0]['rounds']):,}".replace(",", "{,}"))
M("cppRoundsBig", str(int([r for r in cbx.values() if int(r['L']) == 50331648][0]['rounds'])))
M("cppCI", f"{max(_ci)*100:.1f}")
M("cppCIBig", f"{max(_cib)*100:.1f}")
M("cppMeanMed", f"{max(_mm)*100:.0f}")
br = {r.split(",")[0]: float(r.split(",")[1]) for r in open(os.path.join(R, "cpp_breakdown.csv")).read().split("\n")[1:] if r}
bra = {r.split(",")[0]: float(r.split(",")[1]) for r in open(os.path.join(R, "cpp_breakdown_alloff.csv")).read().split("\n")[1:] if r}
brows = [f"{k} & {br[k]:.4f} & {bra[k]:.4f} \\\\" for k in br]
open(os.path.join(OUT, "tables", "breakdown.tex"), "w").write("\n".join(brows) + "\n")
M("demKeyUs", f"{br['DEM key']*1000:.1f}")
kk = [k for k in br if k.startswith("KEM")][0]
M("bdOn", f"{br[kk]:.2f} ms on the KEM (key generation, ECDH and HKDF), {br['HMAC tag']:.2f} ms on the HMAC tag, \\demKeyUs\\ \\textmu s on deriving the ChaCha20 key from the tag and {br['ChaCha20']:.2f} ms on the keystream")
M("bdOff", f"{bra[kk]:.2f}, {bra['HMAC tag']:.2f}, {bra['DEM key']:.3f} and {bra['ChaCha20']:.2f} ms")

# ----------------------------------------------------------------- Python timings
py = {}
pyx = []
for cfg in ("on", "aesoff", "alloff"):
    for r in J(f"timing_py_{cfg}.json"):
        py[(cfg, r["job"], r["L"])] = r["mean_ms"]
        pyx.append(r)
prows = []
jobs = ["KEM suite 1", "KEM suite 2", "KEM suite 3 (hybrid)", "DEM ECDH-SIV", "DEM AES-256-GCM-SIV", "DEM AES-256-SIV",
        "DEM AES-256-GCM", "DEM ChaCha20-Poly1305", "ECDH-SIV enc suite 1", "ECDH-SIV dec suite 1",
        "ECDH-SIV enc suite 2", "ECDH-SIV enc suite 3", "ECDH-SIV dec suite 3"]
for j in jobs:
    cells = [f"{py[(cfg, j, L)]:.2f}" for L in (786432, 12582912) for cfg in ("on", "alloff")]
    prows.append(f"{j.replace('DEM ', 'Data layer: ').replace('KEM suite', 'KEM, suite').replace('ECDH-SIV enc suite', 'ECDH-SIV encryption, suite').replace('ECDH-SIV dec suite', 'ECDH-SIV decryption, suite')} & "
                 + " & ".join(cells) + " \\\\")
open(os.path.join(OUT, "tables", "pybench.tex"), "w").write("\n".join(prows) + "\n")
check(all(r["rounds"] == 1000 for r in pyx), "the paper states 1,000 runs for every Python timing")
M("pyRounds", f"{pyx[0]['rounds']:,}".replace(",", "{,}"))
M("pyCI", f"{max(r['ci95_ms'] / r['mean_ms'] for r in pyx)*100:.1f}")
M("pySIVenc", f"{py[('on','ECDH-SIV enc suite 1',786432)]:.2f}")
_gain = []
for _L in (65536, 786432, 3145728, 12582912):
    for _cj, _pj in (("ECDH-SIV enc", "ECDH-SIV enc suite 1"), ("ECDH-SIV dec", "ECDH-SIV dec suite 1")):
        _c = cbx[("on", _cj, _L)]; _p = [r for r in pyx if r["config"] == "on" and r["job"] == _pj and r["L"] == _L][0]
        check(float(_c["mean_ms"]) + float(_c["ci95_ms"]) < _p["mean_ms"] - _p["ci95_ms"], f"C++ faster than Python with non-overlapping CIs ({_cj}, {_L} bytes)")
        _gain.append(1 - float(_c["mean_ms"]) / _p["mean_ms"])
_sv = [cbx[("on", "KEM+AES-256-SIV", L)] for L in (786432, 3145728, 12582912, 50331648)]
_se = [cbx[("on", "ECDH-SIV enc", L)] for L in (786432, 3145728, 12582912, 50331648)]
M("sivOnGain", f"{max(1 - float(e['mean_ms']) / float(v['mean_ms']) for v, e in zip(_sv, _se))*100:.0f}")
M("cppPyGain", f"{min(_gain)*100:.0f} to {max(_gain)*100:.0f}")
M("cppSIVencCI", f"{float(cbx[('on','ECDH-SIV enc',786432)]['ci95_ms']):.3f}")
M("pySIVencCI", f"{[r for r in pyx if r['config']=='on' and r['job']=='ECDH-SIV enc suite 1' and r['L']==786432][0]['ci95_ms']:.3f}")
def _pyr(cfg):
    r = [(py[(cfg, 'KEM suite 1', L)] + py[(cfg, 'DEM AES-256-GCM-SIV', L)]) / py[(cfg, 'ECDH-SIV enc suite 1', L)] for L in (786432, 3145728, 12582912)]
    return f"{min(r):.1f} to {max(r):.1f}"
M("pyRatioOn", _pyr("on"))
M("pyRatioOff", _pyr("alloff"))
M("kemSuiteFactor", f"{py[('on','KEM suite 1',786432)] / py[('on','KEM suite 2',786432)]:.0f}")
M("hybridExtra", f"{py[('on','KEM suite 3 (hybrid)',786432)] - py[('on','KEM suite 1',786432)]:.2f}")

# ----------------------------------------------------------------- memory
mrows = []
for line in open(os.path.join(R, "cpp_mem.txt")):
    kv = dict(x.split("=") for x in line.split())
    L = int(kv["L"])
    mrows.append(f"{kv['H']} $\\times$ {kv['W']} $\\times$ {kv['C']} & {kv['B']} & {L/2**20:.1f} & {float(kv['enc_ms']):.1f} & "
                 f"{float(kv['dec_ms']):.1f} & {float(kv['peak_rss_MiB']):.1f} & {(float(kv['peak_rss_MiB'])-float(kv['base_MiB']))/(L/2**20):.2f} \\\\")
open(os.path.join(OUT, "tables", "mem.tex"), "w").write("\n".join(mrows) + "\n")
_mm = [dict(x.split("=") for x in line.split()) for line in open(os.path.join(R, "cpp_mem.txt"))]
check(all(m.get("rounds") == "1000" for m in _mm), "the paper states 1,000 runs for the memory table")
assert all(m["ok"] == "1" for m in _mm), "a memory run did not decrypt to the original image"
_big = max(_mm, key=lambda k: int(k["L"]))
M("memBigMiB", f"{int(_big['L'])/2**20:.0f}")
M("memBigEnc", f"{float(_big['enc_ms'])/1000:.1f}")
M("memBigPeak", f"{float(_big['peak_rss_MiB']):.0f}")
_bpb = [(float(k['peak_rss_MiB']) - float(k['base_MiB'])) / (int(k['L']) / 2**20) for k in _mm if int(k['L']) >= 2**22]
M("memBytesPerByte", f"{min(_bpb):.1f}" if f"{min(_bpb):.1f}" == f"{max(_bpb):.1f}" else f"{min(_bpb):.1f} to {max(_bpb):.1f}")

# ----------------------------------------------------------------- baselines
bl = J("baselines.json")["rows"]
brows = []
for r in bl:
    brows.append(f"{r['scheme']} & {r['size'].replace('x', ' $\\times$ ')} & {r['setup_ms']:.2f} & {r['bulk_ms']:.2f} & {r['MBps']:.1f} & {sep(int(r['expansion_B']))} \\\\")
open(os.path.join(OUT, "tables", "baselines.tex"), "w").write("\n".join(brows) + "\n")
_own = [r for r in bl if r["scheme"].startswith("ECDH-SIV")]
M("baseSetupRange", f"{min(r['setup_ms'] for r in _own):.1f} to {max(r['setup_ms'] for r in _own):.1f}")
M("baseMBpsMax", f"{max(r['MBps'] for r in _own):.0f}")
_ob = [r for r in _own if r["size"].startswith("2048")][0]
_db = [r for r in bl if r["scheme"].startswith("Dawahdeh") and r["size"].startswith("2048")][0]
check(_ob["MBps"] > _db["MBps"], "text of Section 7.11 assumes ECDH-SIV is fastest at 2048")
M("baseDawGap", f"{(1 - _db['MBps'] / _ob['MBps']) * 100:.0f}")
M("baseOwnBig", f"{_ob['total_ms']:.2f}"); M("baseOwnBigCI", f"{_ob['total_ci95_ms']:.2f}")
M("baseDawBig", f"{_db['total_ms']:.2f}"); M("baseDawBigCI", f"{_db['total_ci95_ms']:.2f}")
check(all(r["rounds"] == 1000 for r in bl), "the paper states 1,000 runs for every baseline")
M("baseRounds", f"{_ob['rounds']:,}".replace(",", "{,}"))
M("baseMBpsBig", f"{[r for r in _own if r['size'].startswith('2048')][0]['MBps']:.0f}")

# ----------------------------------------------------------------- case study
cs = J("case.json")
M("caseEnc", f"{cs['sender_ms']:.1f}")
M("caseDec", f"{cs['receiver_ms']:.1f}")
M("caseFile", sep(cs["file_bytes"]))
M("caseManifest", str(cs["manifest_bytes"]))
M("caseEnvelope", str(cs["envelope_bytes"]))
M("caseReject", f"{cs['reject_forged_envelope_ms']:.2f}")
M("caseRejectBody", f"{cs['reject_modified_body_ms']:.1f}")

_sp = {}
for line in open(os.path.join(R, "openssl_speed.txt")):
    cfg, alg, v = line.split()
    _sp[(cfg, alg)] = float(v) / 1000          # MB/s
M("speedGCM", f"{_sp[('alloff', 'aes-256-gcm')]:.0f}")
M("speedChaCha", f"{_sp[('alloff', 'chacha20')]:.0f}")
M("speedSHA", f"{_sp[('alloff', 'sha256')]:.0f}")

with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    f.write("% generated by experiments/make_tables.py from results/*.json -- do not edit by hand\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(macros), "macros;", "tables in", os.path.join(OUT, "tables"))
for k in ("NTAMPER", "cppSIVenc", "gcmsivAllOffRange", "gcmsivAesOffRange", "gcmsivNoasmRange", "gcmsivOnRange", "cppBCextra", "pySIVenc", "hybridExtra", "cppCI", "cppMeanMed", "pyCI"):
    print(k, macros[k])

if WARNINGS:
    print(f"{len(WARNINGS)} result(s) differ from the paper's text; the tables above report the measured values.", file=sys.stderr)
