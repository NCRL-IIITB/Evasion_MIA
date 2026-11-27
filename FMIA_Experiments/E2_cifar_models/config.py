"""E2 — Generalisation across datasets and victim architectures (CIFAR-10, CIFAR-100).

Question: does CF-MIA beat the existing attacks for every victim architecture and
for a harder dataset (CIFAR-100, 100 classes, stronger memorisation), both for
standard and adversarially trained victims?
"""
EXPERIMENT = "E2_cifar_models"
DESCRIPTION = """
**E2 — datasets × architectures.** CIFAR-10 with ResNet-18, WRN-16-4 and VGG-11; CIFAR-100 with
ResNet-18 and WRN-16-4; each with standard training (`*_std`) and N-FGSM adversarial training
at ε = 8/255 (`*_at`).  Ten models per family (two are surrogate "sources"), each trained on a
random half of the 50k training images.  Per family: grey-box (same architecture and recipe),
white-box (victim gradients) and black-box (references of the other architectures).

v2 adds an ε sweep for CIFAR-10 WRN-16-4 / VGG-11 and CIFAR-100 ResNet-18 / WRN-16-4: N-FGSM at
ε ∈ {2, 4, 16}/255 (`*_at2`, `*_at4`, `*_at16`, eight models each).  Sweep settings `SW_*` attack
every ε of one architecture identically: grey-box, 7 references of the target's own recipe, and
the standard and ε = 8 surrogates of that architecture.
"""

DATASETS = {
    "cifar10": dict(n_pop=None, n_test=None, extract_bs=500, evasion_eps=[2, 8], robust_eps=8,
                    transfer_src="c10_r18_std", n_strong=1000),
    "cifar100": dict(n_pop=None, n_test=None, extract_bs=500, evasion_eps=[2, 8], robust_eps=8,
                     transfer_src="c100_r18_std", n_strong=1000),
}

TRAIN = dict(epochs=50, batch=256, lr=0.1, wd=5e-4, aug=True)
AT = dict(method="nfgsm", eps=8)
ARCHS = {"c10": [("r18", "resnet18"), ("wrn", "wrn16_4"), ("vgg", "vgg11")],
         "c100": [("r18", "resnet18"), ("wrn", "wrn16_4")]}
DS_OF = {"c10": "cifar10", "c100": "cifar100"}

FAMILIES = []
for _d, _archs in ARCHS.items():
    for _short, _arch in _archs:
        for _t, _tr in (("std", {}), ("at", AT)):
            FAMILIES.append(dict(name=f"{_d}_{_short}_{_t}", dataset=DS_OF[_d], arch=_arch, train=dict(_tr),
                                 n_models=10, n_sources=2))
ORIG_FAMILIES = [f["name"] for f in FAMILIES]     # probes and their surrogates: these families only

# v2: ε sweep.  New families have no sources (they reuse the surrogates above).
SWEEP_EPS = [2, 4, 16]
SWEEP_ARCHS = [("c10", "wrn", "wrn16_4"), ("c10", "vgg", "vgg11"), ("c100", "r18", "resnet18"),
               ("c100", "wrn", "wrn16_4")]
for _d, _short, _arch in SWEEP_ARCHS:
    for _e in SWEEP_EPS:
        FAMILIES.append(dict(name=f"{_d}_{_short}_at{_e}", dataset=DS_OF[_d], arch=_arch,
                             train=dict(method="nfgsm", eps=_e), n_models=8, n_sources=0))


def _probes(d):
    fams = [f for f in ORIG_FAMILIES if f.startswith(d + "_")]
    return ([{"kind": "hflip"}, {"kind": "augset"},
             {"kind": "gauss", "sigma": [0.02], "k": 8},
             {"kind": "self_fgsm", "eps": [2, 8], "vec": [2]},
             {"kind": "self_pgd", "eps": [8], "steps": 10}] +
            [{"kind": "tr_fgsm", "src": f, "eps": [2, 8], "vec": [2]} for f in fams])


PROBES = {DS_OF[d]: _probes(d) for d in ARCHS}


def _settings():
    out = []
    for d, archs in ARCHS.items():
        for short, _ in archs:
            for t in ("std", "at"):
                F = f"{d}_{short}_{t}"
                others = [f"{d}_{o}_{t}" for o, _ in archs if o != short]
                out += [
                    dict(name=f"GB_{F}", access="grey", target=F, refs=[F], sources=[F], detail=False),
                    dict(name=f"WB_{F}", access="white", target=F, refs=[F], sources=[F], white_box=True,
                         detail=False),
                    dict(name=f"BB_{F}", access="black", target=F, refs=others, sources=others[:1], detail=False,
                         note=f"References: {', '.join(others)}; transfer surrogates: {others[0]}."),
                ]
    for s in out:
        s["n_targets"] = 3
    for d, short, _ in SWEEP_ARCHS:                         # ε-sweep settings, one per point
        for F in _sweep_families(d, short):
            out.append(dict(name=f"SW_{F}", access="grey", target=F, refs=[F],
                            sources=[f"{d}_{short}_std", f"{d}_{short}_at"], n_targets=3, n_refs=7,
                            detail=False, note="ε sweep: identical attacker for every ε of this architecture."))
    return out


def _sweep_families(d, short):
    return [f"{d}_{short}_std"] + [f"{d}_{short}_at{e}" for e in SWEEP_EPS if e < 8] + [f"{d}_{short}_at"] + \
           [f"{d}_{short}_at{e}" for e in SWEEP_EPS if e > 8]


def _eps_of(F):
    return 0 if F.endswith("_std") else (8 if F.endswith("_at") else int(F.rsplit("_at", 1)[1]))


SETTINGS = _settings()
SMOKE = dict(n_pop=1500, n_test=500, epochs=2, max_models=5)
_NAMES = {"c10": "CIFAR-10", "c100": "CIFAR-100", "wrn": "WRN-16-4", "vgg": "VGG-11", "r18": "ResNet-18"}
REPORT = {"sweeps": [dict(title=f"{_NAMES[d]} {_NAMES[short]}, N-FGSM",
                          points=[(_eps_of(F), F, f"SW_{F}") for F in _sweep_families(d, short)])
                     for d, short, _ in SWEEP_ARCHS]}
