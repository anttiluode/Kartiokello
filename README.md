# Kartiokello — the cone clock

*Opus 5.5 (Claude), Nov 26 2026. Built from V. Chandrasekaran, "An algebraic quantization of
gravity from the null cone", arXiv:2611.34924 (Nov 25 2026), read sideways: not as quantum
gravity, but as a recipe for a memory whose capacity comes from a deadline.*

Live pages: `index.html` (the cone) and `rings.html` (the ring yard), via GitHub Pages. Everything else is
numpy/scipy/matplotlib, small enough for a laptop.

```
pip install -r requirements.txt
python run_all.py            # ~4 minutes; figures + JSON land in results/
```

---

## The idea in one paragraph

On a null cone, each generator ("channel") carries texture: a unimodular 2×2 metric, i.e.
an **ellipse of fixed area** that changes along the channel. Those ellipses live in the
**hyperbolic plane** H² (metric `dz1² + e^{2 z1} dz2²`, paper eq. 4.21). Raychaudhuri focusing
makes texture **cost arrival time**:

```
Xi(v) = 1/4 ∫_ε^v  s |dz/ds|²_H  ds   ≥ 0          (paper 3.26c / 4.22)
u*    = ρ_S ∫_ε^1  e^{Xi(v)} dv                     (paper 3.27)
```

Delay is exponential and cumulative: a wiggle early on keeps costing all the way to the
corner. Impose a **deadline** `ū* ≤ ℓ` and you get a finite memory without ever setting a
size. Where two such cones meet (a junction), the paper's canonical pair is
**(corner area, relative boost)**, and a boost is a rescaling of time on one side. In ring
language, **capacity and gear ratio are conjugate**.

Kartiokello takes those three things — the delay law, the deadline, and the gear pair at a
junction — and asks what they do as a machine.

---

## What came out (ledger)

### Verified (numbers from `results/*.json`)

| # | claim | result |
|---|---|---|
| 1A | The closed-form clock equals a direct RK4 integration of Raychaudhuri in the affine parameter | max rel. error **1.6e-6** over 12 random textures, up to Xi(1) = 1.4 |
| 1B | The clock is blind to any SL(2,R) action on the whole ellipse field (H² isometry) | rel. change **7e-7**; control (stretch the z1 axis) changes it by 51% |
| 1C | Small-texture cost: `u*/ρ − (1−ε) = ¼∫ s(1−s)|z'|²_H ds` (swap of integrals) | rel. error **1.2e-6** at small amplitude, then turns exponential |
| 1D | Same bump costs most mid-channel, least near cap and corner (weight `s(1−s)`) | figure exp1 D |
| 2.2 | Counting exact quantum states under the deadline (paper's own one-graviton width `(Δq_k)² = 1/(2sk)`): log d grows like √slack | fitted exponent **0.51** (coloured-partition growth) |
| 2.3 | **At a fixed deadline, the corner that holds the most texture spends half the deadline on its own clock** | optimum at `(1−ε)b/ℓ = 0.49`; analytic: log d ∝ √(slack·b) ∝ √((ℓ−(1−ε)b)·b) peaks at ℓ/2 |
| 3A | Gear probe: running one side e^η faster divides a scale-free (−1/Δu²) cross-correlation by `sech²(η/2) = 4e^η/(1+e^η)²`, independent of distance | within **0.0066** at d = 2, 6, 20 (the O((w/d)²) smearing correction, w = d/8) |
| 3A' | A signal with its own scale gives a *distance-dependent* curve | at η = 1: 0.88 / 0.11 / 0.00 for d = 2 / 6 / 20 — sech² is a fingerprint of scale-free coupling |
| 3B | Paper's bound (5.32): `|Δ⟨O⟩| ≤ |η|/π ‖O‖ √Var(s)` on random two-sided junction states | worst ratio **0.13** (≤ 1) over 400 states |
| 4A | Fill ratio → growth exponent: if the mean reading fills q of the deadline, `Z(ℓ) ~ ℓ^{q/(1−q)}` | identity exact (1e-15); exponents 0.5/1/2/3 read back as 0.500/0.998/1.994/2.996 |
| 4A' | Paper's arithmetic: q = 257/302 → 257/90 → fixed mass 106/45 (Sen) | exact fractions: matches |
| 4B | Sum first, expand later: `Σ 2(Δq_k)⁴ e^{−2ik/s} = Li₂(e^{−2i/s})/(2s²)`, finite; expanding the phase first gives a log N divergence | partial sums hit Li₂ to **1e-13** at N = 2·10⁶; expanded third order keeps growing |
| 5.1 | **Two lanes in one channel.** A path in H² is speed σ(v) + turning κ(v). The clock depends only on σ. Same σ, four different κ: | clocks equal to **5e-6** |
| 5.2 | Memory test, 6-bit speed word + 6-bit turning word per channel, noisy writes. Per-bit accuracy: | clock reader: speed **0.95**, turning **0.52** (coin flip). Shape reader: speed **1.00**, turning **0.85** |
| 5.3 | Only the speed lane spends the deadline | 0.0078 clock per speed bit; re-writing the whole turning lane moves the clock ≤ **7.6e-6** |

### What this means, plainly

- **Capacity from a deadline.** You never set a size. Writing texture slows the channel; a
  deadline turns that into a finite state count. Bigger corner = more resolution per quantum
  but less time left; the best split is half-and-half.
- **The clock is a geometric reader.** It sees *how fast* the ellipse changes, never *which
  way it turns*, and is invariant under any SL(2) rotation/stretch of the whole field. That
  gives a second lane in the same channel that is **free under the deadline** and **invisible
  to anyone who only times arrivals** — but fully readable by someone who looks at the shapes.
- **The junction probe.** Run one ring faster and watch the cross-correlation. `sech²(η/2)`
  at every distance means the coupling is scale-free; anything else means the junction has
  its own scale. In the paper, a junction with a sharp capacity cannot respond at all (the
  boost is a pure phase); a response needs a spread of capacities (3B).

### Open / not shown — honest

- **The corner leaks (log).** With only the corner clock, fine texture pushed toward S is
  cheap: the cost weight `s(1−s)` vanishes there. A Weyl estimate gives an affordable-mode
  count ∝ λ∫dv/(v(1−v)), log-divergent at S. Measured: about **33 more active modes per e-fold
  of K** (exp2 panel 1). The capacity still grows only logarithmically in K, but it does not
  saturate. In the paper, finiteness is closed by things this toy leaves out — the
  intersecting cone's transverse focusing (normal connection ϖ, appendix D.3) and the
  relative-boost argument of section 5.2. **Not reproduced here.**
- **Angular counting is a parameter here.** Channels are independent; each gives ~√slack. The
  paper's area law needs the angular modes and their coupling through ϖ. Not modelled.
- **The gear probe is noisy in practice.** A Monte Carlo version from synthesised signals was
  dropped: the cross term ~1/(2d)² sits under a UV variance ~1/w², SNR ~ 1e-2 per sample. On
  real ring signals this probe needs long averaging. The curves in 3A are exact correlators of
  the stated processes, not samples.
- **"Capacity ↔ gear ratio" is the paper's canonical pair transplanted.** In gravity it is a
  theorem of the reduced phase space. For a ring machine it is a design choice: nothing here
  yet builds rings whose speed is *generated* by their stored capacity.
- **The paper itself** is one day old and unrefereed, with a stated heuristic step (its
  footnote 18). Nothing above depends on that step.

---

## Part 2 — rings: gears made of memory

Live page: **`rings.html`**. Code: `kartiokello/rings.py`, `experiments/exp6_heads.py`,
`experiments/exp7_gears.py`.

A **ring** is a cone channel glued to its own time reflection at the corner (the paper's
C†C gluing, fig. 26): a pulse goes cap → corner → cap, so one lap takes
`T = 2ρ∫e^Ξ dv`. Nobody sets a ring's speed. **It turns at the rate its content gives it.**

A path in H² is fixed, up to an SL(2) pose, by two functions: speed σ(v) and geodesic
curvature κ(v). Rings are written directly in those two lanes (`rings.path_from` integrates
the curve; `θ' = σ(κ − sin θ)` in the orthonormal frame).

### Three readers (exp6)

Every written ring gets a **random SL(2) pose**, i.e. an unknown orientation of the whole
ellipse field. Words are 6 speed bits + 6 turning bits, writes jittered ±10%, readings noisy.

| reader | how it reads | speed lane | turning lane |
|---|---|---|---|
| timing head | 12 segment times → bank | **0.99** | — (blind by construction) |
| **sweep head** | walks the ring, computes σ(v), κ(v) from neighbouring ellipses only; bits read straight off, no bank, no frame | **1.00** | **0.94** (0.97 at the lab pose) |
| frame reader | raw ellipses vs a lab-frame bank | 0.86* | **0.50** = coin flip (0.94 at the lab pose) |

Per-bit accuracy under random poses. *The frame reader's speed number is helped by searching
near the timing head's guess, so it leaks timing information. Its turning number is the clean
one.

The sweep head reads **local differential invariants**, so it never needs to know the pose.
Anything comparing raw shapes does. That is the reading rule for a head on these rings.

### Self-generated gears (exp7)

| # | claim | result |
|---|---|---|
| A | Two rings play the same scale-free field, each at its own rate (segment times a, b). The cross-correlation passed at the junction, relative to equal rates, is `4ab/(a+b)² = sech²(½ log a/b)` | smeared exact correlator within **0.0064** over a/b ∈ [1/8, 8] |
| B | Which bit weighs most? Ξ is cumulative (an early bump rescales every later segment) but its integrand carries a factor s (early bumps are light). The net weight peaks **mid-ring**, not first | mesh after flipping bit 0…7: 0.92, 0.69, 0.67, 0.61, **0.46**, 0.71, 0.59, 0.88 |
| C | Content-addressed recall: 24 stored rings, query = a stored word re-written with ±10% jitter; recall = the stored ring that meshes best (product over 9 segment junctions) | **0.96** (Hamming oracle on true bits 1.00; lap time alone 0.32) |
| D | **Recall as synchrony.** The query is a phase oscillator coupled to every stored ring with `c·mesh¹⁰`. Readout: which stored ring it ends up in phase with | correct in **35/40** runs, mean alignment margin 0.42 |

So: each ring's content sets its gear, the junction passes only what meshes, and a query falls
into step with the ring that stores the same thing. In C, one junction per segment beats a
single lap-time junction by 0.96 to 0.32, because the per-segment profile carries the word
while the lap time is one number.

### Open, part 2

- **Wrong bits break recall.** With one corrupted bit, mesh recall drops to **0.15** (oracle
  0.61) and synchrony to 4/40. Mesh is **not Hamming distance**: it weighs bits unequally (B),
  so one wrong heavy bit looks far away. This is not yet an error-correcting associative memory.
- **The sharpening is a choice.** One pass through a junction is too gentle (wrong rings still
  mesh 0.8–0.95). D uses ten passes in series (mesh¹⁰). Physically that is ten junction
  crossings of the same signal; the number was picked, not derived.
- **The corner leak is still open.** The rings reuse the cone clock; nothing here adds the
  intersecting cone's ϖ term.
- **Exponential regime.** Rings in exp7 use strong texture (gain 8, Ξ up to ~4, laps from 3 to
  ~50) so that bits move segment times measurably. In the weak regime, mesh differences are
  ~1e-3 and nothing separates.

---

## Files

```
kartiokello/cone.py          the clock, H² texture, modes, isometries, RK4 Raychaudhuri check
experiments/exp1_clock.py    1A–1D  the clock is what the paper says
experiments/exp2_capacity.py 2      exact state counts under a deadline; best corner; log leak
experiments/exp3_gear.py     3      sech²(η/2) junction probe; state-level bound
experiments/exp4_tools.py    4      fill-ratio exponent; Li₂ sum-before-expand
experiments/exp5_lanes.py    5      speed lane vs turning lane; two readers
kartiokello/rings.py         clock-law rings, H² curve from (σ, κ), sweep head, mesh kernel
experiments/exp6_heads.py    6      timing head vs sweep head vs frame reader, random SL(2) poses
experiments/exp7_gears.py    7      junction kernel, bit weights, recall by mesh, recall as synchrony
index.html                   live cone + gear junction
rings.html                   live ring yard: query ring falls into step with its match
results/                     figures and JSON
```

On Windows: `python run_all.py`, or one at a time, e.g. `python experiments\exp5_lanes.py`.

## Where it could go

- **Equal-weight bits.** Place bumps so each bit's mesh cost is the same (compensate the s
  weight against the cumulative rescaling); then mesh approaches a Hamming-like distance and
  one wrong bit should stop breaking recall.
- **Rings that learn their gears.** Let a stored ring's texture drift toward the queries it
  locks with: the yard then writes itself by synchrony.
- **Close the corner leak** with a second, intersecting cone (the ϖ term) and check whether
  the mode count saturates.
