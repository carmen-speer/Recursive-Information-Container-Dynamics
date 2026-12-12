# Recursive Information-Container Dynamics (RICD)

RICD is a formal model of feedback divergence. It defines how far a system's official, operational and meta layers of information diverge, how the cost of maintaining that divergence accumulates as resource debt, and how an outside anchor moves the point of no return. It applies to any system with a boundary, a self-model and a grid to which it is coupled, and it is tested one domain at a time, through trackers built from it.

## Results so far

**Higher education: [Tell](https://github.com/carmen-speer/RICD-Tell).** The first tracker built from RICD passed its pre-registered test on 987 held-out colleges: it caught 32 of 56 closures from 2019 to 2025 while flagging 79 of 931 survivors (J 0.49), and it beat both pre-registered comparators. It catches closures that a model of size and sector misses, and it measures the anchors that hold a largely failing sector up: anchors carry 99% of public colleges and 83% of private nonprofit colleges that would otherwise sit past their point of no return. Where anchoring is thin, the theory's signal shows directly: bottom-tenth law schools on bar passage or employment collapsed ten times as often as others (AUC 0.81), and weak licensing pass rates in nursing preceded steep enrollment drops and closures (AUC 0.74). Both results are large and consistent; they are labelled exploratory because their outcomes were already public, and both will be run again as pre-registered tests alongside Tell's blind retest.

**Fisheries: [Sound](https://github.com/carmen-speer/RICD-Sound).** The second tracker reads marine fish stocks through two quantities, each through all three layers: abundance (what assessments said at the time, set against what later revisions showed, with survey and fleet catch rates as messengers) and removals (the catch limit set, against the catch taken, with scientific advice, industry advisory bodies and the management council as messengers). Its stock crosswalk is frozen and its channel-selection protocol is drafted, with every test to be committed before any outcome is looked up.

## The core quantities

Every system carries a self-model, a structural reference for how it holds its balance, coordinates its parts and couples with others, and it stays healthy while that self-model is both accurate and open: able to revise itself from feedback and to exchange within the regenerative capacity of what it couples with. Health is a relation to conditions.

**Divergence** (Spine Definition 6.2; §6.3.3). A system's three layers of information, official $P_o$, operational $P_p$ and meta $P_m$, diverge by Jensen–Shannon distance, and the messaging divergence is

$$D_{msg}(t) = D_{op}(t) + D_{om}(t) + D_{pm}(t).$$

The meta layer is an aggregate over its own population of sub-processes, $P_m(t) = \sum_k \varphi_k(t) \cdot P_m^{(k)}(t)$, collected through its own observation process (Definition 6.3.4a).

**Resource debt** (§7.9). Work beyond sustainable inflow accumulates as

$$\delta R(t) = \int_0^t \left(W + U - P_{prod} - E_{exch}\right) ds.$$

**Coverage and the slide** (Definitions 10.3a.1 and 10.3a.3). Coverage is $c(t) = W(t)/E_{exch}(t)$, break-even is $c = 1$, and between jumps the slide toward it decomposes as

$$\frac{d \log c}{dt} = \mu_W - \mu_e - \mu_N,$$

so an approach is drift-type or shock-type according to whether the slide or a single jump carries the change.

**The point of no return** (Definitions 10.3a.7 and 10.3a.8). Past break-even,

$$\Delta_{PNR}(t) = R_{avail}(t) + A(t) - \delta R(t),$$

and collapse is guaranteed, absent a new anchor, once $\Delta_{PNR} \le 0$. Anchors move the point of no return while the tipping point stays where it is, which is why an anchored system can carry a deficit that would close an unanchored one. Anchoring has been part of the theory since its founding thought experiment, written before any of its mathematics, which defines an anchor as outside support that permits neither extraction nor displacement.

## The C-CT's core parameters

Every collapse-causal tracker draws its mechanism parameters from one core group of twelve. Each tracker estimates the ones its data can identify, and noise terms set by the quality of each data series are not counted. Tell estimates nine: all of the first ten except the feedback correction gain, which its two-channel data cannot identify.

Divergence (FDFM):
- **κ, official tracking rate:** how fast the official layer follows the operational layer. Near 1 the system's account keeps up with what it does; near 0 the account is shielded from change, the false-stability signature.
- **γ_F, feedback correction gain:** how strongly the system's state moves to reduce divergence, gated by permeability.
- **ξ, state volatility:** how fast the underlying operational state moves from period to period.
- **π_f, boundary permeability:** how much feedback passes through to correct divergence.
- **κ_m, meta tracking rate:** how fast the meta layer follows the operational layer (to be defined formally in RICD 18.4).

Stress:
- **λ, stress decay:** how quickly latent stress from unabsorbed divergence fades.

Resources (RICS):
- **κ_D, cost of divergence:** how much maintaining a divergent account draws on resources, feeding resource debt.
- **Jump scale of the slide:** the size of sudden losses against steady drift, which makes the drift-versus-shock distinction a fitted quantity (to be defined formally in RICD 18.4).

Adaptive room and collapse:
- **β_S, β_R and β_H, stress, debt and coverage closure:** how much accumulated stress, resource debt and the slide past break-even each close the system's room to adapt.
- **κ₄, collapse sharpness:** how sharply that closing room turns into collapse probability.

## The manuscript

RICD is stated in two documents that share section numbers, each opening with a short guide, How to Read RICD. The current release is RICD 18.3, reviewed adversarially and frozen; every release since 17.8 is described in the [release history](release_history.md).

- **The Spine** ([`.docx`](<manuscript/RICD 18.3 Spine.docx>), [`.tex`](<manuscript/RICD 18.3 Spine.tex>)): the foundational axioms and the core theory. A general tracker, a collapse-causal tracker (C-CT), uses the Spine alone, with a suggested eight to twelve mechanism parameters (twelve the guide's upper limit, not a rule).
- **The Catalog of Mechanisms** ([`.docx`](<manuscript/RICD 18.3 Catalog.docx>), [`.tex`](<manuscript/RICD 18.3 Catalog.tex>)): a manual of edge cases and fixes, for diagnosing a tracker and for building narrow trackers of one cause of divergence, one collapse type or one phase transition of the grid. Each mechanism enters through a Spine extension point and is off by default, and Catalog quantities are estimated one at a time.

The manuscripts mark which results have been tested and which are formalized and awaiting a test.

## Using RICD in your domain

- [Introduction](guides/introduction.pdf): what the guides are for, and the reading order.
- [FDFM and RICS: What Each Measures](guides/fdfm_and_rics.pdf): the theory's two layers, internal system mechanics and external grid mechanics, and how a tracker uses both.
- [Choosing the FDFM Channels](guides/choosing_the_fdfm_channels.pdf): how to choose the official, operational and meta readings for a domain, starting from hypotheses about the system.
- [How to Build an RICD Slide](guides/how_to_build_an_ricd_slide.pdf): when to use the Spine and when the Catalog, and how a tracker's findings choose the next slide.
- [Building a C-CT Tracker in Your Domain](<guides/Building a C-CT Tracker in Your Domain.pdf>): the full procedure for building and testing a general tracker, drawn from Tell.
- [Collapse-Causal Tracker (C-CT) Description Document](<guides/Collapse-Causal Tracker (C-CT) Description Document.pdf>): what a collapse-causal tracker is and what it measures.

## Non-human instance research

A companion instance register ([`registers/RICD_18.3_companion_citation_register.md`](registers/RICD_18.3_companion_citation_register.md)) is kept beside the frozen mathematics. It sorts sources into direct instances (all structural conditions and distinguishing clauses independently established by the cited study, with fitted parameters estimable in principle), partial instances (structure established, with the open conditions named) and illustrative analogues; direct instances alone enter the theory text.

## Trackers

- [RICD-Tell](https://github.com/carmen-speer/RICD-Tell): U.S. higher education, the first C-CT domain test.
- [RICD-Sound](https://github.com/carmen-speer/RICD-Sound): marine fish stocks, the second.
- RICD-Trust: nonprofit organizations, the third; not yet built.

The three are one designed test of the C-CT across unlike domains. If all three pass, the agent tracker (C-CAT), which measures first-order effects on system health, is built and tested in three domains of its own; RICD-World3 applies the trackers' findings. The plan, and the wider set of systems RICD can read, are in [future projects](future_projects/README.md).
