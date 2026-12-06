# 1D Run-and-Tumble Particle under Stochastic Resetting with Refractory Periods and Directional Memory

> **Audience**: This `README.md` is designed as a structured specification and execution guide for AI research assistants, symbolic computation agents (`SymPy`), formal theorem provers (`Lean 4`), and numerical simulation agents (`Python`).

---

## 1. Research Objective

This project investigates the exact nonequilibrium steady state (NESS), first-passage kinetics, and **optimal resetting phase transitions** (first-order, second-order, and tricritical behavior) of a **one-dimensional Run-and-Tumble Particle (RTP)** subjected to:
1. **Poissonian stochastic resetting** at rate $r \ge 0$ to a resetting position $x_r$;
2. **A random refractory (quiescent) period** $\tau \ge 0$ drawn from a general probability density $W(\tau)$ after each reset, during which the particle remains immobile at $x_r$;
3. **Directional (velocity) memory** parameterized by a spin-flip protocol across the reset and refractory phase.

The core deliverables are:
- **Exact closed-form analytical expressions** (in Laplace space and steady state) for the position distribution $P_{\mathrm{st}}(x)$, survival probability $\tilde{Q}_r^\pm(x_0, s)$, and mean first-passage time (MFPT) $\langle T \rangle_r$.
- **Generalized restart-helps criteria** (extending the universal $\mathrm{CV}^2 > 1$ criterion to active RTPs with refractory costs and directional memory) and **exact phase diagrams** separating continuous (second-order) and discontinuous (first-order) optimal resetting transitions.
- **Machine-verified derivations** via `SymPy` symbolic checks, `Lean 4` formal proofs of core algebraic inequalities/theorems, and event-driven Monte Carlo cross-validation.

---

## 2. Exact Mathematical Model & Notation

All AI tools MUST adhere strictly to the following symbol conventions to maintain consistency across symbolic scripts, formal proofs, and simulation code.

### 2.1 State Space and Free RTP Dynamics
- Position: $x(t) \in \mathbb{R}$ (or finite interval $[0, L]$ for bounded-domain first-passage problems).
- Internal orientation (spin): $\sigma(t) \in \{+1, -1\}$.
- Self-propulsion speed: $v > 0$.
- Tumbling rate: $\gamma > 0$ (Poissonian switching $\sigma \to -\sigma$ at rate $\gamma$).
- Between resets, the Langevin / telegrapher dynamics obeys:
  $$\frac{dx}{dt} = v \sigma(t)$$
- Effective diffusion constant in the diffusive limit ($v \to \infty, \gamma \to \infty$ with $v^2 / (2\gamma)$ fixed):
  $$D_{\mathrm{eff}} = \frac{v^2}{2\gamma}$$

### 2.2 Resetting and Refractory Period Protocols
- Resetting rate: $r \ge 0$ (active phase duration $t_{\mathrm{act}} \sim r e^{-r t_{\mathrm{act}}}$).
- Resetting position: $x_r$.
- Initial condition: $x(0) = x_0$, with initial spin distribution $P(\sigma(0)=+1) = p_0$, $P(\sigma(0)=-1) = 1 - p_0$ (default symmetric: $p_0 = 1/2$; or fixed $\sigma(0) = \pm 1$).
- Refractory period duration: $\tau \ge 0$ with PDF $W(\tau)$, finite mean $\langle \tau \rangle = \int_0^\infty \tau W(\tau)\,d\tau$ (also consider heavy-tailed $W(\tau) \sim \tau^{-1-\alpha}$ with $0 < \alpha < 1$ for anomalous relaxation), and Laplace transform:
  $$\tilde{W}(s) = \int_0^\infty e^{-s\tau} W(\tau)\,d\tau$$
  Representative analytical test cases for $W(\tau)$:
  1. **Exponential**: $W(\tau) = \mu e^{-\mu \tau} \implies \tilde{W}(s) = \frac{\mu}{\mu + s}$, $\langle \tau \rangle = 1/\mu$.
  2. **Deterministic (fixed delay)**: $W(\tau) = \delta(\tau - \tau_0) \implies \tilde{W}(s) = e^{-s\tau_0}$, $\langle \tau \rangle = \tau_0$.
  3. **Gamma / Erlang**: $\tilde{W}(s) = (1 + s/\mu)^{-k}$.

### 2.3 Directional Memory Across the Refractory Period
Define two distinct physical protocols for how $\sigma$ evolves during a reset + refractory event:

- **Protocol A (Frozen-Spin Refractory with Flip Probability $\eta$)**:
  - Upon resetting at $x_r$, the particle enters the quiescent state. When it exits the refractory state after duration $\tau$, its spin is reversed ($\sigma \to -\sigma$) with probability $\eta \in [0, 1]$, and preserved with probability $1 - \eta$.
  - Special limits:
    - $\eta = 0$: pure position resetting (full directional memory);
    - $\eta = 1/2$: full velocity randomization (memoryless spin);
    - $\eta = 1$: deterministic spin reversal upon reset.
- **Protocol B (Active-Tumble Refractory)**:
  - While immobilized at $x_r$ for duration $\tau$, the internal spin continues to tumble at rate $\gamma_{\mathrm{ref}} \ge 0$.
  - Conditioned on refractory duration $\tau$, the effective spin-flip probability at exit is:
    $$\eta_{\mathrm{eff}}(\tau) = \frac{1}{2}\left(1 - e^{-2\gamma_{\mathrm{ref}}\tau}\right)$$
  - Integrating over $W(\tau)$ introduces an explicit coupling between the refractory Laplace transform $\tilde{W}(s)$ and the shifted transform $\tilde{W}(s + 2\gamma_{\mathrm{ref}})$.

### 2.4 Boundary Geometries for First-Passage Problems
To systematically study both **unbounded search** and **resetting phase transitions (where finite zero-reset MFPT exists)**, analyze two geometries:
1. **Geometry I (Semi-infinite line with absorbing target at $x=0$)**: $x_0 > 0, x_r > 0$. The zero-reset MFPT is infinite. With $\langle \tau \rangle < \infty$, the MFPT is finite at every $r > 0$ and attains a minimum at a positive rate. General initial conditions can admit multiple global minimizers. See the [existence proof and counterexample](notes/analytical_derivations.md#半直线最优率存在且一般可不唯一).
2. **Geometry II (Finite interval $[0, L]$ with absorbing boundaries at $x=0$ and $x=L$, or reflecting at $L$ and absorbing at $0$)**: $x_0, x_r \in (0, L)$. Here $\langle T \rangle_{r=0} < \infty$, enabling **second-order (continuous) and first-order (discontinuous) resetting transitions**, a **tricritical point**, and a **generalized $\mathrm{CV}^2$ criterion** modified by $\langle \tau \rangle$, $\gamma$, and $\eta$.

---

## 3. Core Analytical Milestones

AI agents should decompose derivations into the following verifiable milestones:

### Milestone 1: Unbounded NESS & Moments
- Derive the coupled renewal equations for the active-state propagator $P_{\mathrm{act}}^\pm(x, t)$ and quiescent-state probability $P_{\mathrm{ref}}^\pm(t)$ at $x_r$.
- Obtain the exact steady-state distribution:
  $$P_{\mathrm{st}}(x) = P_{\mathrm{ref,st}}\,\delta(x - x_r) + P_{\mathrm{act,st}}(x)$$
  where $P_{\mathrm{ref,st}} = \frac{r\langle\tau\rangle}{1 + r\langle\tau\rangle}$ (verify whether $P_{\mathrm{act,st}}(x)$ is independent of $\eta$ for symmetric initial conditions, generalizing Evans & Majumdar 2018).
- Compute exact steady-state variance $\langle (x - x_r)^2 \rangle_{\mathrm{st}}$ and kurtosis $\kappa$ as functions of $(r, \gamma, v, \langle \tau \rangle)$.

### Milestone 2: Exact First-Passage Kinetics (Geometry I & II)
- Let $Q_0^\pm(x_0, t)$ be the reset-free survival probability starting from $(x_0, \pm 1)$, and $\tilde{Q}_0^\pm(x_0, s)$ its Laplace transform (known in closed form by solving the coupled backward Fokker-Planck equations):
  $$\left(s + \gamma - v\frac{\partial}{\partial x_0}\right)\tilde{Q}_0^+(x_0, s) - \gamma \tilde{Q}_0^-(x_0, s) = 1$$
  $$\left(s + \gamma + v\frac{\partial}{\partial x_0}\right)\tilde{Q}_0^-(x_0, s) - \gamma \tilde{Q}_0^+(x_0, s) = 1$$
  with boundary conditions $\tilde{Q}_0^-(0, s) = 0$ (at absorbing $x=0$) and $\tilde{Q}_0^+(L, s) = 0$ (at absorbing $x=L$, Geometry II).
- Formulate the **coupled $2 \times 2$ linear renewal system** for $\tilde{Q}_r^\pm(x_0, s)$ under Protocol A and Protocol B, accounting for the refractory delay factor $\tilde{W}(s)$ and spin-flip transition matrix.
- Solve the $2 \times 2$ system explicitly in closed form and extract the exact MFPT:
  $$\langle T \rangle_r^\pm(x_0) = \tilde{Q}_r^\pm(x_0, s \to 0)$$

### Milestone 3: Generalized $\mathrm{CV}^2$ Criterion & Resetting Phase Transitions (Geometry II)
- Expand $\langle T \rangle_r(x_r)$ for small resetting rate $r \to 0^+$:
  $$\langle T \rangle_r = T_0 + c_1 r + c_2 r^2 + c_3 r^3 + O(r^4)$$
- **Continuous boundary and local restart criterion.** Derive $c_1<0$ as a generalized $\mathrm{CV}^2$ inequality. A continuous boundary has $c_1=0$, $c_2>0$, and a globally optimal zero-rate branch.
- **First-order coexistence.** Use the full MFPT to locate globally minimizing positive rates that satisfy $T(r_c)=T(0)$ and $T'(r_c)=0$, and compare competing branches.
- **Tricritical point.** Solve $c_1=c_2=0$ with $c_3>0$, check for lower-MFPT competitors over the full rate range, and verify that the two boundaries meet. The [phase analysis and certificates](notes/phase_transitions.md) include both finite-interval geometries and direction protocols.
- Compare Protocol A ($\eta = 0$ vs. $\eta = 1/2$ vs. $\eta = 1$) and Protocol B to determine when directional memory **enhances** vs. **degrades** search efficiency in the presence of refractory delays.

### Milestone 4: Mandatory Analytical Sanity Checks
Every derived formula MUST pass all of the following exact limit reductions before being accepted:
1. **Zero-refractory limit** ($\tilde{W}(s) \to 1$, $\langle \tau \rangle \to 0$): Must reduce identically to Evans & Majumdar, *J. Phys. A* **51**, 475003 (2018).
2. **Diffusive limit** ($v \to \infty, \gamma \to \infty$ with $v^2/(2\gamma) = D$ fixed): Must reduce identically to Evans & Majumdar, *J. Phys. A* **52**, 01LT01 (2019) (and Pal & Prasad, *Phys. Rev. E* **99**, 032123 (2019) for bounded-domain resetting phase transitions).
3. **Zero-resetting limit** ($r \to 0^+$): Must recover exact reset-free RTP survival probabilities and MFPTs.
4. **Probability conservation**: $\int P_{\mathrm{st}}(x)\,dx = 1$ and $0 \le \tilde{Q}_r^\pm(x_0, s) \le 1/s$ for all $s > 0$.

---

## 4. AI-Driven Verification Pipeline

### Stage 1: Symbolic Derivation & Algebra Verification (`SymPy`)
- Implement all derivations in clean, modular Python scripts under `symbolic/`.
- Use exact symbolic variables with explicit positivity assumptions (`sp.symbols('v gamma r L', positive=True)`).
- Automate all 4 sanity checks in `Milestone 4` as `pytest` assertions (`sp.simplify(expr_limit - known_baseline) == 0`).
- Export key simplified expressions to LaTeX for direct inclusion in manuscripts.

### Stage 2: Formal Theorem Proving (`Lean 4`)
Target self-contained, high-value mathematical statements in `formal/` (using `Mathlib`) rather than trying to formalize stochastic calculus from scratch:
1. **Theorem 1 (Well-posedness & Positivity of the $2 \times 2$ Renewal Solution)**: Prove that for $r > 0$, $s > 0$, $\eta \in [0, 1]$, and $|\tilde{W}(s)| < 1$, the determinant of the $2 \times 2$ renewal matrix is strictly positive and yields valid bounded Laplace transforms.
2. **Theorem 2 (Generalized $\mathrm{CV}^2$ Restart-Helps Inequality)**: Given the algebraic renewal identity for $\langle T \rangle_r$, formally prove the exact necessary and sufficient condition $c_1 < 0$ in terms of the reset-free moments $T_0, \langle T_0^2 \rangle$, refractory mean $\langle \tau \rangle$, and spin-coupling terms.
3. **Theorem 3 (Protocol Dominance / Monotonicity)**: Formally prove exact monotonicity of $\langle T \rangle_r$ with respect to $\eta \in [0, 1]$ (e.g., conditions under which velocity randomization $\eta = 1/2$ strictly outperforms position-only resetting $\eta = 0$ in Geometry I/II).
4. **Theorem 4 (Tricritical Existence Condition)**: Formally verify the algebraic signs of $(c_1, c_2, c_3)$ characterizing the transition from second-order to first-order optimal resetting.

### Stage 3: Lightweight Event-Driven Numerical Verification (`Python`)
- Implement an **exact event-driven (Gillespie-type) simulator** in `simulations/` (avoid Euler time-discretization errors):
  - At each active step, sample next tumble time $t_{\gamma} \sim \mathrm{Exp}(\gamma)$, next reset time $t_r \sim \mathrm{Exp}(r)$, and deterministic boundary-hitting time $t_{\mathrm{hit}}$ (exact because velocity $\pm v$ is piecewise constant!).
  - Advance to $\min(t_\gamma, t_r, t_{\mathrm{hit}})$; if reset occurs, add refractory duration $\tau \sim W(\tau)$ to the clock and update $\sigma$ according to Protocol A or B.
- **Acceptance Criterion**: Across $N \ge 10^5$ trajectories per parameter point, simulated MFPT $\langle T \rangle_r^{\mathrm{sim}}$ and steady-state density $P_{\mathrm{st}}^{\mathrm{sim}}(x)$ must agree with analytical closed-form predictions within $2\sigma$ statistical error (target relative error $< 0.5\%$).

---

## 5. Recommended Workspace Layout

```text
.
├── README.md                    # This specification file
├── symbolic/                    # SymPy derivations & automated sanity checks
│   ├── rtp_free.py              # Reset-free RTP survival & MFPT (Geometry I & II)
│   ├── renewal_solver.py        # 2x2 renewal solver for Protocols A & B
│   ├── phase_transitions.py     # Small-r expansion, generalized CV^2, tricriticality
│   └── test_limits.py           # Pytest suite for Milestone 4 sanity checks
├── formal/                      # Lean 4 project for rigorous algebraic proofs
│   ├── lakefile.lean
│   └── RtpResetting/
│       ├── RenewalMatrix.lean   # Determinant positivity & well-posedness
│       ├── RestartCriterion.lean# Generalized CV^2 inequality
│       └── Dominance.lean       # Monotonicity in eta & tricriticality
├── simulations/                 # Exact event-driven Monte Carlo verification
│   ├── event_driven_rtp.py      # Fast NumPy/Numba exact event-driven simulator
│   └── validate_analytics.py    # Cross-check scripts & phase diagram plotting
└── notes/                       # Generated LaTeX derivations & verification reports
```

---

## 6. Operational Guidelines for AI Agents

1. **No Unverified Algebra**: Never present a hand-simplified analytical formula as final without running a `SymPy` equivalence check (`simplify(LHS - RHS) == 0`) and testing all boundary limits in Milestone 4.
2. **Exact Event-Driven First**: Always use exact event-driven simulation for 1D RTPs—never use fixed-$\Delta t$ discrete stepping when piecewise-constant velocities allow exact hitting-time calculation.
3. **Separate Physics Modeling from Formalization**: Keep stochastic-process modeling cleanly abstracted into algebraic identities before handing them to `Lean 4`, ensuring formal proofs remain concise, modular, and free of unnecessary measure-theoretic overhead.
4. **Document Parameter Regimes Clearly**: Whenever plotting phase diagrams (e.g., in the $(\gamma L / v,\; r L / v)$ or $(\langle \tau \rangle,\; \eta)$ plane), use dimensionless variables by setting $v = 1$ and $L = 1$ (or $x_r = 1$ in Geometry I).

---

## 7. Key Baseline References

1. **M. R. Evans and S. N. Majumdar**, *Run and tumble particle under resetting: a renewal approach*, J. Phys. A: Math. Theor. **51**, 475003 (2018) [arXiv:1808.06450].
2. **M. R. Evans and S. N. Majumdar**, *Effects of refractory period on stochastic resetting*, J. Phys. A: Math. Theor. **52**, 01LT01 (2019) [arXiv:1809.01551].
3. **S. Reuveni**, *Optimal Stochastic Restart Renders Fluctuations in First Passage Times Universal*, Phys. Rev. Lett. **116**, 170601 (2016).
4. **A. Pal and S. Reuveni**, *First Passage under Restart*, Phys. Rev. Lett. **118**, 030603 (2017).
5. **A. Pal and V. V. Prasad**, *Landau-like expansion for phase transitions in stochastic resetting*, Phys. Rev. Research **1**, 032001(R) (2019).
6. **P. C. Bressloff**, *Occupation time of a run-and-tumble particle with resetting*, Phys. Rev. E **102**, 042135 (2020).
7. **K. S. Olsen**, *Partial stochastic resetting with refractory periods*, arXiv:2406.10039 (2024).
