# Batched Reptation Monte Carlo in QMCPACK

`RMCBatched` is QMCPACK's batched, particle-by-particle reptation Monte Carlo
(RMC) driver. It ports the sampling algorithm of legacy PbyP RMC without using
its driver, movers, path representation, or scalar estimator. It follows the
batched VMC/DMC execution model: MPI ranks own populations, crowds advance
batches of walkers, and crowd-local estimators reduce at block boundaries.
For RMC, **one active walker represents one reptile, not one bead**.

The target is statistical agreement with legacy RMC for the same physical
inputs. Random-number streams, accepted configurations, and samples within a
block are not expected to match step by step.

## 1. Theory

### Imaginary-time projection

Variational Monte Carlo (VMC) samples $|\Psi_T(\mathbf R)|^2$ for a trial
wavefunction $\Psi_T$. Its energy estimate is the mean of the local energy
$E_L(\mathbf R) = (H\Psi_T)(\mathbf R)/\Psi_T(\mathbf R)$. For a trial state
with nonzero overlap with the ground state, imaginary-time evolution suppresses
excited components:

$$
\Phi_T = e^{-T(H-E_{\rm shift})}\Psi_T.
$$

Here $T$ is the projection time and $E_{\rm shift}$ is an arbitrary constant
for this normalized expectation. The asymptotic state in a fermionic
calculation is constrained by the trial nodes (fixed node) or the trial phase
(fixed phase), not necessarily the exact fermionic ground state. For a local
Hamiltonian with a prescribed phase $\theta_T$, writing
$\Psi=\rho e^{i\theta_T}$ yields a real amplitude equation whose effective
potential includes $\sum_i|\nabla_i\theta_T|^2/(2m_i)$ in atomic units.
Complex support does not remove the fixed-phase approximation.

RMC represents this projection explicitly as a path of $M$ electron
configurations (beads), $\mathbf X=(X_0,\ldots,X_{M-1})$. For a positive
constrained propagator $G_\tau$, the ideal path density is

$$
\pi(\mathbf X) \propto
\rho_T(X_0)
\left[\prod_{j=0}^{M-2} G_\tau(X_j,X_{j+1})\right]
\rho_T(X_{M-1}),
$$

where $\rho_T$ is the trial amplitude in the constrained problem.
The short-time step $\tau$ controls the propagator error, while the path
length controls projection error. A path with $M$ stored beads has $M-1$
links and spans $T=(M-1)\tau$ in this equation. The QMCPACK RMC input and
startup report retain the convention `beta = beads * timestep`; do not
confuse that reporting convention with the number of links.

For a local Hamiltonian $H=K+V$, the symmetric short-time splitting
$e^{-\tau V/2}e^{-\tau K}e^{-\tau V/2}$ illustrates the separation into
diffusion and endpoint energy factors: the free kinetic kernel has variance
$\tau/m_i$ per coordinate of particle $i$. Importance sampling by the trial
amplitude reorganizes imaginary-time evolution into diffusion, drift
proportional to $\nabla\log\rho_T$, and a local-energy source term
$E_{\rm shift}-E_L$. DMC realizes that source term through weights or
branching; RMC tests the change in path energy action. The particular PbyP
proposal and filtered action below are finite-step approximations, not
evaluation of the exact many-body propagator.

Integrating out the rest of the path gives two different measurements:

- **Endpoint (mixed) estimators:** the endpoint density is
  $\rho_T(X)\Phi_T(X)$, tending to $\rho_T(X)\Phi_0(X)$ at long projection
  time. The driver averages the two endpoints. The mixed mean of $E_L$
  yields the projected energy in the long-projection limit for the same
  self-adjoint constrained Hamiltonian.
- **Interior (pure) estimators:** bead $j$ has a density proportional to
  $\Phi_{j\tau}(X)\Phi_{(M-1-j)\tau}(X)$. A central bead receives projection
  from both sides and tends to $|\Phi_0(X)|^2$ if both projection lengths
  are sufficient. This directly gives pure estimates of position-diagonal
  observables such as electron density and local potential energy. A
  trial-dependent local estimator sampled at the center is not in general a
  pure expectation of its operator. In particular, `LocalEnergy_p` is the
  center sample of $E_L[\Psi_T]$, and the local-energy squares in the scalar
  output are not a general evaluation of $H^2$.

### Reptation and the two acceptance decisions

Reptation proposes a new bead at one end and, on acceptance, drops a bead
from the other end. Thus the amount of projection is fixed; a successful
update changes one link at each end rather than moving every bead.

1. **Particle move:** the candidate bead starts as a copy of the active head.
   The algorithm visits the particles in order, updating the single
   candidate configuration in place. If particle $i$ has mass $m_i$, set
   $t_i=\tau/m_i$. A displacement is the sum of the scaled drift
   $\mathbf d_i(X)$ and a Gaussian $\sqrt{t_i}\,\boldsymbol\xi_i$, with
   independent standard normal components. The default UNR drift uses the
   real part of $\nabla_i\log\Psi_T$ and limits its magnitude near large
   gradients. For a valid move with nonzero wavefunction ratio, the
   drifted VMC acceptance is

   $$
   A_i(X\to Y)=\min\left(1,
      \left|\frac{\Psi_T(Y)}{\Psi_T(X)}\right|^2
      \frac{q_i(Y\to X)}{q_i(X\to Y)}\right),
   $$

   where $q_i$ is the drifted Gaussian. The reverse Gaussian is evaluated
   with the proposed configuration's gradient. A real sign change is
   rejected; complex builds use the squared modulus without a real sign
   test. The displacement limit is applied to the squared Gaussian part of
   the displacement, not the sum of drift and Gaussian displacement.

2. **Path move:** the full sweep produces one bead proposal. In the ideal
   case of an endpoint proposal kernel $q$ reversible with respect to
   $|\Psi_T|^2$, consider a path density of the form
   $|\Psi_T(X_0)|^2\prod_j q(X_j,X_{j+1})e^{-S(X_j,X_{j+1})}$.
   Comparing the forward growth and reverse growth probabilities cancels the
   proposal terms and all the unchanged links. For a proposal $Y$ at head
   $X_0$, the resulting acceptance is

   $$
   A_{\rm path}=\min(1,e^{-\Delta S}),\qquad
   \Delta S=S(Y,X_0)-S(X_{M-2},X_{M-1}).
   $$

   QMCPACK uses this energy-link form with the legacy drifted PbyP sweep and
   the filtered symmetric DMC link action described below. An ordered
   composition of individually reversible particle moves need not itself
   be reversible. The argument above explains the link ratio; it does not
   establish exact detailed balance for the ordered sweep, adaptive link
   filter, or forced-acceptance policy in the implementation.

On rejection the driver **bounces**: the ordered path is retained, but the
direction is reversed, so the former tail becomes the next active head.
The direction persists on acceptance. This avoids choosing a new direction
at random on every update, but successive paths remain highly correlated.
Even an endpoint trace with good mixing can hide long autocorrelation in
the center. Check convergence in both $\tau$ and projection length, discard
equilibration, and estimate uncertainty with reblocking or independent
replicas. A long path with too few accepted advances through its interior
is not an adequate pure-estimator calculation.

### Comparison with VMC and DMC

| Method | Sampling state | Usual measurements | Main systematic limitations |
| --- | --- | --- | --- |
| VMC | Independent Markov chains of single configurations sampling $|\Psi_T|^2$. | Trial-state expectations; the energy is variational for the chosen Hamiltonian and domain. | Trial-state error and incomplete equilibration; the Metropolis proposal step need not introduce a time-step bias in the stationary distribution. |
| DMC | A population of single configurations undergoing importance-sampled drift, diffusion, and weighting or branching. | Mixed estimators by default; pure estimates generally need an additional method such as forward walking. | Short-time propagator, fixed-node or fixed-phase and nonlocal-potential approximations, and possible population-control bias. |
| RMC | A fixed population of explicit imaginary-time paths, updated at their ends. | Mixed endpoints and pure center-bead estimates for diagonal observables in the long-projection limit. | Short-time and finite-projection errors, constrained Hamiltonian approximations, and potentially very long path autocorrelation. No DMC walker branching or population control is needed. |

RMC exchanges DMC's population evolution for path storage and path mixing. It
does not make the finite-time-step calculation exact. In particular, this
driver evaluates nonlocal pseudopotentials through the normal Hamiltonian
interface and does not implement T-moves.

Further reading: [Baroni and Moroni, *Phys. Rev. Lett.* **82**, 4745 (1999)](https://doi.org/10.1103/PhysRevLett.82.4745)
for the projector and path-sampling method; [Umrigar, Nightingale, and Runge,
*J. Chem. Phys.* **99**, 2865 (1993)](https://doi.org/10.1063/1.465195) for
the scaled drift. See the [QMCPACK RMC manual](docs/methods.rst#reptation-monte-carlo)
for user-facing guidance.

## 2. Implementation

### Driver selection and input

Select the batched project driver and use `method="rmc"`:

```xml
<project id="example" series="0">
  <parameter name="driver_version">batch</parameter>
</project>
<!-- Define the simulation cell, particle sets, wavefunction, and Hamiltonian. -->
<qmc method="rmc" move="pbyp" checkpoint="-1">
  <parameter name="total_walkers">16</parameter>
  <parameter name="crowds">4</parameter>
  <parameter name="timestep">0.008</parameter>
  <parameter name="beads">400</parameter>
  <parameter name="warmupsteps">2000</parameter>
  <parameter name="steps">400</parameter>
  <parameter name="blocks">200</parameter>
  <estimator name="RMC" hdf5="no"/>
</qmc>
```

In the [driver factory](src/QMCDrivers/QMCDriverFactory.cpp), batched `rmc`
maps to `RMC_BATCH`; `driver_version=legacy` still selects the separate
legacy factory. The factory follows the batched VMC input pattern:

- [QMCDriverInput](src/QMCDrivers/QMCDriverInput.h) owns shared options
  (including timestep, steps, warmup, population, crowds, estimator period,
  drift controls, and checkpointing). Its existing shared parser also
  identifies method-specific XML elements that it did not consume.
- [RMCDriverInput](src/QMCDrivers/RMCBatched/RMCDriverInput.cpp) uses an
  `InputSection` schema to read only those elements from the same flat QMC
  block. This preserves existing shared parsing behavior without making RMC
  recognize the shared parameters twice. Invalid or duplicate RMC-specific
  parameters fail before driver construction. No XML is consulted by the
  RMC stepping loop.

| RMC-specific input | Resolution |
| --- | --- |
| `beads`, `beta` | One is required. Explicit `beads` wins if both are supplied. Otherwise `beta/timestep` is truncated to an integer, after snapping values within base-precision roundoff of an integer. The resolved count must be at least two. The timestep and any supplied `beta` must be finite and positive. |
| `vmcpresteps` | Number of growth sweeps before RMC warmup; defaults to `beads + 2`. Zero is allowed. |
| `maxage` | Default 10. Either endpoint at or above this rejection age can force acceptance of a candidate that moved. Zero disables forcing. |
| `maxdisplsq` | Positive cutoff for the squared stochastic displacement of a particle; defaults to the square of the lattice short-range cutoff. |
| `filterscale` | Positive scale for the energy window calculated at the end of warmup; defaults to 10. |
| `usebaretau` | Defaults to `no`. Set to `yes` to use the input timestep rather than the displacement-corrected timestep in the link action. |
| `nonlocalmoves` | Only `no` is supported. This does not disable evaluation of nonlocal pseudopotentials. |

Only position PbyP moves and `substeps=1` are supported. Complex
wavefunctions at nonzero twist are supported; dynamical spinor coordinates
and all-particle proposals are not. The `RMC` main scalar estimator is
selected by default if no scalar estimator is specified. An explicit
`<estimator name="RMC" hdf5="no"/>` is compatible with legacy input.
An alternative main estimator is not interchangeable with it.

### Ownership, parallelism, and state lifecycle

[RMCBatched](src/QMCDrivers/RMCBatched/RMCBatched.cpp) derives from
[QMCDriverNew](src/QMCDrivers/QMCDriverNew.h). The common population setup
assigns active walkers to MPI ranks and crowds, honoring `total_walkers`,
`walkers_per_rank`, and `crowds`. These walker counts refer to reptiles.
Each active slot has the standard particle set, trial wavefunction,
Hamiltonian, and working walker. The path ring and step statistics are
aligned with that slot in its crowd. Path ownership does not migrate or
branch during the section.

[RMCPath](src/QMCDrivers/RMCBatched/RMCPath.h) stores positions, one scalar
property row in full precision, and a rejection age per bead. It does not
store wavefunction buffers, distance tables, or fresh Hamiltonian clones
for every bead. For $W$ local reptiles, $M$ beads, $N$ particles and $P$
scalar properties, the snapshot storage scales as $O(WM(3N+P))$; only $W$
active walker contexts are needed. Advancing moves the ring index to the
old tail slot and copies the new bead into it. Bouncing increments the
rejected head's age, makes the old tail the head, and flips direction
without copying any bead. The measurement bead is at offset
$\lfloor(M-1)/2\rfloor$ from the current head. An even-length reptile has
two middle beads, so the chosen one can change on reversal even though
the set of positions is unchanged.

**Property-row invariant:** obtain the width from the owning
`ParticleSet::PropertyList.size()`, not from `MCPWalker::Properties.cols()`.
The walker matrix can retain a narrower logical width even though
[QMCHamiltonian::saveProperty](src/QMCHamiltonians/QMCHamiltonian.h) stores
additional Hamiltonian components in its underlying row. Omitting those
components gives invalid mixed and pure scalar outputs even if the basic
local-energy fields are correct.

The run has four stages:

1. **Seed:** use incoming walker configurations, for example from VMC,
   or the initial particle set on a fresh start. `initialLogEvaluation`
   loads the working walkers, evaluates the trial wavefunctions and
   Hamiltonians, and sets unit weights. Replicate each seed's snapshot to
   fill its initial path.
2. **Grow:** make `vmcpresteps` drifted sweeps. Commit any changed candidate
   without the link-action test. If no particle moved, leave the path as
   it is. This unrolls the initial repeated configuration.
3. **Warm up:** initialize the reference energy from the path endpoints
   and perform regular reptation for `warmupsteps`. Update the energy
   cutoff at the end of warmup. Neither growth nor warmup contributes to
   production estimators.
4. **Produce:** run blocks of reptation, applying `estimator_period`
   within each block. Use the existing crowd/block/MPI reductions and
   walker logging. Runtime stopping is checked between blocks.

`ParallelExecutor` schedules one task per crowd; empty crowds
return without constructing a leader list. Each task uses its assigned RNG
and the particle-set, trial-wavefunction, and Hamiltonian dispatchers under
the usual resource-team locks. The dispatchers use the multi-walker path
unless the common `crowd_serialize_walkers` option requests serialization.
Within a crowd the inner particle index is shared across the batch; each
reptile has its own drift, ratio, and accept mask. Reload the current heads
and rebuild the working caches before proposing. Complete accepted
particle updates, refresh gradients and Laplacians, and evaluate local
energies before deciding which proposals to commit.

### Link action and filtering

The path decision uses the energies of **four configurations**: the old
head, proposed head, old tail, and bead next to the tail. It does not sum
actions over the whole reptile. For energies $e_1,e_2$, the implementation
uses

$$
S(e_1,e_2)=\frac{\tau_{\rm eff}}{2}(e_1+e_2)f(x),\qquad
x=E_{\rm ref}-\min(e_1,e_2),\qquad
f(x)=\operatorname{clamp}\left(\frac{1.5C-x}{0.5C},0,1\right).
$$

The filter is one for $x\le C$, decreases linearly in the window, and
is zero for $x\ge 1.5C$. The initial cutoff is
$C=\min(50,2.5/\tau)$. After a nonempty warmup, with running endpoint
energy variance $v$, it is reset to
$C=\min(\mathrm{filterscale}\,\max(v,1),2.5/\tau)$ and held fixed during
production. The reference energy remains the running average of the
endpoint means, and the driver continues to update

$$
\tau_{\rm eff}=\tau
  \frac{\sum r^2_{\rm accepted}}{\sum r^2_{\rm proposed}}
$$

unless bare tau is requested. The numerator counts accepted particle
displacements only on sweeps whose candidate was committed, and the
denominator counts proposed stochastic displacements. The driver does not
divide by zero before any displacement has been proposed. This correction
affects the link action, not the Gaussian proposal timestep.

Crowds produce path statistics into their own slots. The driver combines
them after the parallel step in full precision; the filtering state is
rank-local and read-only during the crowd work. In contrast, legacy RMC
collected filter statistics from the first reptile. The statistical
estimator reduction still runs across MPI ranks.

If all particle moves are rejected, the production or warmup path
bounces once without testing or inserting a duplicate bead. Otherwise,
test the link-action ratio, or force the acceptance if either endpoint has
reached the configured age. The all-rejected case deliberately does not
copy the legacy fall-through that could continue with a link-action test
after reversing direction.

### Estimators, output, and handoff

After the path decision, the driver passes a read-only
`ReptileSample` (head, tail, center, and maximum rejection age) to the
crowd estimator manager. [RMCLocalEnergyBatched](src/Estimators/RMCLocalEnergyBatched.h)
consumes that sample. The working walkers are staged at their centers
before the ordinary batched operator estimators run. The particle-set
and wavefunction caches are rebuilt when operators or walker logs need
them; the Hamiltonians are evaluated at the centers when per-particle
listeners are registered. Such a refresh does not replace the saved
center energy used for RMC scalar accumulation.

| Scalar output | Contribution of one measured reptile |
| --- | --- |
| `LocalEnergy`, `LocalPotential` | Average of the two endpoint values. |
| `LocalEnergy_sq`, `LocalEnergy_sq_cross` | Average of the two endpoint squares, and product of the endpoint energies, respectively. |
| `LocalEnergy_p`, `LocalEnergy_sq_p`, `LocalPotential_pure` | Center energy, its square, and center potential, respectively. |
| `<component>_m`, `<component>_p` | Endpoint average and center value of the named Hamiltonian component. |
| `OldestBead` | Maximum rejection age across stored beads, not time since insertion. |
| `BlockWeight`, `AcceptRatio` | One unit of weight per measured reptile, including a bounced reptile; acceptance counts path updates rather than particle moves. |

Scalars use `scalar.dat`; supported operator estimators, such as center
spin density, use their normal `stat.h5` layout. There is no separate
legacy collectables pass. A block with 16 reptiles and 400 measured steps
has weight 6,400, not 6,400 times the number of beads.

At checkpoint boundaries and section finalization, stage one center
configuration per reptile in the working population. The standard walker
handoff and checkpoint code can save these configurations. It does not
save the ring, path direction, or adaptive filter state. A subsequent RMC
section seeds and warms up new paths; neither resuming a complete path nor
interpolating legacy paths is supported.

### Legacy deletion boundary

The batched driver owns its path representation, filter, mover, and
scalar estimator. It has no call path through `RMCFactory`, `RMCUpdatePbyP`,
`RMCUpdateAll`, the legacy `Reptile` ring, or the branch engine for RMC
decisions. Its use of the shared walker-configuration buffer is not use
of `ReptileList`. `EstimatorManagerNew` selects the independent batched
estimator; the old estimator remains behind `EstimatorManagerBase`.
The remaining legacy factory entry, mover sources, estimator registration,
and RMC-only particle/branch hooks can be removed separately. This
change did not remove them. Object-symbol checks found no references to
the legacy RMC implementations from the new driver, input, and estimator
objects in the four tested builds; a full legacy-deletion build was not run.

## 3. Validation

- Unit tests cover XML routing, invalid and duplicate inputs, the mixed-precision
  integer `beta/timestep` boundary, ring wraparound and bounce, even-length
  center selection, the full snapshot property width, and scalar weights
  for deliberately different head, tail, and center data.
- Short bcc hydrogen tests seed from batched VMC, then check the RMC energy
  and exactly 1,280,000 production samples for one- and two-rank layouts.
  The runtime-limit fixture verifies a stop before the requested final
  block. The diamond fixture checks center-bead spin-density distributions
  against the legacy reference and normalizes to four electrons per spin.
  Its power-of-two block weight makes normalization exact in mixed
  precision without relaxing the reference tolerance. Complex builds
  also run a nonzero-twist HEG with an uneven population and an empty crowd.
- The long bcc hydrogen pair exercises 16 reptiles at `timestep=0.008`
  and 400 beads, with 1,000 production blocks of 10,000 steps. The
  batched test uses two MPI ranks with four OpenMP threads per rank; legacy
  uses one rank with 16 threads. Both use the same statistical references
  for mixed energy and for mixed/pure potential, kinetic, and electron-electron
  components. They do not compare corresponding blocks or random draws.

The December 2026 CPU MPI/OpenMP validation ran all four build combinations.
Both long hydrogen drivers passed every scalar check in all four. The
batched-minus-legacy mixed-energy means differed by at most 0.12 mHa.
A comparison using groups of ten production blocks was consistent with
zero difference for the checked hydrogen observables. This supports
statistical agreement for that fixture, not exact equivalence or a bound on
bias in other regimes.

All 32 batched long CTest entries passed. The first combined run passed
78 of 80 entries: the complex/mixed **legacy** diamond charge-density case
aborted with a heap-corruption diagnostic and its normalization check
failed. The isolated rerun passed both entries with no changes to inputs
or thresholds. The original failure remains unexplained. CPU validation
does not establish accelerator performance or correctness.

| Configuration | `QMC_COMPLEX` | `QMC_MIXED_PRECISION` |
| --- | --- | --- |
| Real/full | `OFF` | `OFF` |
| Real/mixed | `OFF` | `ON` |
| Complex/full | `ON` | `OFF` |
| Complex/mixed | `ON` | `ON` |

For example, to reproduce the real/full CPU build and checks (use a
separate build directory and the flags above for each configuration):

```sh
build=build/rmc-real-full
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DQMC_GPU:STRING= -DQMC_MPI=ON -DQMC_OMP=ON \
  -DBUILD_UNIT_TESTS=ON -DQMC_NO_SLOW_CUSTOM_TESTING_COMMANDS=OFF \
  -DQMC_COMPLEX=OFF -DQMC_MIXED_PRECISION=OFF
cmake --build "$build" --parallel 8 \
  --target qmcpack test_drivers test_new_drivers test_estimators
ctest --test-dir "$build" --parallel 16 --output-on-failure --no-tests=error \
  -R '^(deterministic-unit_test_(new_drivers|drivers|estimators)-|short-.*-rmcbatch-|cpu_limit-.*-rmcbatch-)'
ctest --test-dir "$build" --parallel 16 --timeout 21600 \
  --output-on-failure --no-tests=error -R '^long-.*-rmc(batch)?-'
```

The long selector includes both each simulation and its dependent result
checks. Budget eight CPU slots per long batched run and 16 per registered
legacy run. The diamond operator tests require NumPy and h5py; check that
the simulation **and** the result check are registered rather than assuming
missing tests passed.

## 4. Files changed

This inventory covers the batched RMC implementation, tests, and
documentation, including this README. Build outputs, validation logs, and
local CMake user presets are not source changes.

### Driver and parser

| File | Change |
| --- | --- |
| [src/QMCDrivers/CMakeLists.txt](src/QMCDrivers/CMakeLists.txt) | Adds the batched RMC driver and input reader to `qmcdriver`, separate from the legacy source list entries. |
| [src/QMCDrivers/DriverTraits.h](src/QMCDrivers/DriverTraits.h) | Adds the `RMC_BATCH` run type. |
| [src/QMCDrivers/QMCDriverFactory.cpp](src/QMCDrivers/QMCDriverFactory.cpp) | Routes batched `rmc`, checks PbyP and position-only support, assembles the new driver and estimators, and enables normal walker-log dispatch. |
| [src/QMCDrivers/QMCDriverInput.h](src/QMCDrivers/QMCDriverInput.h) | Adds the optional method-parameter output to the shared XML reader. |
| [src/QMCDrivers/QMCDriverInput.cpp](src/QMCDrivers/QMCDriverInput.cpp) | Uses the existing shared registry to pass unhandled elements to the method reader and rejects nonpositive estimator periods before modulo arithmetic. |
| [src/QMCDrivers/RMCBatched/RMCBatched.h](src/QMCDrivers/RMCBatched/RMCBatched.h) | Declares the driver, crowd path state, step modes, and rank-local link statistics. |
| [src/QMCDrivers/RMCBatched/RMCBatched.cpp](src/QMCDrivers/RMCBatched/RMCBatched.cpp) | Implements population setup, growth and warmup, multi-walker PbyP and path updates, filtering, measurement, and the block lifecycle. |
| [src/QMCDrivers/RMCBatched/RMCDriverInput.h](src/QMCDrivers/RMCBatched/RMCDriverInput.h) | Defines the resolved RMC input fields passed into the driver. |
| [src/QMCDrivers/RMCBatched/RMCDriverInput.cpp](src/QMCDrivers/RMCBatched/RMCDriverInput.cpp) | Declares the typed `InputSection` schema and validates and resolves projection, move, and filter parameters. |
| [src/QMCDrivers/RMCBatched/RMCPath.h](src/QMCDrivers/RMCBatched/RMCPath.h) | Adds the bead snapshot ring, endpoint and center accessors, rotation, and bounce. |
| [src/QMCDrivers/SFNBranch.cpp](src/QMCDrivers/SFNBranch.cpp) | Removes an unused include of the legacy reptile header; the batched RMC action does not use this engine. |

### Estimators and shared input machinery

| File | Change |
| --- | --- |
| [src/Estimators/CMakeLists.txt](src/Estimators/CMakeLists.txt) | Builds the independent batched RMC scalar estimator. |
| [src/Estimators/EstimatorManagerCrowd.h](src/Estimators/EstimatorManagerCrowd.h) | Declares an optional reptile sample argument without changing ordinary callers. |
| [src/Estimators/EstimatorManagerCrowd.cpp](src/Estimators/EstimatorManagerCrowd.cpp) | Dispatches path samples to the batched RMC main estimator and keeps the existing block-weight and operator-estimator accumulation. |
| [src/Estimators/EstimatorManagerInput.cpp](src/Estimators/EstimatorManagerInput.cpp) | Removes the obsolete warning that the RMC scalar estimator is experimental in batched execution. |
| [src/Estimators/EstimatorManagerNew.h](src/Estimators/EstimatorManagerNew.h) | Adds the reptation selection argument to modern estimator construction. |
| [src/Estimators/EstimatorManagerNew.cpp](src/Estimators/EstimatorManagerNew.cpp) | Uses the new scalar estimator for reptation by default and rejects an incompatible explicitly selected main estimator. |
| [src/Estimators/InputSection.h](src/Estimators/InputSection.h) | Exposes parsing of a supplied set of parameter nodes. |
| [src/Estimators/InputSection.cpp](src/Estimators/InputSection.cpp) | Shares child parsing, defaulting, and validation between whole sections and delegated method parameters. |
| [src/Estimators/RMCLocalEnergyBatched.h](src/Estimators/RMCLocalEnergyBatched.h) | Defines the read-only `ReptileSample` and the batched scalar-estimator interface. |
| [src/Estimators/RMCLocalEnergyBatched.cpp](src/Estimators/RMCLocalEnergyBatched.cpp) | Accumulates mixed and center observables and emits the RMC scalar column names. |
| [src/Estimators/RMCLocalEnergyEstimator.h](src/Estimators/RMCLocalEnergyEstimator.h) | Removes the obsolete batched-input adapter from the legacy RMC estimator. |
| [src/Estimators/RMCLocalEnergyEstimator.cpp](src/Estimators/RMCLocalEnergyEstimator.cpp) | Keeps the legacy estimator's subtype name without depending on the batched input object. |
| [src/Estimators/ScalarEstimatorInputs.h](src/Estimators/ScalarEstimatorInputs.h) | Points the modern RMC input at the new estimator and recognizes the `hdf5` attribute. |
| [src/Estimators/ScalarEstimatorInputs.cpp](src/Estimators/ScalarEstimatorInputs.cpp) | Accepts the historical `hdf5="no"` spelling and rejects a request for RMC scalar HDF5 output. |

### Unit and integration tests

| File | Change |
| --- | --- |
| [src/Estimators/tests/test_EstimatorManagerNew.cpp](src/Estimators/tests/test_EstimatorManagerNew.cpp) | Verifies that modern estimator construction selects `RMCLocalEnergyBatched`. |
| [src/Estimators/tests/test_local_energy_est.cpp](src/Estimators/tests/test_local_energy_est.cpp) | Checks scalar moments and weights with different endpoint and center properties. |
| [src/QMCDrivers/tests/CMakeLists.txt](src/QMCDrivers/tests/CMakeLists.txt) | Adds the RMC tests to the batched-driver unit target. |
| [src/QMCDrivers/tests/test_RMCBatched.cpp](src/QMCDrivers/tests/test_RMCBatched.cpp) | Tests method selection, input validation, beta conversion, ring rotation and bounce, and appended observables in snapshots. |
| [tests/heg/heg_54_J2rpa/CMakeLists.txt](tests/heg/heg_54_J2rpa/CMakeLists.txt) | Registers the nonzero-twist RMC run and exact sample check for complex builds. |
| [tests/heg/heg_54_J2rpa/heg.rmc_batch_twist.xml](tests/heg/heg_54_J2rpa/heg.rmc_batch_twist.xml) | Runs a complex HEG with three reptiles over two MPI ranks and two crowds per rank. |
| [tests/solids/bccH_1x1x1_ae/CMakeLists.txt](tests/solids/bccH_1x1x1_ae/CMakeLists.txt) | Registers short and long statistical cases and the CPU-limit test, and stages the common system XML. |
| [tests/solids/bccH_1x1x1_ae/rmc_batch_system.xml](tests/solids/bccH_1x1x1_ae/rmc_batch_system.xml) | Provides the common cell, particles, orbitals, Jastrows, and Hamiltonian derived from the legacy hydrogen fixtures. |
| [tests/solids/bccH_1x1x1_ae/qmc_short_vmc_rmcbatch.in.xml](tests/solids/bccH_1x1x1_ae/qmc_short_vmc_rmcbatch.in.xml) | Exercises batched VMC handoff and checks the short RMC mixed energy and production sample count. |
| [tests/solids/bccH_1x1x1_ae/qmc_long_vmc_rmcbatch.in.xml](tests/solids/bccH_1x1x1_ae/qmc_long_vmc_rmcbatch.in.xml) | Provides the long comparison of mixed and center observables to legacy hydrogen reference values. |
| [tests/solids/bccH_1x1x1_ae/qmc_cpu_limit_rmcbatch.xml](tests/solids/bccH_1x1x1_ae/qmc_cpu_limit_rmcbatch.xml) | Exercises a time-limit stop after production has begun. |
| [tests/solids/diamondC_1x1x1_pp/CMakeLists.txt](tests/solids/diamondC_1x1x1_pp/CMakeLists.txt) | Registers the batched center spin-density run and its `stat.h5` comparison. |
| [tests/solids/diamondC_1x1x1_pp/qmc_spindens_rmcbatch_short.in.xml](tests/solids/diamondC_1x1x1_pp/qmc_spindens_rmcbatch_short.in.xml) | Keeps the legacy diamond physical fixture while using the batched spin-density operator at the center bead. |

### Documentation

| File | Change |
| --- | --- |
| [docs/methods.rst](docs/methods.rst) | Documents batched selection, supported moves and inputs, estimator defaults, bead-count precedence, and configuration-only handoff. |
| [README_BatchedRMC.md](README_BatchedRMC.md) | Explains the theory, implementation, validation, source changes, and development prompts. |

## 5. Development prompts and model settings

The Copilot session recorded the following settings during the design,
implementation, and validation:

| Setting | Recorded value |
| --- | --- |
| Model | `gpt-6.2-sol` |
| Context size | `long_context`, with a maximum prompt size of 922,000 tokens |
| Reasoning effort | `xhigh` |

The token limit is the recorded prompt capacity, not the number of tokens
consumed by any one request.

The user prompts are listed below in order. Wording is preserved, with
line wrapping for readability.

### Planning and implementation

**1. Initial plan**

> Plan the creation of a batched repatation Monte Carlo RMCBatched based on the
> legacy RMC implementation. Only PbyP moves need to be supported. The new
> driver must be in the same simple style as the VMCBatched and DMCBatched
> drivers and support the modern multi walker interface and crowds. Very simple
> comprehensible code is the goal. The plan should create new batched tests
> based on the existing legacy driver tests. All four combinations of
> real/complex full/mixed precision builds should be built and checked in the
> plan. The plan should list the current implementation gaps and how they will
> be filled. Similar to the batched VMC and DMC drivers, the new RMC driver
> only needs to be statistically equivalent to the legacy driver and does not
> need to match step by step.

**2. Legacy independence**

> Update the plan to ensure the batched rmc driver is independent from legacy
> so that the legacy rmc driver can be easily deleted in future

**3. Input parsing**

> Update the plan to include input parsing using the modern parser, as per
> VMCBatched

**4. Implementation**

> Implement the plan to create the batched RMC driver

### Validation

**5. Parallel execution**

> Run builds and tests in parallel on this machine

**6. Long statistical tests**

> Run the long-running batched and legacy rmc statistical tests
