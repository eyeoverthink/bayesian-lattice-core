# Bayesian Lattice Core (`v1.0.0`)

Deterministic, zero-dependency **Java 21+** symbolic & statistical inference core combining:
- **`CausalGraph`:** Thread-safe Beta-Bernoulli conjugate edge updating (`(s+1)/(n+2)`), abductive `explain()`, forward `predict()`, cycle detection, and non-mutating transitive chain discovery.
- **`SufficientStats`:** $O(1)$-space **Welford online mean/variance** + sliding-window OLS trend regression over exact 64-bit `long` millisecond timestamps.
- **`ActiveLearningOracle`:** Exact Beta posterior-variance ranking for uncertainty-driven active learning.
- **`ConceptLattice` & `AnalogyEngine`:** Formal Concept Analysis (`extent()` / `intent()`) and structural subgraph analogy matching.
- **`SvaEr1Exporter`:** Pure JDK 21+ Ed25519 + RFC 6962 Merkle `SVA-ER/1` + `OPEG/1` receipt emission verified cross-runtime by `@eyeoverthink/sva-gate@1.0.0` (open-source Apache-2.0 dependency for Node interop tests).

## Mathematical & Engineering Hardening (Upgrading Earlier `SentientCore` Prototype)

| Bug in Prototype | Root Cause | Fix in `BayesianLatticeCore` |
| --- | --- | --- |
| Broken sub-minute OLS trends | 64-bit `long` epoch ms cast into 32-bit `float` (131s quantum) | `record TimedSample(long timestampMs, double value)` relative to `t0` in `double` |
| Variance cancellation / negative variance | Naive `sumSq / n - mean^2` in 32-bit `float` | Numerically stable double-precision **Welford online algorithm** |
| Inverted active-learning uncertainty | `1 / (p*(1-p)*n)` diverges at `p -> 1` (100/100 beats 1/2) | Exact **Beta posterior variance** $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ |
| Bayesian double-counting | Self-feeding echo buffer + synthetic chains written to `edges` | Strict read-only `discoverTransitiveChains()` separation |
| ConcurrentHashMap race | Mutating shared `float[]` outside map lock | Atomic `ConcurrentHashMap.compute()` on immutable Java `record`s |

## Quick Start & Cross-Runtime Verification

```bash
npm install
npm test
```

Running `npm test`:
1. Compiles `BayesianLatticeCore.java`, `SvaEr1Exporter.java`, and `BayesianLatticeCoreTest.java` on JDK 21+.
2. Executes all 6 regression suites (Welford stability, `long` OLS slope, Beta variance oracle monotonicity, chain isolation, 8-thread concurrency stress test, Formal Concept Lattice + Analogy).
3. Emits a Java Ed25519 + RFC 6962 `SVA-ER/1` receipt (`build/java-receipt-opeg.json`) and verifies it offline in Node via `@eyeoverthink/sva-gate`.
