import com.eyeoverthink.bayesian.BayesianLatticeCore;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.*;

public class BayesianLatticeCoreTest {

  private static void assertTrue(boolean cond, String msg) {
    if (!cond) throw new AssertionError("FAIL: " + msg);
  }

  private static void assertClose(double actual, double expected, double tol, String msg) {
    if (Math.abs(actual - expected) > tol || Double.isNaN(actual)) {
      throw new AssertionError("FAIL: " + msg + " expected=" + expected + " actual=" + actual);
    }
  }

  public static void main(String[] args) throws Exception {
    // 1. Welford large-offset variance stability (no float32 catastrophic cancellation)
    BayesianLatticeCore core1 = new BayesianLatticeCore();
    core1.getStats().observe("OFFSET_METRIC", 1_000_000.1);
    core1.getStats().observe("OFFSET_METRIC", 1_000_000.2);
    core1.getStats().observe("OFFSET_METRIC", 1_000_000.3);
    assertClose(core1.getStats().mean("OFFSET_METRIC"), 1_000_000.2, 1e-9, "Welford large-offset mean");
    assertClose(core1.getStats().variance("OFFSET_METRIC"), 0.01, 1e-8, "Welford sample variance == 0.01");

    // 2. 64-bit long epoch-ms timestamp OLS regression (fixes float32 131-second truncation)
    long baseMs = 1_796_336_000_000L; // ~2026-12-03 epoch ms (> 2^40)
    for (int i = 0; i < 5; i++) {
      core1.getStats().observeWithTime("CPU_TEMP", 40.0 + i * 2.5, baseMs + i * 1000L);
    }
    assertClose(core1.getStats().trendPerSecond("CPU_TEMP"), 2.5, 1e-6, "Exact sub-minute OLS slope 2.5/sec");

    // 3. Monotonic Beta posterior-variance ActiveLearningOracle (uncertainty strictly decreases with evidence)
    BayesianLatticeCore core2 = new BayesianLatticeCore();
    for (int i = 0; i < 100; i++) core2.getCausal().observe("CERTAIN_A", "CERTAIN_B");
    core2.getCausal().observe("UNCERTAIN_X", "UNCERTAIN_Y");
    core2.getCausal().observeAbsence("UNCERTAIN_X", "UNCERTAIN_Y");
    double varCertain = core2.getCausal().posteriorVariance("CERTAIN_A", "CERTAIN_B");
    double varUncertain = core2.getCausal().posteriorVariance("UNCERTAIN_X", "UNCERTAIN_Y");
    assertTrue(varUncertain > varCertain * 10.0, "Uncertain edge variance must exceed 100-trial edge");
    String suggestion = core2.getOracle().whatToLearnNext();
    assertTrue(suggestion.startsWith("UNCERTAIN_X -> UNCERTAIN_Y"), "Oracle must pick UNCERTAIN_X -> UNCERTAIN_Y, got: " + suggestion);

    // 4. Strict separation of observed causal edges vs inferred transitive chains
    BayesianLatticeCore core3 = new BayesianLatticeCore();
    core3.learn("A causes B");
    core3.learn("B causes C");
    int beforeEdges = core3.getCausal().edgeCount();
    List<BayesianLatticeCore.InferredChain> inferred = core3.getCausal().discoverTransitiveChains(0.4);
    assertTrue(inferred.size() == 1 && inferred.get(0).cause().equals("A") && inferred.get(0).effect().equals("C"),
        "Transitive A->C inferred");
    assertTrue(core3.getCausal().edgeCount() == beforeEdges, "discoverTransitiveChains must NOT mutate observedEdges");

    // 5. Multi-threaded concurrency stress test (zero lost updates)
    BayesianLatticeCore core4 = new BayesianLatticeCore();
    int threads = 8;
    int perThread = 1000;
    ExecutorService pool = Executors.newFixedThreadPool(threads);
    List<Future<?>> futures = new ArrayList<>();
    for (int t = 0; t < threads; t++) {
      futures.add(pool.submit(() -> {
        for (int i = 0; i < perThread; i++) {
          core4.getCausal().observe("LOAD", "LATENCY");
          core4.getStats().observe("REQ_MS", 10.0);
        }
      }));
    }
    for (Future<?> f : futures) f.get();
    pool.shutdown();
    assertTrue(core4.getCausal().rawStats("LOAD", "LATENCY").trials() == 8000L, "Atomic CausalGraph trials == 8000");
    assertTrue(core4.getStats().count("REQ_MS") == 8000L, "Atomic Welford count == 8000");

    // 6. ConceptLattice extent/intent, AnalogyEngine, and SVA-ER/1 Java -> Node interop receipt
    BayesianLatticeCore core5 = new BayesianLatticeCore();
    core5.learn("Fire causes burns");
    core5.learn("Fire causes burns");
    core5.learn("Ice causes frostbite");
    core5.learn("Ice causes frostbite");
    core5.learn("Dog is a mammal");
    core5.learn("Dog has fur");
    core5.learn("Cat is a mammal");
    core5.learn("Cat has fur");
    Set<String> furryMammals = core5.getLattice().extent(Set.of("MAMMAL", "FUR"));
    assertTrue(furryMammals.equals(Set.of("DOG", "CAT")), "ConceptLattice extent returns DOG & CAT");
    Set<String> shared = core5.getLattice().intent(Set.of("DOG", "CAT"));
    assertTrue(shared.equals(Set.of("MAMMAL", "FUR")), "ConceptLattice intent returns MAMMAL & FUR");
    String analogy = core5.think("Fire is to burns as Ice is to ?");
    assertTrue(analogy.startsWith("FROSTBITE"), "Analogy solved FROSTBITE, got: " + analogy);

    Map<String, Object> summary = new LinkedHashMap<>();
    summary.put("engine", "bayesian-lattice-core");
    summary.put("analogyAnswer", "FROSTBITE");
    summary.put("welfordVarianceVerified", true);
    summary.put("concurrentTrials", 8000);
    String opegJson = core5.exportSignedReceiptJson("blc-test-001", summary, Instant.parse("2026-12-03T22:00:00.000Z"));
    Files.createDirectories(Path.of("build"));
    Files.writeString(Path.of("build", "java-receipt-opeg.json"), opegJson, StandardCharsets.UTF_8);

    System.out.println("PASS: all 6 BayesianLatticeCoreTest suites + Java SVA-ER/1 receipt emitted.");
  }
}
