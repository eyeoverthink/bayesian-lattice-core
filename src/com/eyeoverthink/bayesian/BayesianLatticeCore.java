package com.eyeoverthink.bayesian;

import java.security.KeyPair;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.Collectors;

/**
 * BayesianLatticeCore — Deterministic, Zero-Dependency Symbolic & Statistical Engine.
 *
 * Hardened evolution of the earlier SentientCore prototype:
 *  1. Atomic immutable records (EdgeStats, WelfordState) eliminating ConcurrentHashMap array races.
 *  2. Welford's online double-precision algorithm eliminating float32 variance cancellation.
 *  3. Exact 64-bit long epoch-ms timestamps relative to series origin t0 in double OLS regression.
 *  4. Monotonic Beta posterior-variance ActiveLearningOracle (fixing the inverted 1/(pq*n) metric).
 *  5. Strict separation between empirically observed causal edges and inferred transitive chains.
 *  6. Native Ed25519 + RFC 6962 SVA-ER/1 & OPEG/1 receipt export via SvaEr1Exporter.
 */
public class BayesianLatticeCore {

  public record EdgeStats(long successes, long trials) {}
  public record InferredChain(String cause, String via, String effect, double productProbability) {}
  public record WelfordState(long count, double mean, double m2, double min, double max) {}
  public record TimedSample(long timestampMs, double value) {}
  public record CoverageMetrics(
      long learnEvents,
      long thinkEvents,
      int causalEdges,
      int causalNodes,
      int concepts,
      int attributes,
      int statVariables,
      double meanConfidence,
      double shannonEntropyBits) {}

  // =========================================================================
  // 1. CAUSAL GRAPH — Atomic Beta-Bernoulli conjugate edge tracking
  // =========================================================================

  public static class CausalGraph {
    private final Map<String, Map<String, EdgeStats>> observedEdges = new ConcurrentHashMap<>();

    public void observe(String cause, String effect) {
      observedEdges
          .computeIfAbsent(cause, k -> new ConcurrentHashMap<>())
          .compute(effect, (k, e) -> e == null ? new EdgeStats(1L, 1L) : new EdgeStats(e.successes() + 1L, e.trials() + 1L));
    }

    public void observeAbsence(String cause, String effect) {
      observedEdges
          .computeIfAbsent(cause, k -> new ConcurrentHashMap<>())
          .compute(effect, (k, e) -> e == null ? new EdgeStats(0L, 1L) : new EdgeStats(e.successes(), e.trials() + 1L));
    }

    public EdgeStats rawStats(String cause, String effect) {
      Map<String, EdgeStats> targets = observedEdges.get(cause);
      return targets == null ? null : targets.get(effect);
    }

    /** Beta(alpha+1, beta+1) Laplace-smoothed posterior mean P(effect | cause). */
    public double probability(String cause, String effect) {
      EdgeStats e = rawStats(cause, effect);
      if (e == null) return 0.5;
      return (e.successes() + 1.0) / (e.trials() + 2.0);
    }

    /** Exact Beta posterior variance: alpha*beta / ((alpha+beta)^2 * (alpha+beta+1)). */
    public double posteriorVariance(String cause, String effect) {
      EdgeStats e = rawStats(cause, effect);
      double alpha = e == null ? 1.0 : e.successes() + 1.0;
      double beta = e == null ? 1.0 : (e.trials() - e.successes()) + 1.0;
      double ab = alpha + beta;
      return (alpha * beta) / (ab * ab * (ab + 1.0));
    }

    public double confidence(String cause, String effect) {
      if (rawStats(cause, effect) == null) return 0.0;
      return Math.max(0.0, Math.min(1.0, 1.0 - 2.0 * Math.sqrt(posteriorVariance(cause, effect))));
    }

    public List<String[]> predict(String cause) {
      Map<String, EdgeStats> targets = observedEdges.get(cause);
      if (targets == null) return Collections.emptyList();
      List<String[]> out = new ArrayList<>();
      for (Map.Entry<String, EdgeStats> entry : targets.entrySet()) {
        double p = probability(cause, entry.getKey());
        double c = confidence(cause, entry.getKey());
        out.add(new String[]{entry.getKey(), String.format(Locale.ROOT, "%.3f", p), String.format(Locale.ROOT, "%.3f", c)});
      }
      out.sort((a, b) -> Double.compare(Double.parseDouble(b[1]), Double.parseDouble(a[1])));
      return out;
    }

    public List<String[]> explain(String effect) {
      List<String[]> out = new ArrayList<>();
      for (Map.Entry<String, Map<String, EdgeStats>> entry : observedEdges.entrySet()) {
        EdgeStats st = entry.getValue().get(effect);
        if (st != null && st.trials() > 0) {
          double p = probability(entry.getKey(), effect);
          out.add(new String[]{entry.getKey(), String.format(Locale.ROOT, "%.3f", p)});
        }
      }
      out.sort((a, b) -> Double.compare(Double.parseDouble(b[1]), Double.parseDouble(a[1])));
      return out;
    }

    public List<String> traceChain(String start, String target, int maxDepth) {
      Queue<List<String>> queue = new LinkedList<>();
      queue.add(List.of(start));
      Set<String> visited = new HashSet<>();
      visited.add(start);
      int remaining = maxDepth;
      while (!queue.isEmpty() && remaining-- > 0) {
        int size = queue.size();
        for (int i = 0; i < size; i++) {
          List<String> path = queue.poll();
          String current = path.get(path.size() - 1);
          if (current.equals(target)) return path;
          Map<String, EdgeStats> targets = observedEdges.get(current);
          if (targets == null) continue;
          List<String> nexts = new ArrayList<>(targets.keySet());
          Collections.sort(nexts);
          for (String next : nexts) {
            if (visited.add(next)) {
              List<String> nextPath = new ArrayList<>(path);
              nextPath.add(next);
              queue.add(nextPath);
            }
          }
        }
      }
      return Collections.emptyList();
    }

    /** Returns inferred transitive hypotheses WITHOUT mutating observedEdges (prevents double-counting). */
    public List<InferredChain> discoverTransitiveChains(double minProductProb) {
      List<InferredChain> inferred = new ArrayList<>();
      List<String> causes = new ArrayList<>(observedEdges.keySet());
      Collections.sort(causes);
      for (String a : causes) {
        Map<String, EdgeStats> aTargets = observedEdges.get(a);
        if (aTargets == null) continue;
        for (String b : aTargets.keySet()) {
          Map<String, EdgeStats> bTargets = observedEdges.get(b);
          if (bTargets == null) continue;
          double pAB = probability(a, b);
          for (String c : bTargets.keySet()) {
            if (c.equals(a) || aTargets.containsKey(c)) continue;
            double prod = pAB * probability(b, c);
            if (prod >= minProductProb) inferred.add(new InferredChain(a, b, c, prod));
          }
        }
      }
      inferred.sort((x, y) -> Double.compare(y.productProbability(), x.productProbability()));
      return inferred;
    }

    public boolean hasCycle() {
      Set<String> visiting = new HashSet<>();
      Set<String> visited = new HashSet<>();
      for (String node : observedEdges.keySet()) {
        if (dfsCycle(node, visiting, visited)) return true;
      }
      return false;
    }

    private boolean dfsCycle(String node, Set<String> visiting, Set<String> visited) {
      if (visited.contains(node)) return false;
      if (!visiting.add(node)) return true;
      Map<String, EdgeStats> nexts = observedEdges.get(node);
      if (nexts != null) {
        for (String n : nexts.keySet()) {
          if (dfsCycle(n, visiting, visited)) return true;
        }
      }
      visiting.remove(node);
      visited.add(node);
      return false;
    }

    public int edgeCount() {
      int sum = 0;
      for (Map<String, EdgeStats> t : observedEdges.values()) sum += t.size();
      return sum;
    }

    public int nodeCount() {
      Set<String> nodes = new HashSet<>(observedEdges.keySet());
      for (Map<String, EdgeStats> t : observedEdges.values()) nodes.addAll(t.keySet());
      return nodes.size();
    }

    public double shannonEntropyBits() {
      List<Double> weights = new ArrayList<>();
      double total = 0.0;
      for (Map<String, EdgeStats> t : observedEdges.values()) {
        for (EdgeStats e : t.values()) {
          if (e.trials() > 0) {
            weights.add((double) e.trials());
            total += e.trials();
          }
        }
      }
      if (total <= 0.0) return 0.0;
      double h = 0.0;
      for (double w : weights) {
        double p = w / total;
        if (p > 0.0) h -= p * (Math.log(p) / Math.log(2.0));
      }
      return h;
    }

    public Map<String, Map<String, EdgeStats>> snapshot() {
      Map<String, Map<String, EdgeStats>> copy = new TreeMap<>();
      for (Map.Entry<String, Map<String, EdgeStats>> e : observedEdges.entrySet()) {
        copy.put(e.getKey(), new TreeMap<>(e.getValue()));
      }
      return copy;
    }
  }

  // =========================================================================
  // 2. SUFFICIENT STATISTICS — Welford's online algorithm + 64-bit timestamps
  // =========================================================================

  public static class SufficientStats {
    private static final int MAX_SERIES_LENGTH = 100;
    private final Map<String, WelfordState> stats = new ConcurrentHashMap<>();
    private final Map<String, List<TimedSample>> timeSeries = new ConcurrentHashMap<>();

    public void observe(String concept, double value) {
      stats.compute(concept, (k, s) -> {
        if (s == null) return new WelfordState(1L, value, 0.0, value, value);
        long n = s.count() + 1L;
        double delta = value - s.mean();
        double mean = s.mean() + delta / n;
        double delta2 = value - mean;
        double m2 = s.m2() + delta * delta2;
        return new WelfordState(n, mean, m2, Math.min(s.min(), value), Math.max(s.max(), value));
      });
    }

    public void observeWithTime(String concept, double value, long timestampMs) {
      observe(concept, value);
      List<TimedSample> series = timeSeries.computeIfAbsent(concept, k -> new ArrayList<>());
      synchronized (series) {
        series.add(new TimedSample(timestampMs, value));
        if (series.size() > MAX_SERIES_LENGTH) series.remove(0);
      }
    }

    public long count(String concept) {
      WelfordState s = stats.get(concept);
      return s == null ? 0L : s.count();
    }

    public double mean(String concept) {
      WelfordState s = stats.get(concept);
      return s == null ? 0.0 : s.mean();
    }

    /** Sample variance (Welford m2 / (n - 1)), avoiding catastrophic cancellation. */
    public double variance(String concept) {
      WelfordState s = stats.get(concept);
      if (s == null || s.count() < 2L) return Double.POSITIVE_INFINITY;
      return Math.max(0.0, s.m2() / (s.count() - 1L));
    }

    public double stddev(String concept) {
      double v = variance(concept);
      return Double.isInfinite(v) ? Double.POSITIVE_INFINITY : Math.sqrt(v);
    }

    public double[] confidenceInterval95(String concept) {
      long n = count(concept);
      if (n < 2L) return new double[]{Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY};
      double m = mean(concept);
      double se = stddev(concept) / Math.sqrt(n);
      return new double[]{m - 1.96 * se, m + 1.96 * se};
    }

    public double anomalyZScore(String concept, double value) {
      long n = count(concept);
      if (n < 2L) return 0.0;
      double sd = stddev(concept);
      if (sd < 1e-12) return value == mean(concept) ? 0.0 : 10.0;
      return Math.abs(value - mean(concept)) / sd;
    }

    /** Exact OLS slope (value per second) using 64-bit long timestamps relative to series t0. */
    public double trendPerSecond(String concept) {
      List<TimedSample> series = timeSeries.get(concept);
      if (series == null) return 0.0;
      synchronized (series) {
        int n = series.size();
        if (n < 2) return 0.0;
        long t0 = series.get(0).timestampMs();
        double sumT = 0.0, sumV = 0.0, sumTV = 0.0, sumT2 = 0.0;
        for (TimedSample pt : series) {
          double t = (pt.timestampMs() - t0) / 1000.0;
          double v = pt.value();
          sumT += t;
          sumV += v;
          sumTV += t * v;
          sumT2 += t * t;
        }
        double denom = n * sumT2 - sumT * sumT;
        return Math.abs(denom) < 1e-15 ? 0.0 : (n * sumTV - sumT * sumV) / denom;
      }
    }

    public int conceptCount() {
      return stats.size();
    }

    Map<String, WelfordState> internalMap() {
      return stats;
    }
  }

  // =========================================================================
  // 3. ACTIVE LEARNING ORACLE — Ranks highest posterior uncertainty monotonically
  // =========================================================================

  public static class ActiveLearningOracle {
    private final CausalGraph graph;
    private final SufficientStats stats;

    ActiveLearningOracle(CausalGraph graph, SufficientStats stats) {
      this.graph = graph;
      this.stats = stats;
    }

    public String whatToLearnNext() {
      String best = null;
      double bestScore = -1.0;

      for (Map.Entry<String, Map<String, EdgeStats>> causeEntry : graph.observedEdges.entrySet()) {
        for (String effect : causeEntry.getValue().keySet()) {
          double variance = graph.posteriorVariance(causeEntry.getKey(), effect);
          if (variance > bestScore) {
            bestScore = variance;
            best = causeEntry.getKey() + " -> " + effect +
                String.format(Locale.ROOT, " (beta_var=%.4f)", variance);
          }
        }
      }

      for (Map.Entry<String, WelfordState> entry : stats.internalMap().entrySet()) {
        WelfordState s = entry.getValue();
        if (s.count() < 2L) continue;
        double var = s.m2() / (s.count() - 1L);
        double se2 = var / s.count(); // standard error squared of the mean
        if (se2 > bestScore) {
          bestScore = se2;
          best = entry.getKey() + String.format(Locale.ROOT, " (mean_se2=%.4f)", se2);
        }
      }

      return best != null ? best : "EMPTY_GRAPH — observe first statement";
    }
  }

  // =========================================================================
  // 4. ANALOGY ENGINE & FORMAL CONCEPT LATTICE
  // =========================================================================

  public static class AnalogyEngine {
    private final CausalGraph graph;

    AnalogyEngine(CausalGraph graph) {
      this.graph = graph;
    }

    public String solve(String a, String b, String c) {
      Relationship rAB = extractRelationship(a, b);
      if (rAB == null) return "UNKNOWN (no causal link between " + a + " and " + b + ")";
      Map<String, EdgeStats> cTargets = graph.observedEdges.get(c);
      if (cTargets == null || cTargets.isEmpty()) return "UNKNOWN (" + c + " has no known effects)";

      String bestD = null;
      double bestSim = -1.0;
      for (String d : cTargets.keySet()) {
        Relationship rCD = extractRelationship(c, d);
        if (rCD == null) continue;
        double sim = rAB.similarity(rCD);
        if (sim > bestSim) {
          bestSim = sim;
          bestD = d;
        }
      }
      return bestD != null
          ? bestD + String.format(Locale.ROOT, " (sim=%.1f%% via %s)", bestSim * 100.0, rAB.type)
          : "UNKNOWN (no structural match)";
    }

    private Relationship extractRelationship(String a, String b) {
      double pAB = graph.probability(a, b);
      double pBA = graph.probability(b, a);
      double conf = Math.max(graph.confidence(a, b), graph.confidence(b, a));
      if (conf < 0.01) return null;
      String type;
      if (pAB > 0.65 && pBA <= 0.55) type = "CAUSES";
      else if (pBA > 0.65 && pAB <= 0.55) type = "CAUSED_BY";
      else if (pAB > 0.6 && pBA > 0.6) type = "BIDIRECTIONAL";
      else type = "ASSOCIATED";
      return new Relationship(type, pAB, pBA);
    }

    record Relationship(String type, double forwardP, double reverseP) {
      double similarity(Relationship other) {
        double typeSim = type.equals(other.type) ? 1.0 : 0.3;
        double pSim = 1.0 - Math.abs(forwardP - other.forwardP);
        double rSim = 1.0 - Math.abs(reverseP - other.reverseP);
        return typeSim * 0.5 + pSim * 0.3 + rSim * 0.2;
      }
    }
  }

  public static class ConceptLattice {
    private final Map<String, Set<String>> objectAttrs = new ConcurrentHashMap<>();
    private final Map<String, Set<String>> attrObjects = new ConcurrentHashMap<>();

    public void teach(String object, String attribute) {
      objectAttrs.computeIfAbsent(object, k -> ConcurrentHashMap.newKeySet()).add(attribute);
      attrObjects.computeIfAbsent(attribute, k -> ConcurrentHashMap.newKeySet()).add(object);
    }

    public Set<String> describe(String object) {
      return Collections.unmodifiableSet(objectAttrs.getOrDefault(object, Collections.emptySet()));
    }

    public Set<String> extent(Set<String> attributes) {
      Set<String> result = null;
      for (String attr : attributes) {
        Set<String> objs = attrObjects.getOrDefault(attr, Collections.emptySet());
        if (result == null) result = new HashSet<>(objs);
        else result.retainAll(objs);
      }
      return result == null ? Collections.emptySet() : Collections.unmodifiableSet(result);
    }

    public Set<String> intent(Set<String> objects) {
      Set<String> result = null;
      for (String obj : objects) {
        Set<String> attrs = objectAttrs.getOrDefault(obj, Collections.emptySet());
        if (result == null) result = new HashSet<>(attrs);
        else result.retainAll(attrs);
      }
      return result == null ? Collections.emptySet() : Collections.unmodifiableSet(result);
    }

    public List<String[]> classify(String object) {
      Set<String> myAttrs = objectAttrs.getOrDefault(object, Collections.emptySet());
      if (myAttrs.isEmpty()) return Collections.emptyList();
      List<String[]> out = new ArrayList<>();
      for (Map.Entry<String, Set<String>> entry : objectAttrs.entrySet()) {
        if (entry.getKey().equals(object)) continue;
        Set<String> shared = new HashSet<>(myAttrs);
        shared.retainAll(entry.getValue());
        if (!shared.isEmpty()) {
          double sim = (double) shared.size() / Math.max(myAttrs.size(), entry.getValue().size());
          out.add(new String[]{entry.getKey(), String.format(Locale.ROOT, "%.1f%%", sim * 100.0), shared.toString()});
        }
      }
      out.sort((a, b) -> Double.compare(Double.parseDouble(b[1].replace("%", "")), Double.parseDouble(a[1].replace("%", ""))));
      return out;
    }

    public int objectCount() { return objectAttrs.size(); }
    public int attributeCount() { return attrObjects.size(); }
  }

  // =========================================================================
  // 5. UNIFIED CORE FACADE
  // =========================================================================

  private final CausalGraph causal = new CausalGraph();
  private final SufficientStats stats = new SufficientStats();
  private final ActiveLearningOracle oracle = new ActiveLearningOracle(causal, stats);
  private final AnalogyEngine analogy = new AnalogyEngine(causal);
  private final ConceptLattice lattice = new ConceptLattice();
  private final AtomicLong learnCount = new AtomicLong(0);
  private final AtomicLong thinkCount = new AtomicLong(0);

  public CausalGraph getCausal() { return causal; }
  public SufficientStats getStats() { return stats; }
  public ActiveLearningOracle getOracle() { return oracle; }
  public AnalogyEngine getAnalogy() { return analogy; }
  public ConceptLattice getLattice() { return lattice; }

  public String learn(String statement) {
    learnCount.incrementAndGet();
    String s = statement.trim();
    String lower = s.toLowerCase(Locale.ROOT);
    StringBuilder out = new StringBuilder();

    if (lower.contains(" does not cause ") || lower.contains(" cannot cause ")) {
      String[] parts = s.split("(?i)\\s+(?:does not cause|cannot cause)\\s+", 2);
      if (parts.length == 2) {
        String c = parts[0].trim().toUpperCase(Locale.ROOT);
        String e = parts[1].trim().toUpperCase(Locale.ROOT).replaceAll("[.?]", "");
        causal.observeAbsence(c, e);
        out.append("Absence: ").append(c).append(" -/-> ").append(e);
      }
    } else if (lower.contains(" causes ") || lower.contains(" leads to ") || lower.contains(" results in ")) {
      String[] parts = s.split("(?i)\\s+(?:causes|leads to|results in)\\s+", 2);
      if (parts.length == 2) {
        String c = parts[0].trim().toUpperCase(Locale.ROOT);
        String e = parts[1].trim().toUpperCase(Locale.ROOT).replaceAll("[.?]", "");
        causal.observe(c, e);
        out.append("Causal: ").append(c).append(" -> ").append(e)
            .append(String.format(Locale.ROOT, " P=%.3f", causal.probability(c, e)));
      }
    } else if (lower.contains(" has ")) {
      String[] parts = s.split("(?i)\\s+has\\s+", 2);
      if (parts.length == 2) {
        String obj = parts[0].trim().toUpperCase(Locale.ROOT);
        String attr = parts[1].trim().toUpperCase(Locale.ROOT).replaceAll("[.?]", "");
        lattice.teach(obj, attr);
        out.append("Attribute: ").append(obj).append(" HAS ").append(attr);
      }
    } else if (lower.contains(" is a ") || lower.contains(" is an ")) {
      String[] parts = s.split("(?i)\\s+(?:is a|is an)\\s+", 2);
      if (parts.length == 2) {
        String obj = parts[0].trim().toUpperCase(Locale.ROOT);
        String attr = parts[1].trim().toUpperCase(Locale.ROOT).replaceAll("[.?]", "");
        lattice.teach(obj, attr);
        out.append("Category: ").append(obj).append(" IS_A ").append(attr);
      }
    } else {
      String[] numParts = s.split("(?i)\\s+(?:is|=|:)\\s+", 2);
      if (numParts.length == 2) {
        String raw = numParts[1].trim();
        if (!raw.isEmpty() && (raw.charAt(0) == '-' || Character.isDigit(raw.charAt(0)))) {
          double v = Double.parseDouble(raw.replaceAll("[^0-9.\\-]", ""));
          String concept = numParts[0].trim().toUpperCase(Locale.ROOT);
          stats.observeWithTime(concept, v, System.currentTimeMillis());
          out.append("Stat: ").append(concept).append(String.format(Locale.ROOT, " mean=%.4f", stats.mean(concept)));
        }
      }
    }
    return out.toString();
  }

  public String think(String question) {
    thinkCount.incrementAndGet();
    String q = question.trim();
    String lower = q.toLowerCase(Locale.ROOT);
    if (lower.startsWith("why ")) {
      String eff = q.substring(4).trim().toUpperCase(Locale.ROOT).replaceAll("[?.]", "");
      List<String[]> causes = causal.explain(eff);
      return causes.isEmpty() ? "UNKNOWN" : causes.stream().map(r -> r[0] + "(P=" + r[1] + ")").collect(Collectors.joining(", "));
    }
    if (lower.startsWith("what if ")) {
      String cause = q.substring(8).trim().toUpperCase(Locale.ROOT).replaceAll("[?.]", "");
      List<String[]> preds = causal.predict(cause);
      return preds.isEmpty() ? "UNKNOWN" : preds.stream().map(r -> r[0] + "(P=" + r[1] + ")").collect(Collectors.joining(", "));
    }
    if (lower.contains(" is to ") && lower.contains(" as ")) {
      String[] parts = q.split("(?i)\\s+is to\\s+|\\s+as\\s+");
      if (parts.length >= 3) {
        return analogy.solve(
            parts[0].trim().toUpperCase(Locale.ROOT),
            parts[1].trim().toUpperCase(Locale.ROOT),
            parts[2].trim().toUpperCase(Locale.ROOT).replaceAll("[?.]", ""));
      }
    }
    return oracle.whatToLearnNext();
  }

  public CoverageMetrics coverageMetrics() {
    double confSum = 0.0;
    int edges = 0;
    for (Map.Entry<String, Map<String, EdgeStats>> e : causal.observedEdges.entrySet()) {
      for (String eff : e.getValue().keySet()) {
        edges++;
        confSum += causal.confidence(e.getKey(), eff);
      }
    }
    return new CoverageMetrics(
        learnCount.get(),
        thinkCount.get(),
        edges,
        causal.nodeCount(),
        lattice.objectCount(),
        lattice.attributeCount(),
        stats.conceptCount(),
        edges > 0 ? confSum / edges : 0.0,
        causal.shannonEntropyBits());
  }

  /** Export an Ed25519 + RFC 6962 Merkle signed OPEG/1 receipt for any verified engine summary. */
  public String exportSignedReceiptJson(String missionId, Map<String, Object> empiricalSummary, Instant timestamp) throws Exception {
    KeyPair kp = SvaEr1Exporter.generateKeyPair();
    String pubHex = SvaEr1Exporter.rawPublicKeyHex(kp);
    CoverageMetrics m = coverageMetrics();
    List<SvaEr1Exporter.Event> events = List.of(
        new SvaEr1Exporter.Event(
            "bayesian_lattice.metrics",
            "BayesianLatticeCore",
            Map.of("causalEdges", m.causalEdges(), "concepts", m.concepts(), "statVariables", m.statVariables()),
            timestamp));
    SvaEr1Exporter.ExportBundle bundle = SvaEr1Exporter.export(
        "bayesian-lattice-core",
        missionId,
        empiricalSummary,
        events,
        kp.getPrivate(),
        pubHex,
        "unattested",
        timestamp);
    return SvaEr1Exporter.canonical(bundle.opegEnvelope());
  }
}
