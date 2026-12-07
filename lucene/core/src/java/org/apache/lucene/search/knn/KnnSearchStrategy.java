/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.lucene.search.knn;

import java.util.Objects;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.search.HnswQueueSaturationCollector;

/**
 * KnnSearchStrategy is a strategy for kNN search, providing additional search strategy
 * configuration
 *
 * @lucene.experimental
 */
public abstract class KnnSearchStrategy {
  public static final int DEFAULT_FILTERED_SEARCH_THRESHOLD = 60;

  /** Override and implement search strategy instance equivalence properly in a subclass. */
  @Override
  public abstract boolean equals(Object obj);

  /**
   * Override and implement search strategy hash code properly in a subclass.
   *
   * @see #equals(Object)
   */
  @Override
  public abstract int hashCode();

  /** Signal processing of the next block of vectors. */
  public abstract void nextVectorsBlock();

  /**
   * A strategy for kNN search that uses HNSW
   *
   * @lucene.experimental
   */
  public static class Hnsw extends KnnSearchStrategy {
    public static final Hnsw DEFAULT = new Hnsw(DEFAULT_FILTERED_SEARCH_THRESHOLD);

    private final int filteredSearchThreshold;

    /**
     * Create a new Hnsw strategy
     *
     * @param filteredSearchThreshold threshold for filtered search, a percentage value from 0 to
     *     100 where 0 means never use filtered search and 100 means always use filtered search.
     */
    public Hnsw(int filteredSearchThreshold) {
      if (filteredSearchThreshold < 0 || filteredSearchThreshold > 100) {
        throw new IllegalArgumentException("filteredSearchThreshold must be >= 0 and <= 100");
      }
      this.filteredSearchThreshold = filteredSearchThreshold;
    }

    public int filteredSearchThreshold() {
      return filteredSearchThreshold;
    }

    /**
     * Whether to use filtered search based on the ratio of vectors that pass the filter
     *
     * @param ratioPassingFilter ratio of vectors that pass the filter
     * @return true if filtered search should be used
     */
    public final boolean useFilteredSearch(float ratioPassingFilter) {
      assert ratioPassingFilter >= 0 && ratioPassingFilter <= 1;
      return ratioPassingFilter * 100 < filteredSearchThreshold;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (o == null || getClass() != o.getClass()) return false;
      Hnsw hnsw = (Hnsw) o;
      return filteredSearchThreshold == hnsw.filteredSearchThreshold;
    }

    @Override
    public int hashCode() {
      return Objects.hashCode(filteredSearchThreshold);
    }

    @Override
    public void nextVectorsBlock() {}
  }

  /**
   * An HNSW strategy that replaces the conventional beam-search stopping rule with the distance
   * adaptive termination condition of Adaptive Beam Search (ABS), see <a
   * href="https://arxiv.org/abs/2505.15636">Al-Jazzazi et al., "Distance Adaptive Beam Search for
   * Provably Accurate Graph-Based Nearest Neighbor Search"</a>.
   *
   * <p>Conventional beam search keeps the {@code k} best nodes seen so far (where {@code k} is
   * {@link org.apache.lucene.search.KnnCollector#k()}) and stops as soon as the closest unexpanded
   * candidate is farther from the query than the k-th best node. ABS instead stops when the closest
   * unexpanded candidate {@code x} satisfies {@code d(q, x) >= (1 + gamma) * d_k}, where {@code
   * d_k} is the distance from the query to the k-th nearest node found so far. Nodes outside that
   * radius are also never added to the candidate queue. With {@code gamma = 0} this is plain greedy
   * search with a beam of {@code k}; larger values search longer, trading more distance
   * computations for higher recall. Because the radius scales with the distances themselves, the
   * search spends less effort on easy queries and more on hard ones than a fixed-width beam does.
   * On a navigable graph, any {@code 0 < gamma <= 2} guarantees that every node not returned is at
   * least {@code gamma / 2} times as far as the farthest returned node.
   *
   * <p>Since the rule is stated in terms of distances, scores are converted back to distances using
   * the field's {@link org.apache.lucene.index.VectorSimilarityFunction}: the exact Euclidean
   * distance for {@code EUCLIDEAN}, and the Euclidean distance between unit vectors for {@code
   * DOT_PRODUCT} and {@code COSINE}. Byte vectors with {@code DOT_PRODUCT} only need to share a
   * norm, which is not recoverable from scores, so they fall back to conventional beam search.
   * {@code MAXIMUM_INNER_PRODUCT} has no metric; for it the inverse of the score is used as a
   * distance proxy.
   *
   * <p>ABS spends much more effort than a fixed beam on the hardest queries, so tail latency can be
   * worse at the same mean recall. {@link AdaptiveBeam#AdaptiveBeam(float, int, int)} caps that
   * extra effort. The adaptive rule applies to unfiltered searches and to filtered searches that do
   * not switch to the dedicated filtered graph search. Readers that do not supply a similarity
   * function to the graph searcher fall back to conventional beam search.
   *
   * <p>Each segment is searched on its own, with a radius relative to that segment's k-th best hit.
   * This works well on indexes with one or a few large segments (for instance force-merged ones). A
   * small segment usually holds nothing close to the query, so its radius covers a large part of
   * it; on indexes with many small segments ABS is typically no cheaper than conventional beam
   * search at the same recall.
   *
   * @lucene.experimental
   */
  public static class AdaptiveBeam extends Hnsw {
    private final float gamma;
    private final int maxAdaptiveVisits;

    /**
     * Create a new adaptive beam search strategy with no visit cap and the default filtered search
     * threshold.
     *
     * @param gamma the slack of the termination radius, must be finite and {@code >= 0}
     */
    public AdaptiveBeam(float gamma) {
      this(gamma, Integer.MAX_VALUE, DEFAULT_FILTERED_SEARCH_THRESHOLD);
    }

    /**
     * Create a new adaptive beam search strategy with no visit cap.
     *
     * @param gamma the slack of the termination radius, must be finite and {@code >= 0}
     * @param filteredSearchThreshold see {@link Hnsw#Hnsw(int)}
     */
    public AdaptiveBeam(float gamma, int filteredSearchThreshold) {
      this(gamma, Integer.MAX_VALUE, filteredSearchThreshold);
    }

    /**
     * Create a new adaptive beam search strategy.
     *
     * @param gamma the slack of the termination radius, must be finite and {@code >= 0}
     * @param maxAdaptiveVisits once a search of a single graph has visited this many nodes, it
     *     stops using the adaptive radius and finishes with the conventional stopping rule (as if
     *     {@code gamma} were 0). This bounds the extra work ABS spends on hard queries, which
     *     otherwise dominates tail latency. Unlike {@link
     *     org.apache.lucene.search.KnnCollector#visitLimit()} the search is not cut off: it still
     *     converges greedily to the closest nodes around what it has found. Must be {@code > 0};
     *     {@link Integer#MAX_VALUE} means no cap.
     * @param filteredSearchThreshold see {@link Hnsw#Hnsw(int)}
     */
    public AdaptiveBeam(float gamma, int maxAdaptiveVisits, int filteredSearchThreshold) {
      super(filteredSearchThreshold);
      if (Float.isFinite(gamma) == false || gamma < 0) {
        throw new IllegalArgumentException("gamma must be finite and >= 0, got " + gamma);
      }
      if (maxAdaptiveVisits <= 0) {
        throw new IllegalArgumentException(
            "maxAdaptiveVisits must be > 0, got " + maxAdaptiveVisits);
      }
      this.gamma = gamma;
      this.maxAdaptiveVisits = maxAdaptiveVisits;
    }

    /** The slack of the termination radius. */
    public float gamma() {
      return gamma;
    }

    /**
     * The number of visited nodes after which a graph search falls back to the conventional
     * stopping rule, {@link Integer#MAX_VALUE} if uncapped.
     */
    public int maxAdaptiveVisits() {
      return maxAdaptiveVisits;
    }

    @Override
    public boolean equals(Object obj) {
      return super.equals(obj)
          && Float.compare(gamma, ((AdaptiveBeam) obj).gamma) == 0
          && maxAdaptiveVisits == ((AdaptiveBeam) obj).maxAdaptiveVisits;
    }

    @Override
    public int hashCode() {
      return Objects.hash(filteredSearchThreshold(), gamma, maxAdaptiveVisits);
    }

    @Override
    public String toString() {
      return "AdaptiveBeam(gamma="
          + gamma
          + ", maxAdaptiveVisits="
          + maxAdaptiveVisits
          + ", filteredSearchThreshold="
          + filteredSearchThreshold()
          + ")";
    }
  }

  /**
   * A strategy for kNN search that uses a set of entry points to start the search
   *
   * @lucene.experimental
   */
  public static class Seeded extends KnnSearchStrategy {
    private final DocIdSetIterator entryPoints;
    private final int numberOfEntryPoints;
    private final KnnSearchStrategy originalStrategy;

    public Seeded(
        DocIdSetIterator entryPoints, int numberOfEntryPoints, KnnSearchStrategy originalStrategy) {
      if (numberOfEntryPoints < 0) {
        throw new IllegalArgumentException("numberOfEntryPoints must be >= 0");
      }
      this.numberOfEntryPoints = numberOfEntryPoints;
      if (numberOfEntryPoints > 0 && entryPoints == null) {
        throw new IllegalArgumentException("entryPoints must not be null");
      }
      this.entryPoints = entryPoints == null ? DocIdSetIterator.empty() : entryPoints;
      this.originalStrategy = originalStrategy;
    }

    /**
     * Iterator of valid entry points for the kNN search
     *
     * @return DocIdSetIterator of entry points
     */
    public DocIdSetIterator entryPoints() {
      return entryPoints;
    }

    /**
     * Number of valid entry points for the kNN search
     *
     * @return number of entry points
     */
    public int numberOfEntryPoints() {
      return numberOfEntryPoints;
    }

    /**
     * Original strategy to use after seeding
     *
     * @return original strategy
     */
    public KnnSearchStrategy originalStrategy() {
      return originalStrategy;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (o == null || getClass() != o.getClass()) return false;
      Seeded seeded = (Seeded) o;
      return numberOfEntryPoints == seeded.numberOfEntryPoints
          && Objects.equals(entryPoints, seeded.entryPoints)
          && Objects.equals(originalStrategy, seeded.originalStrategy);
    }

    @Override
    public int hashCode() {
      return Objects.hash(entryPoints, numberOfEntryPoints, originalStrategy);
    }

    @Override
    public void nextVectorsBlock() {
      originalStrategy.nextVectorsBlock();
    }
  }

  /**
   * A strategy for kNN search on HNSW that early exits when nearest neighbor collection rate
   * saturates.
   *
   * @lucene.experimental
   */
  public static class Patience extends Hnsw {
    private final HnswQueueSaturationCollector collector;

    public Patience(HnswQueueSaturationCollector collector, int filteredSearchThreshold) {
      super(filteredSearchThreshold);
      this.collector = collector;
    }

    @Override
    public boolean equals(Object obj) {
      return super.equals(obj) && Objects.equals(collector, ((Patience) obj).collector);
    }

    @Override
    public int hashCode() {
      return Objects.hash(super.filteredSearchThreshold, collector);
    }

    @Override
    public void nextVectorsBlock() {
      collector.nextCandidate();
    }
  }
}
