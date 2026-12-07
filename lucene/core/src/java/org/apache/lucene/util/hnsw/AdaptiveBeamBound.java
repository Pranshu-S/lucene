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
package org.apache.lucene.util.hnsw;

import java.util.Objects;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.knn.KnnSearchStrategy;

/**
 * The termination radius of Adaptive Beam Search, expressed in score space. See {@link
 * org.apache.lucene.search.knn.KnnSearchStrategy.AdaptiveBeam}.
 *
 * <p>Given the score {@code s_k} of the k-th best node found so far, {@link #minScore(float)}
 * returns the score of a node at distance exactly {@code (1 + gamma) * d_k}, where {@code d_k} is
 * the distance that corresponds to {@code s_k}. A candidate is only worth expanding (or enqueuing)
 * if its score is strictly greater than this bound.
 */
abstract sealed class AdaptiveBeamBound {

  /** {@code (1 + gamma)^2}: the bound is applied to squared distances where possible. */
  final float sqFactor;

  /** {@code 1 + gamma} */
  final float factor;

  /**
   * Once a graph search has visited this many nodes it drops the adaptive radius, see {@link
   * org.apache.lucene.search.knn.KnnSearchStrategy.AdaptiveBeam#maxAdaptiveVisits()}.
   */
  final long maxVisits;

  private AdaptiveBeamBound(float gamma, int maxVisits) {
    if (Float.isFinite(gamma) == false || gamma < 0) {
      throw new IllegalArgumentException("gamma must be finite and >= 0, got " + gamma);
    }
    if (maxVisits <= 0) {
      throw new IllegalArgumentException("maxVisits must be > 0, got " + maxVisits);
    }
    this.factor = 1 + gamma;
    this.sqFactor = factor * factor;
    this.maxVisits = maxVisits;
  }

  /**
   * Returns the bound for the given strategy, or {@code null} if the strategy does not request
   * adaptive termination or the similarity function is not known.
   */
  static AdaptiveBeamBound create(
      KnnSearchStrategy.Hnsw strategy, VectorSimilarityFunction similarityFunction) {
    if (strategy instanceof KnnSearchStrategy.AdaptiveBeam adaptive && similarityFunction != null) {
      return create(adaptive.gamma(), adaptive.maxAdaptiveVisits(), similarityFunction);
    }
    return null;
  }

  static AdaptiveBeamBound create(float gamma, VectorSimilarityFunction similarityFunction) {
    return create(gamma, Integer.MAX_VALUE, similarityFunction);
  }

  static AdaptiveBeamBound create(
      float gamma, int maxVisits, VectorSimilarityFunction similarityFunction) {
    return switch (Objects.requireNonNull(similarityFunction)) {
      case EUCLIDEAN -> new Euclidean(gamma, maxVisits);
      case DOT_PRODUCT, COSINE -> new UnitSphere(gamma, maxVisits);
      case MAXIMUM_INNER_PRODUCT -> new InverseScore(gamma, maxVisits);
    };
  }

  /**
   * Returns the minimum score a node must exceed to be within the termination radius, given the
   * score of the k-th best node collected so far. Returns {@link Float#NEGATIVE_INFINITY} when
   * fewer than k nodes have been collected (i.e. {@code kthScore} is negative infinity).
   */
  final float minScore(float kthScore) {
    if (kthScore == Float.NEGATIVE_INFINITY) {
      return Float.NEGATIVE_INFINITY;
    }
    if (factor == 1f) {
      // gamma == 0: conventional greedy termination, avoid any rounding error
      return kthScore;
    }
    // never let rounding push the radius inside the k-th best node
    return Math.min(bound(kthScore), kthScore);
  }

  abstract float bound(float kthScore);

  /** Score is {@code 1 / (1 + d^2)}, so {@code d^2 = 1 / s - 1}. */
  static final class Euclidean extends AdaptiveBeamBound {
    Euclidean(float gamma, int maxVisits) {
      super(gamma, maxVisits);
    }

    @Override
    float bound(float kthScore) {
      if (kthScore <= 0) {
        // infinitely far k-th neighbor: nothing can be pruned
        return Float.NEGATIVE_INFINITY;
      }
      double sqDist = Math.max(0d, 1d / kthScore - 1d);
      return (float) (1d / (1d + sqFactor * sqDist));
    }
  }

  /**
   * Score is {@code (1 + cos) / 2}; for unit vectors {@code d^2 = 2 - 2 cos = 4 (1 - s)}, so the
   * scaled bound is {@code 1 - (1 + gamma)^2 (1 - s)}. This does not hold for byte vectors with
   * {@code DOT_PRODUCT}, whose scores depend on their (non-unit) norm; readers must not request the
   * bound for them.
   */
  static final class UnitSphere extends AdaptiveBeamBound {
    UnitSphere(float gamma, int maxVisits) {
      super(gamma, maxVisits);
    }

    @Override
    float bound(float kthScore) {
      double scaled = 1d - sqFactor * Math.max(0d, 1d - kthScore);
      // The farthest two unit vectors can be is d = 2, i.e. a score of 0. Once the radius exceeds
      // that the whole sphere is inside it.
      return scaled <= 0 ? Float.NEGATIVE_INFINITY : (float) scaled;
    }
  }

  /**
   * Maximum inner product has no metric. Scores are positive and decrease with distance, so {@code
   * 1 / s} is used as a distance proxy, giving a bound of {@code s / (1 + gamma)}.
   */
  static final class InverseScore extends AdaptiveBeamBound {
    InverseScore(float gamma, int maxVisits) {
      super(gamma, maxVisits);
    }

    @Override
    float bound(float kthScore) {
      if (kthScore <= 0) {
        return Float.NEGATIVE_INFINITY;
      }
      return kthScore / factor;
    }
  }
}
