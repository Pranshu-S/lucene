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

import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.knn.KnnSearchStrategy;
import org.apache.lucene.tests.util.LuceneTestCase;
import org.apache.lucene.util.VectorUtil;

public class TestAdaptiveBeamBound extends LuceneTestCase {

  public void testNotAdaptive() {
    assertNull(
        AdaptiveBeamBound.create(KnnSearchStrategy.Hnsw.DEFAULT, VectorSimilarityFunction.COSINE));
    assertNull(AdaptiveBeamBound.create(new KnnSearchStrategy.AdaptiveBeam(1f), null));
    AdaptiveBeamBound bound =
        AdaptiveBeamBound.create(
            new KnnSearchStrategy.AdaptiveBeam(1f, 500, 60), VectorSimilarityFunction.COSINE);
    assertNotNull(bound);
    assertEquals(500, bound.maxVisits);
    assertEquals(
        Integer.MAX_VALUE,
        AdaptiveBeamBound.create(
                new KnnSearchStrategy.AdaptiveBeam(1f), VectorSimilarityFunction.COSINE)
            .maxVisits);
  }

  public void testInvalidMaxAdaptiveVisits() {
    for (int max : new int[] {0, -1, Integer.MIN_VALUE}) {
      expectThrows(
          IllegalArgumentException.class, () -> new KnnSearchStrategy.AdaptiveBeam(1f, max, 60));
    }
  }

  public void testInvalidGamma() {
    for (float gamma : new float[] {-0.1f, Float.NaN, Float.POSITIVE_INFINITY}) {
      expectThrows(IllegalArgumentException.class, () -> new KnnSearchStrategy.AdaptiveBeam(gamma));
      expectThrows(
          IllegalArgumentException.class,
          () -> AdaptiveBeamBound.create(gamma, VectorSimilarityFunction.EUCLIDEAN));
    }
  }

  public void testStrategyEquality() {
    KnnSearchStrategy.AdaptiveBeam a = new KnnSearchStrategy.AdaptiveBeam(0.5f);
    assertEquals(a, new KnnSearchStrategy.AdaptiveBeam(0.5f, 60));
    assertEquals(a.hashCode(), new KnnSearchStrategy.AdaptiveBeam(0.5f).hashCode());
    assertNotEquals(a, new KnnSearchStrategy.AdaptiveBeam(0.25f));
    assertNotEquals(a, new KnnSearchStrategy.AdaptiveBeam(0.5f, 10));
    assertNotEquals(a, new KnnSearchStrategy.AdaptiveBeam(0.5f, 1000, 60));
    assertEquals(
        new KnnSearchStrategy.AdaptiveBeam(0.5f, 1000, 60),
        new KnnSearchStrategy.AdaptiveBeam(0.5f, 1000, 60));
    assertEquals(a, new KnnSearchStrategy.AdaptiveBeam(0.5f, Integer.MAX_VALUE, 60));
    assertNotEquals(a, KnnSearchStrategy.Hnsw.DEFAULT);
    assertNotEquals(KnnSearchStrategy.Hnsw.DEFAULT, a);
  }

  public void testNoResultsYet() {
    for (VectorSimilarityFunction sim : VectorSimilarityFunction.values()) {
      AdaptiveBeamBound bound = AdaptiveBeamBound.create(random().nextFloat(), sim);
      assertEquals(Float.NEGATIVE_INFINITY, bound.minScore(Float.NEGATIVE_INFINITY), 0f);
    }
  }

  public void testZeroGammaIsIdentity() {
    for (VectorSimilarityFunction sim : VectorSimilarityFunction.values()) {
      AdaptiveBeamBound bound = AdaptiveBeamBound.create(0f, sim);
      for (int i = 0; i < 100; i++) {
        float score = random().nextFloat();
        assertEquals(score, bound.minScore(score), 0f);
      }
    }
  }

  public void testBoundNeverAboveKthScore() {
    for (VectorSimilarityFunction sim : VectorSimilarityFunction.values()) {
      AdaptiveBeamBound bound = AdaptiveBeamBound.create(random().nextFloat() * 3, sim);
      for (int i = 0; i < 1000; i++) {
        float score = random().nextFloat() * 2;
        assertTrue(bound.minScore(score) <= score);
      }
    }
  }

  /** The bound must be the score of a vector at exactly (1 + gamma) times the k-th distance. */
  public void testEuclidean() {
    float gamma = random().nextFloat() * 2;
    AdaptiveBeamBound bound = AdaptiveBeamBound.create(gamma, VectorSimilarityFunction.EUCLIDEAN);
    for (int i = 0; i < 100; i++) {
      float dist = random().nextFloat() * 10;
      float kthScore = 1 / (1 + dist * dist);
      float scaled = (1 + gamma) * dist;
      float expected = 1 / (1 + scaled * scaled);
      assertEquals(expected, bound.minScore(kthScore), 1e-5f);
    }
  }

  public void testUnitVectors() {
    float gamma = random().nextFloat() * 2;
    int dim = 2 + random().nextInt(16);
    for (VectorSimilarityFunction sim :
        new VectorSimilarityFunction[] {
          VectorSimilarityFunction.DOT_PRODUCT, VectorSimilarityFunction.COSINE
        }) {
      AdaptiveBeamBound bound = AdaptiveBeamBound.create(gamma, sim);
      for (int i = 0; i < 100; i++) {
        float[] q = randomUnitVector(dim);
        float[] x = randomUnitVector(dim);
        float kthScore = sim.compare(q, x);
        float dist = (float) Math.sqrt(VectorUtil.squareDistance(q, x));
        float scaled = (1 + gamma) * dist;
        // score of a unit vector at euclidean distance `scaled` from q
        float expected = scaled >= 2 ? Float.NEGATIVE_INFINITY : 1 - scaled * scaled / 4;
        float actual = bound.minScore(kthScore);
        if (expected == Float.NEGATIVE_INFINITY) {
          assertTrue(actual <= 1e-4f);
        } else {
          assertEquals(expected, actual, 1e-4f);
        }
      }
    }
  }

  public void testMaximumInnerProduct() {
    AdaptiveBeamBound bound =
        AdaptiveBeamBound.create(1f, VectorSimilarityFunction.MAXIMUM_INNER_PRODUCT);
    assertEquals(2f, bound.minScore(4f), 0f);
    assertEquals(0.25f, bound.minScore(0.5f), 0f);
  }

  private float[] randomUnitVector(int dim) {
    float[] v = new float[dim];
    for (int i = 0; i < dim; i++) {
      v[i] = random().nextFloat() * 2 - 1;
    }
    if (VectorUtil.dotProduct(v, v) == 0) {
      v[0] = 1;
    }
    return VectorUtil.l2normalize(v);
  }
}
