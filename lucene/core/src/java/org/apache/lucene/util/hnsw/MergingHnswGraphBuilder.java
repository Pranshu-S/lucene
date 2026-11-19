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

import static org.apache.lucene.search.DocIdSetIterator.NO_MORE_DOCS;

import java.io.IOException;
import java.util.Arrays;
import java.util.Locale;
import org.apache.lucene.internal.hppc.IntHashSet;
import org.apache.lucene.util.BitSet;
import org.apache.lucene.util.IORunnable;

/**
 * A graph builder that is used during segments' merging.
 *
 * <p>This builder uses a smart algorithm to merge multiple graphs into a single graph. The
 * algorithm is based on the idea that if we know where we want to insert a node, we have a good
 * idea of where we want to insert its neighbors.
 *
 * <p>The algorithm is based on the following steps:
 *
 * <ul>
 *   <li>Get all graphs with few enough deletions, the largest one first.
 *   <li>Copy the largest graph to the new graph (gL), repairing it if it has deletions.
 *   <li>For each remaining small graph (gS), without its deleted nodes (see {@link LiveHnswGraph}):
 *       <ul>
 *         <li>Find the nodes that best cover gS: join set `j`. These nodes will be inserted into gL
 *             as usual: by searching gL to find the best candidates `w` to which connect the nodes.
 *         <li>For each remaining node in gS:
 *             <ul>
 *               <li>We provide eps to search level 0 of gL: the node's neighbors in gS that are
 *                   already in gL, which include its neighbors from the join set. The search
 *                   expands the best of them first, so their own neighbors in gL need not all be
 *                   scored up front. We also limit beamWidth (efConstruction to M*3), and skip the
 *                   search of the upper levels when the node is only added to level 0.
 *             </ul>
 *       </ul>
 * </ul>
 *
 * <p>The join set `j` only needs every other node of gS to have two of its neighbors in it, so it
 * is small. The rest of the nodes in gS are inserted with lighter searches in gL.
 *
 * @lucene.experimental
 */
public final class MergingHnswGraphBuilder extends HnswGraphBuilder {
  private final HnswGraph[] graphs;
  private final int[][] ordMaps;
  private final BitSet initializedNodes;

  private MergingHnswGraphBuilder(
      RandomVectorScorerSupplier scorerSupplier,
      int beamWidth,
      long seed,
      OnHeapHnswGraph initializedGraph,
      HnswGraph[] graphs,
      int[][] ordMaps,
      BitSet initializedNodes)
      throws IOException {
    super(scorerSupplier, beamWidth, seed, initializedGraph);
    this.graphs = graphs;
    this.ordMaps = ordMaps;
    this.initializedNodes = initializedNodes;
  }

  /**
   * Create a new HnswGraphBuilder that is initialized with the provided HnswGraph.
   *
   * @param scorerSupplier the scorer to use for vectors
   * @param beamWidth the number of nodes to explore in the search
   * @param seed the seed for the random number generator
   * @param graphs the graphs to merge
   * @param ordMaps the ordinal maps for the graphs
   * @param totalNumberOfVectors the total number of vectors in the new graph, this should include
   *     all vectors expected to be added to the graph in the future
   * @param initializedNodes the nodes will be initialized through the merging, if null, all nodes
   *     should be already initialized after {@link #updateGraph(HnswGraph, int[])} being called
   * @param abortCheck optional check invoked during the graph-join initialization/repair of the
   *     base graph; may throw {@link org.apache.lucene.index.MergePolicy.MergeAbortedException} to
   *     abort a cancelled merge promptly rather than only during subsequent node insertion, or null
   * @return a new HnswGraphBuilder that is initialized with the provided HnswGraph
   * @throws IOException when reading the graph fails
   */
  public static MergingHnswGraphBuilder fromGraphs(
      RandomVectorScorerSupplier scorerSupplier,
      int beamWidth,
      long seed,
      HnswGraph[] graphs,
      int[][] ordMaps,
      int totalNumberOfVectors,
      BitSet initializedNodes,
      IORunnable abortCheck)
      throws IOException {
    OnHeapHnswGraph graph =
        InitializedHnswGraphBuilder.initGraph(
            graphs[0], ordMaps[0], totalNumberOfVectors, beamWidth, scorerSupplier, abortCheck);
    return new MergingHnswGraphBuilder(
        scorerSupplier, beamWidth, seed, graph, graphs, ordMaps, initializedNodes);
  }

  /**
   * Same as {@link #fromGraphs(RandomVectorScorerSupplier, int, long, HnswGraph[], int[][], int,
   * BitSet, IORunnable)} but without an abort check.
   *
   * <p>This parameter-less overload is kept deliberately so the abort-check change stays purely
   * additive: existing call sites keep compiling unchanged, which keeps the backport to 10.5
   * minimal. New callers should prefer the {@code abortCheck} overload so a cancelled merge can be
   * aborted during the graph-join initialization/repair phase.
   */
  public static MergingHnswGraphBuilder fromGraphs(
      RandomVectorScorerSupplier scorerSupplier,
      int beamWidth,
      long seed,
      HnswGraph[] graphs,
      int[][] ordMaps,
      int totalNumberOfVectors,
      BitSet initializedNodes)
      throws IOException {
    return fromGraphs(
        scorerSupplier,
        beamWidth,
        seed,
        graphs,
        ordMaps,
        totalNumberOfVectors,
        initializedNodes,
        null);
  }

  @Override
  public OnHeapHnswGraph build(int maxOrd) throws IOException {
    if (frozen) {
      throw new IllegalStateException("This HnswGraphBuilder is frozen and cannot be updated");
    }
    long startTimeNs = System.nanoTime();
    if (infoStream.isEnabled(HNSW_COMPONENT)) {
      String graphSizes = "";
      for (HnswGraph g : graphs) {
        graphSizes += g.size() + " ";
      }
      infoStream.message(
          HNSW_COMPONENT,
          "build graph from merging "
              + graphs.length
              + " graphs of "
              + maxOrd
              + " vectors, graph sizes:"
              + graphSizes);
    }
    for (int i = 1; i < graphs.length; i++) {
      updateGraph(graphs[i], ordMaps[i]);
    }

    if (initializedNodes != null && maxOrd > 0) {
      for (int node = initializedNodes.nextClearBit(0, maxOrd);
          node != NO_MORE_DOCS;
          node =
              (node + 1 < maxOrd)
                  ? initializedNodes.nextClearBit(node + 1, maxOrd)
                  : NO_MORE_DOCS) {
        addGraphNode(node);
      }
    }

    if (infoStream.isEnabled(HNSW_COMPONENT)) {
      double elapsedMs = (System.nanoTime() - startTimeNs) / 1_000_000.0;
      infoStream.message(
          HNSW_COMPONENT,
          String.format(
              Locale.ROOT,
              "merge completed: %d vectors from merging %d graphs in %.2f ms",
              maxOrd,
              graphs.length,
              elapsedMs));
    }
    return getCompletedGraph();
  }

  /** Merge the smaller graph into the current larger graph. */
  private void updateGraph(HnswGraph graph, int[] ordMapS) throws IOException {
    // without its deleted nodes, if it has some
    HnswGraph gS = LiveHnswGraph.wrap(graph, ordMapS);
    int size = gS.size();
    IntHashSet j = UpdateGraphsUtils.computeJoinSet(gS);

    // add nodes in the join set directly to the graph
    // sort for stability
    int[] nodes = j.toArray();
    Arrays.sort(nodes);
    for (int node : nodes) {
      if (ordMapS[node] == -1) {
        continue; // deleted
      }
      addGraphNode(ordMapS[node]);
    }

    // for each node outside of j set:
    // search level 0 of gL from the node's neighbours in gS that are already in gL
    IntHashSet eps = new IntHashSet();
    for (int u = 0; u < size; u++) {
      if (j.contains(u) || ordMapS[u] == -1) {
        continue;
      }
      eps.clear();
      gS.seek(0, u);
      for (int v = gS.nextNeighbor(); v != NO_MORE_DOCS; v = gS.nextNeighbor()) {
        // u's neighbour v is already in gL if it is in the join set, or if it was added before u
        if (v < u || j.contains(v)) {
          eps.add(ordMapS[v]);
        }
      }
      addGraphNode(ordMapS[u], eps);
    }
  }
}
