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
import org.apache.lucene.util.ArrayUtil;

/**
 * A view of a graph without the nodes that are deleted in the merged segment, so that a graph with
 * deletions can be joined into a merged graph. Its ordinals are those of the graph. A deleted node
 * has no neighbors, and is no node's neighbor: a live node's deleted neighbor is replaced by the
 * live neighbors of that neighbor, which keeps the live nodes around a deleted one connected.
 *
 * <p>Only level 0 is supported, which is all that joining a graph needs.
 */
final class LiveHnswGraph extends HnswGraph {

  private final HnswGraph in;
  private final int[] ordMap;
  private final int maxNeighbors;
  private int[] neighbors;
  private int[] deleted;
  private int size;
  private int upto;

  /**
   * Returns the graph as is if none of its nodes is deleted, or a view of it without its deleted
   * nodes otherwise.
   *
   * @param ordMap maps ordinals of the graph to ordinals of the merged graph, -1 for deleted nodes
   */
  static HnswGraph wrap(HnswGraph graph, int[] ordMap) {
    for (int node : ordMap) {
      if (node == -1) {
        return new LiveHnswGraph(graph, ordMap);
      }
    }
    return graph;
  }

  /** Returns the graph that a view returned by {@link #wrap} wraps. */
  static HnswGraph unwrap(HnswGraph graph) {
    return graph instanceof LiveHnswGraph live ? live.in : graph;
  }

  private LiveHnswGraph(HnswGraph in, int[] ordMap) {
    this.in = in;
    this.ordMap = ordMap;
    // as many neighbors as a level-0 node can have
    this.maxNeighbors = 2 * in.maxConn();
    this.neighbors = new int[maxNeighbors];
    this.deleted = new int[maxNeighbors];
  }

  @Override
  public void seek(int level, int target) throws IOException {
    if (level != 0) {
      throw new UnsupportedOperationException("only level 0 is supported");
    }
    size = 0;
    upto = -1;
    if (ordMap[target] == -1) {
      return;
    }
    in.seek(0, target);
    int numDeleted = 0;
    for (int nbr = in.nextNeighbor(); nbr != NO_MORE_DOCS; nbr = in.nextNeighbor()) {
      if (ordMap[nbr] != -1) {
        add(nbr);
      } else {
        deleted = ArrayUtil.grow(deleted, numDeleted + 1);
        deleted[numDeleted++] = nbr;
      }
    }
    // replace each deleted neighbor by its live neighbors, while there is room
    for (int d = 0; d < numDeleted && size < maxNeighbors; d++) {
      in.seek(0, deleted[d]);
      for (int nbr = in.nextNeighbor();
          nbr != NO_MORE_DOCS && size < maxNeighbors;
          nbr = in.nextNeighbor()) {
        if (nbr != target && ordMap[nbr] != -1 && contains(nbr) == false) {
          add(nbr);
        }
      }
    }
  }

  private void add(int node) {
    if (size == neighbors.length) {
      neighbors = ArrayUtil.grow(neighbors, size + 1);
    }
    neighbors[size++] = node;
  }

  private boolean contains(int node) {
    for (int i = 0; i < size; i++) {
      if (neighbors[i] == node) {
        return true;
      }
    }
    return false;
  }

  @Override
  public int nextNeighbor() {
    if (++upto < size) {
      return neighbors[upto];
    }
    return NO_MORE_DOCS;
  }

  @Override
  public int neighborCount() {
    return size;
  }

  @Override
  public int size() {
    return in.size();
  }

  @Override
  public int maxNodeId() {
    return in.maxNodeId();
  }

  @Override
  public int numLevels() throws IOException {
    return in.numLevels();
  }

  @Override
  public int maxConn() {
    return in.maxConn();
  }

  @Override
  public int entryNode() throws IOException {
    return in.entryNode();
  }

  @Override
  public NodesIterator getNodesOnLevel(int level) throws IOException {
    return in.getNodesOnLevel(level);
  }
}
