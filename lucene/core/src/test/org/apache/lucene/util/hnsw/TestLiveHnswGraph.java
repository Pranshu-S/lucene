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
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.apache.lucene.tests.util.LuceneTestCase;

public class TestLiveHnswGraph extends LuceneTestCase {

  /** 0 - 1 - 2 - 3, plus 1 - 4 and 2 - 4; node 2 is deleted. */
  private static OnHeapHnswGraph graph() {
    OnHeapHnswGraph graph = new OnHeapHnswGraph(2, 5);
    for (int node = 0; node < 5; node++) {
      graph.addNode(0, node);
    }
    link(graph, 0, 1);
    link(graph, 1, 2);
    link(graph, 2, 3);
    link(graph, 1, 4);
    link(graph, 2, 4);
    return graph;
  }

  private static void link(OnHeapHnswGraph graph, int a, int b) {
    graph.getNeighbors(0, a).addOutOfOrder(b, Float.NaN);
    graph.getNeighbors(0, b).addOutOfOrder(a, Float.NaN);
  }

  private static Set<Integer> neighbors(HnswGraph graph, int node) throws IOException {
    graph.seek(0, node);
    List<Integer> neighbors = new ArrayList<>();
    for (int n = graph.nextNeighbor(); n != NO_MORE_DOCS; n = graph.nextNeighbor()) {
      neighbors.add(n);
    }
    Set<Integer> unique = new HashSet<>(neighbors);
    assertEquals("duplicate neighbors " + neighbors, neighbors.size(), unique.size());
    assertEquals(neighbors.size(), graph.neighborCount());
    return unique;
  }

  public void testWrapWithoutDeletionsReturnsGraph() {
    OnHeapHnswGraph graph = graph();
    assertSame(graph, LiveHnswGraph.wrap(graph, new int[] {0, 1, 2, 3, 4}));
    assertSame(graph, LiveHnswGraph.unwrap(graph));
  }

  public void testDeletedNeighborIsReplacedByItsLiveNeighbors() throws IOException {
    OnHeapHnswGraph graph = graph();
    HnswGraph live = LiveHnswGraph.wrap(graph, new int[] {0, 1, -1, 2, 3});
    assertNotSame(graph, live);
    assertSame(graph, LiveHnswGraph.unwrap(live));
    // 1 lost 2, which is replaced by 3; 4, which 2 also links to, is not repeated
    assertEquals(Set.of(0, 4, 3), neighbors(live, 1));
    // 3's only neighbor was 2
    assertEquals(Set.of(1, 4), neighbors(live, 3));
    assertEquals(Set.of(1), neighbors(live, 0));
    // a deleted node has no neighbors
    assertEquals(Set.of(), neighbors(live, 2));
  }

  public void testNeighborsAreCapped() throws IOException {
    // node 0 links to two deleted hubs whose live neighbors would overflow a level-0 neighbor list
    int maxConn = 16;
    int numNodes = 3 + 4 * maxConn;
    OnHeapHnswGraph graph = new OnHeapHnswGraph(maxConn, numNodes);
    for (int node = 0; node < numNodes; node++) {
      graph.addNode(0, node);
    }
    int[] ordMap = new int[numNodes];
    for (int node = 0; node < numNodes; node++) {
      ordMap[node] = node;
    }
    int hub1 = 1, hub2 = 2;
    ordMap[hub1] = ordMap[hub2] = -1;
    graph.getNeighbors(0, 0).addOutOfOrder(hub1, Float.NaN);
    graph.getNeighbors(0, 0).addOutOfOrder(hub2, Float.NaN);
    for (int node = 3; node < numNodes; node++) {
      graph.getNeighbors(0, node < 3 + 2 * maxConn ? hub1 : hub2).addOutOfOrder(node, Float.NaN);
    }
    Set<Integer> neighbors = neighbors(LiveHnswGraph.wrap(graph, ordMap), 0);
    assertEquals(2 * maxConn, neighbors.size());
    assertFalse(neighbors.contains(hub1));
    assertFalse(neighbors.contains(hub2));
  }
}
