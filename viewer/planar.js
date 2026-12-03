// Planarity testing and planar straight-line layout.
//
// - Planarity test: the left-right (LR) planarity algorithm (Brandes, "The
//   Left-Right Planarity Test"), following the structure of NetworkX's
//   implementation. Produces a combinatorial embedding (rotation system).
// - Layout: connect + biconnect the embedding, triangulate every face except
//   the largest one, pin the largest face round a rounded square, and place
//   every other node at the weighted average of its neighbours (Tutte /
//   barycentric embedding), with the added edges pulling only weakly so the
//   real faces come out close to convex. With a convex outer face this gives
//   a drawing with no edge crossings. A spring pass then evens out the
//   spacing, refusing moves that cross edges, crowd nodes or dent a face.
//
// Exposes `Planar` as a global in the browser and via module.exports in Node.

(function (global) {
  'use strict';

  /**
   * A node id. Any value usable as a Map key (numbers in the viewer).
   * @typedef {number | string} Vertex
   */

  /**
   * An undirected edge as a pair of node ids.
   * @typedef {[Vertex, Vertex]} EdgePair
   */

  /**
   * A position in layout space; layouts fit inside [-1, 1] × [-1, 1].
   * @typedef {Object} LayoutPoint
   * @property {number} x
   * @property {number} y
   */

  // ---------- Embedding ----------

  /**
   * A combinatorial planar embedding: for every node, its neighbours in
   * clockwise order, stored as a doubly linked cycle.
   */
  class Embedding {
    constructor() {
      /** node -> (neighbour -> its clockwise / counter-clockwise siblings) @type {Map<Vertex, Map<Vertex, {cw: Vertex, ccw: Vertex}>>} */
      this.adj = new Map();
      /** node -> a starting neighbour for iteration. @type {Map<Vertex, Vertex>} */
      this.first = new Map();
    }

    /** @param {Vertex} v */
    addNode(v) {
      if (!this.adj.has(v)) this.adj.set(v, new Map());
    }

    /** @param {Vertex} u @param {Vertex} v @returns {boolean} */
    hasEdge(u, v) {
      return this.adj.get(u).has(v);
    }

    /**
     * Adds half-edge start→end, placed clockwise right after `ref` around
     * `start`. `ref` must be null exactly when `start` has no neighbours yet.
     * @param {Vertex} start @param {Vertex} end @param {Vertex | null} ref
     */
    addHalfEdgeCw(start, end, ref) {
      const around = this.adj.get(start);
      if (ref === null || ref === undefined) {
        around.set(end, { cw: end, ccw: end });
        this.first.set(start, end);
        return;
      }
      const refLinks = around.get(ref);
      const cwRef = refLinks.cw;
      refLinks.cw = end;
      around.set(end, { cw: cwRef, ccw: ref });
      around.get(cwRef).ccw = end;
    }

    /**
     * Adds half-edge start→end, placed counter-clockwise right before `ref`.
     * @param {Vertex} start @param {Vertex} end @param {Vertex | null} ref
     */
    addHalfEdgeCcw(start, end, ref) {
      if (ref === null || ref === undefined) {
        this.addHalfEdgeCw(start, end, null);
        return;
      }
      const ccwRef = this.adj.get(start).get(ref).ccw;
      this.addHalfEdgeCw(start, end, ccwRef);
      if (ref === this.first.get(start)) this.first.set(start, end);
    }

    /**
     * Adds half-edge start→end as the first neighbour of `start`.
     * @param {Vertex} start @param {Vertex} end
     */
    addHalfEdgeFirst(start, end) {
      const ref = this.first.has(start) ? this.first.get(start) : null;
      this.addHalfEdgeCcw(start, end, ref);
    }

    /**
     * The half-edge that follows v→w along the face on its side.
     * @param {Vertex} v @param {Vertex} w
     * @returns {[Vertex, Vertex]}
     */
    nextFaceHalfEdge(v, w) {
      return [w, this.adj.get(w).get(v).ccw];
    }

    /** @param {Vertex} v @returns {Vertex[]} neighbours in clockwise order */
    neighborsCw(v) {
      const out = [];
      if (!this.first.has(v)) return out;
      const around = this.adj.get(v);
      const start = this.first.get(v);
      let x = start;
      do {
        out.push(x);
        x = around.get(x).cw;
      } while (x !== start);
      return out;
    }

    /** @returns {Vertex[][]} every face as its cycle of nodes */
    faces() {
      /** @type {Map<Vertex, Set<Vertex>>} */
      const seen = new Map();
      const mark = (a, b) => {
        if (!seen.has(a)) seen.set(a, new Set());
        seen.get(a).add(b);
      };
      const isSeen = (a, b) => seen.has(a) && seen.get(a).has(b);
      const faces = [];
      for (const v of this.adj.keys()) {
        for (const w of this.neighborsCw(v)) {
          if (isSeen(v, w)) continue;
          const face = [];
          let a = v, b = w;
          while (!isSeen(a, b)) {
            mark(a, b);
            face.push(a);
            [a, b] = this.nextFaceHalfEdge(a, b);
          }
          faces.push(face);
        }
      }
      return faces;
    }
  }

  /** A set of ordered node pairs. */
  class PairSet {
    constructor() { /** @type {Map<Vertex, Set<Vertex>>} */ this.map = new Map(); }
    /** @param {Vertex} a @param {Vertex} b */
    add(a, b) {
      if (!this.map.has(a)) this.map.set(a, new Set());
      this.map.get(a).add(b);
    }
    /** @param {Vertex} a @param {Vertex} b @returns {boolean} */
    has(a, b) { return this.map.has(a) && this.map.get(a).has(b); }
  }

  // ---------- LR planarity test ----------

  /**
   * Builds a planar embedding of the graph, or returns null if it isn't planar.
   * Self-loops, duplicate edges and edges to unknown nodes are ignored.
   * @param {Vertex[]} nodeIds
   * @param {EdgePair[]} edgeList
   * @returns {Embedding | null}
   */
  function planarEmbedding(nodeIds, edgeList) {
    /** @type {Map<Vertex, Set<Vertex>>} */
    const adj = new Map(nodeIds.map(v => [v, new Set()]));
    let m = 0;
    for (const [a, b] of edgeList) {
      if (a === b || !adj.has(a) || !adj.has(b) || adj.get(a).has(b)) continue;
      adj.get(a).add(b);
      adj.get(b).add(a);
      m++;
    }
    const n = nodeIds.length;
    if (n > 2 && m > 3 * n - 6) return null; // too many edges to be planar

    // Directed edges are interned arrays [from, to] so they can be compared by identity.
    /** @type {Map<Vertex, Map<Vertex, EdgePair>>} */
    const edgeCache = new Map();
    /** @param {Vertex} v @param {Vertex} w @returns {EdgePair} */
    const E = (v, w) => {
      let row = edgeCache.get(v);
      if (!row) edgeCache.set(v, row = new Map());
      let e = row.get(w);
      if (!e) row.set(w, e = [v, w]);
      return e;
    };

    /** @type {Map<Vertex, number>} */ const height = new Map();
    /** @type {Map<EdgePair, number>} */ const lowpt = new Map();
    /** @type {Map<EdgePair, number>} */ const lowpt2 = new Map();
    /** @type {Map<EdgePair, number>} */ const nestingDepth = new Map();
    /** @type {Map<Vertex, EdgePair>} */ const parentEdge = new Map();
    /** DFS-oriented out-neighbours. @type {Map<Vertex, Vertex[]>} */
    const out = new Map(nodeIds.map(v => [v, []]));
    /** @type {Set<EdgePair>} */ const oriented = new Set();
    /** @type {Vertex[]} */ const roots = [];
    /** @type {Map<EdgePair | null, EdgePair | null>} */ const ref = new Map();
    /** @type {Map<EdgePair, number>} */ const side = new Map();
    /** @type {ConflictPair[]} */ const S = [];
    /** @type {Map<EdgePair, ConflictPair | null>} */ const stackBottom = new Map();
    /** @type {Map<EdgePair | null, EdgePair>} */ const lowptEdge = new Map();
    /** @type {Map<Vertex, Vertex>} */ const leftRef = new Map();
    /** @type {Map<Vertex, Vertex>} */ const rightRef = new Map();
    /** @type {Map<Vertex, Vertex[]>} */ const ordered = new Map();

    const parentOf = v => parentEdge.has(v) ? parentEdge.get(v) : null;
    const refOf = e => ref.get(e) ?? null;
    const sideOf = e => side.has(e) ? side.get(e) : 1;
    const top = () => S.length ? S[S.length - 1] : null;

    /** An interval of return edges on one side. */
    class Interval {
      /** @param {EdgePair | null} [low] @param {EdgePair | null} [high] */
      constructor(low = null, high = null) { this.low = low; this.high = high; }
      empty() { return this.low === null && this.high === null; }
      copy() { return new Interval(this.low, this.high); }
      /** @param {EdgePair} b */
      conflicting(b) { return !this.empty() && lowpt.get(this.high) > lowpt.get(b); }
    }

    /** A pair of intervals that must lie on opposite sides. */
    class ConflictPair {
      constructor(left = new Interval(), right = new Interval()) { this.left = left; this.right = right; }
      swap() { [this.left, this.right] = [this.right, this.left]; }
      lowest() {
        if (this.left.empty()) return lowpt.get(this.right.low);
        if (this.right.empty()) return lowpt.get(this.left.low);
        return Math.min(lowpt.get(this.left.low), lowpt.get(this.right.low));
      }
    }

    /** Phase 1: DFS orientation, lowpoints and nesting depths. @param {Vertex} v */
    function orient(v) {
      const e = parentOf(v);
      for (const w of adj.get(v)) {
        if (oriented.has(E(v, w)) || oriented.has(E(w, v))) continue;
        const vw = E(v, w);
        oriented.add(vw);
        out.get(v).push(w);
        lowpt.set(vw, height.get(v));
        lowpt2.set(vw, height.get(v));
        if (!height.has(w)) { // tree edge
          parentEdge.set(w, vw);
          height.set(w, height.get(v) + 1);
          orient(w);
        } else { // back edge
          lowpt.set(vw, height.get(w));
        }
        nestingDepth.set(vw, 2 * lowpt.get(vw) + (lowpt2.get(vw) < height.get(v) ? 1 : 0));
        if (e !== null) {
          const lv = lowpt.get(vw), le = lowpt.get(e);
          if (lv < le) {
            lowpt2.set(e, Math.min(le, lowpt2.get(vw)));
            lowpt.set(e, lv);
          } else if (lv > le) {
            lowpt2.set(e, Math.min(lowpt2.get(e), lv));
          } else {
            lowpt2.set(e, Math.min(lowpt2.get(e), lowpt2.get(vw)));
          }
        }
      }
    }

    /** Phase 2: test for conflicts. @param {Vertex} v @returns {boolean} */
    function test(v) {
      const e = parentOf(v);
      const adjs = ordered.get(v);
      for (const w of adjs) {
        const ei = E(v, w);
        stackBottom.set(ei, top());
        if (ei === parentOf(w)) {
          if (!test(w)) return false;
        } else {
          lowptEdge.set(ei, ei);
          S.push(new ConflictPair(new Interval(), new Interval(ei, ei)));
        }
        if (lowpt.get(ei) < height.get(v)) { // ei has a return edge
          if (w === adjs[0]) lowptEdge.set(e, lowptEdge.get(ei));
          else if (!addConstraints(ei, e)) return false;
        }
      }
      if (e !== null) removeBackEdges(e);
      return true;
    }

    /** @param {EdgePair} ei @param {EdgePair} e @returns {boolean} */
    function addConstraints(ei, e) {
      const P = new ConflictPair();
      // Merge return edges of ei into P.right.
      do {
        const Q = S.pop();
        if (!Q.left.empty()) Q.swap();
        if (!Q.left.empty()) return false;
        if (lowpt.get(Q.right.low) > lowpt.get(e)) {
          if (P.right.empty()) P.right = Q.right.copy();
          else ref.set(P.right.low, Q.right.high);
          P.right.low = Q.right.low;
        } else {
          ref.set(Q.right.low, lowptEdge.get(e));
        }
      } while (S.length && top() !== stackBottom.get(ei));
      // Merge conflicting return edges of earlier siblings into P.left.
      while (top() && (top().left.conflicting(ei) || top().right.conflicting(ei))) {
        const Q = S.pop();
        if (Q.right.conflicting(ei)) Q.swap();
        if (Q.right.conflicting(ei)) return false;
        ref.set(P.right.low, Q.right.high);
        if (Q.right.low !== null) P.right.low = Q.right.low;
        if (P.left.empty()) P.left = Q.left.copy();
        else ref.set(P.left.low, Q.left.high);
        P.left.low = Q.left.low;
      }
      if (!(P.left.empty() && P.right.empty())) S.push(P);
      return true;
    }

    /** @param {EdgePair} e */
    function removeBackEdges(e) {
      const u = e[0];
      // Drop whole conflict pairs that only return to u.
      while (S.length && top().lowest() === height.get(u)) {
        const P = S.pop();
        if (P.left.low !== null) side.set(P.left.low, -1);
      }
      if (S.length) {
        const P = S.pop();
        while (P.left.high !== null && P.left.high[1] === u) P.left.high = refOf(P.left.high);
        if (P.left.high === null && P.left.low !== null) {
          ref.set(P.left.low, P.right.low);
          side.set(P.left.low, -1);
          P.left.low = null;
        }
        while (P.right.high !== null && P.right.high[1] === u) P.right.high = refOf(P.right.high);
        if (P.right.high === null && P.right.low !== null) {
          ref.set(P.right.low, P.left.low);
          side.set(P.right.low, -1);
          P.right.low = null;
        }
        S.push(P);
      }
      // The side of e is the side of its highest return edge.
      if (lowpt.get(e) < height.get(u) && S.length) {
        const hl = top().left.high, hr = top().right.high;
        ref.set(e, hl !== null && (hr === null || lowpt.get(hl) > lowpt.get(hr)) ? hl : hr);
      }
    }

    /** @param {EdgePair} e @returns {number} +1 or -1 */
    function sign(e) {
      const r = refOf(e);
      if (r !== null) {
        side.set(e, sideOf(e) * sign(r));
        ref.set(e, null);
      }
      return sideOf(e);
    }

    /** Phase 3: build the embedding. @param {Vertex} v */
    function embed(v) {
      for (const w of ordered.get(v)) {
        const ei = E(v, w);
        if (ei === parentOf(w)) {
          emb.addHalfEdgeFirst(w, v);
          leftRef.set(v, w);
          rightRef.set(v, w);
          embed(w);
        } else if (sideOf(ei) === 1) {
          emb.addHalfEdgeCw(w, v, rightRef.get(w));
        } else {
          emb.addHalfEdgeCcw(w, v, leftRef.get(w));
          leftRef.set(w, v);
        }
      }
    }

    const sortByNesting = () => {
      for (const v of nodeIds) {
        ordered.set(v, [...out.get(v)].sort(
          (a, b) => nestingDepth.get(E(v, a)) - nestingDepth.get(E(v, b))));
      }
    };

    for (const v of nodeIds) {
      if (!height.has(v)) {
        height.set(v, 0);
        roots.push(v);
        orient(v);
      }
    }
    sortByNesting();
    for (const v of roots) if (!test(v)) return null;

    for (const v of nodeIds) {
      for (const w of out.get(v)) {
        const e = E(v, w);
        nestingDepth.set(e, sign(e) * nestingDepth.get(e));
      }
    }

    const emb = new Embedding();
    for (const v of nodeIds) emb.addNode(v);
    sortByNesting();
    for (const v of nodeIds) {
      let prev = null;
      for (const w of ordered.get(v)) {
        emb.addHalfEdgeCw(v, w, prev);
        prev = w;
      }
    }
    for (const v of roots) embed(v);
    return emb;
  }

  /**
   * Whether the graph can be drawn without edge crossings.
   * @param {Vertex[]} nodeIds
   * @param {EdgePair[]} edgeList
   * @returns {boolean}
   */
  function isPlanar(nodeIds, edgeList) {
    return planarEmbedding(nodeIds, edgeList) !== null;
  }

  // ---------- Layout ----------

  /** Pull of an edge added only to make the layout well defined (real: 1). */
  const ADDED_EDGE_WEIGHT = 0.2;

  /**
   * Walks the face to the side of start→outgoing, adding edges wherever a node
   * repeats so the face becomes a simple cycle. Returns the face's nodes, or
   * [] if this face was already walked.
   * @param {Embedding} emb
   * @param {Vertex} start
   * @param {Vertex} outgoing
   * @param {PairSet} counted half-edges already assigned to a face
   * @returns {Vertex[]}
   */
  function makeBiconnected(emb, start, outgoing, counted) {
    if (counted.has(start, outgoing)) return [];
    counted.add(start, outgoing);
    let v1 = start, v2 = outgoing;
    let v3 = emb.nextFaceHalfEdge(v1, v2)[1];
    const face = [start];
    const inFace = new Set(face);
    while (v2 !== start || v3 !== outgoing) {
      if (inFace.has(v2)) {
        // v2 is a cut vertex: bridge over it.
        emb.addHalfEdgeCw(v1, v3, v2);
        emb.addHalfEdgeCcw(v3, v1, v2);
        counted.add(v2, v3);
        counted.add(v3, v1);
        v2 = v1;
      } else {
        inFace.add(v2);
        face.push(v2);
      }
      v1 = v2;
      [v2, v3] = emb.nextFaceHalfEdge(v2, v3);
      counted.add(v1, v2);
    }
    return face;
  }

  /**
   * Adds chords inside the face to the side of v1→v2 until it is all triangles.
   * @param {Embedding} emb @param {Vertex} v1 @param {Vertex} v2
   */
  function triangulateFace(emb, v1, v2) {
    let v3 = emb.nextFaceHalfEdge(v1, v2)[1];
    let v4 = emb.nextFaceHalfEdge(v2, v3)[1];
    if (v1 === v2 || v1 === v3) return;
    while (v1 !== v4) {
      if (emb.hasEdge(v1, v3)) {
        [v1, v2, v3] = [v2, v3, v4];
      } else {
        emb.addHalfEdgeCw(v1, v3, v2);
        emb.addHalfEdgeCcw(v3, v1, v2);
        [v2, v3] = [v3, v4];
      }
      v4 = emb.nextFaceHalfEdge(v2, v3)[1];
    }
  }

  /**
   * Solves A·x = b by conjugate gradients for a symmetric positive-definite A.
   * @param {(p: Float64Array) => Float64Array} apply computes A·p
   * @param {Float64Array} b
   * @returns {Float64Array}
   */
  function conjugateGradient(apply, b) {
    const n = b.length;
    const x = new Float64Array(n);
    const r = Float64Array.from(b);
    const p = Float64Array.from(b);
    const dot = (a, c) => { let s = 0; for (let i = 0; i < n; i++) s += a[i] * c[i]; return s; };
    let rs = dot(r, r);
    for (let it = 0; it < 10 * n + 100 && rs > 1e-24; it++) {
      const Ap = apply(p);
      const alpha = rs / dot(p, Ap);
      for (let i = 0; i < n; i++) { x[i] += alpha * p[i]; r[i] -= alpha * Ap[i]; }
      const rsNew = dot(r, r);
      for (let i = 0; i < n; i++) p[i] = r[i] + (rsNew / rs) * p[i];
      rs = rsNew;
    }
    return x;
  }

  /**
   * n points evenly spaced round the superellipse |x|^6 + |y|^6 = 1 (a square
   * with rounded corners), clockwise from the top-left corner.
   * @param {number} n
   * @returns {LayoutPoint[]}
   */
  function roundedSquare(n) {
    const samples = 64 * n + 256;
    const curve = [];
    for (let i = 0; i <= samples; i++) {
      const t = -0.75 * Math.PI + (2 * Math.PI * i) / samples;
      const c = Math.cos(t), s = Math.sin(t);
      curve.push({ x: Math.sign(c) * Math.abs(c) ** (1 / 3), y: Math.sign(s) * Math.abs(s) ** (1 / 3) });
    }
    const along = [0];
    for (let i = 1; i <= samples; i++) {
      along.push(along[i - 1] + Math.hypot(curve[i].x - curve[i - 1].x, curve[i].y - curve[i - 1].y));
    }
    const points = [];
    for (let i = 0, j = 0; i < n; i++) {
      const target = (along[samples] * i) / n;
      while (along[j + 1] < target) j++;
      const f = (target - along[j]) / (along[j + 1] - along[j] || 1);
      points.push({
        x: curve[j].x + f * (curve[j + 1].x - curve[j].x),
        y: curve[j].y + f * (curve[j + 1].y - curve[j].y),
      });
    }
    return points;
  }

  /**
   * Tutte (barycentric) layout of one connected planar component.
   * @param {Vertex[]} nodeIds a connected component with at least 3 nodes
   * @param {Embedding} emb its planar embedding (modified in place)
   * @returns {Map<Vertex, LayoutPoint>} positions inside [-1, 1]²
   */
  function tutteLayout(nodeIds, emb) {
    /** @type {Map<Vertex, LayoutPoint>} */
    const pos = new Map();
    // Edges added below only keep the drawing from collapsing; they pull far
    // less than real edges, so real faces come out (nearly) convex.
    const real = new PairSet();
    for (const v of nodeIds) for (const w of emb.adj.get(v).keys()) real.add(v, w);
    const weight = (v, w) => (real.has(v, w) ? 1 : ADDED_EDGE_WEIGHT);

    // 1. Make every face a simple cycle and pick the largest as the outer face.
    const counted = new PairSet();
    const faces = [];
    let outer = [];
    for (const v of nodeIds) {
      for (const w of emb.neighborsCw(v)) {
        const face = makeBiconnected(emb, v, w, counted);
        if (face.length) {
          faces.push(face);
          if (face.length > outer.length) outer = face;
        }
      }
    }

    // 2. Triangulate the inner faces.
    for (const face of faces) {
      if (face !== outer) triangulateFace(emb, face[0], face[1]);
    }

    // 3. Outer face evenly spaced round a rounded square, so a board's
    // outline comes out roughly rectangular (but never with three outer nodes
    // in a line); every other node at its neighbours' average.
    const onOuter = new Set(outer);
    const outline = roundedSquare(outer.length);
    outer.forEach((v, i) => pos.set(v, outline[i]));

    const inner = nodeIds.filter(v => !onOuter.has(v));
    if (inner.length) {
      const index = new Map(inner.map((v, i) => [v, i]));
      const nbrs = inner.map(v => [...emb.adj.get(v).keys()]);
      const weights = inner.map((v, i) => nbrs[i].map(w => weight(v, w)));
      const total = weights.map(ws => ws.reduce((s, x) => s + x, 0));
      const bx = new Float64Array(inner.length);
      const by = new Float64Array(inner.length);
      nbrs.forEach((list, i) => {
        list.forEach((w, k) => {
          if (onOuter.has(w)) {
            bx[i] += weights[i][k] * pos.get(w).x;
            by[i] += weights[i][k] * pos.get(w).y;
          }
        });
      });
      const apply = p => {
        const res = new Float64Array(p.length);
        for (let i = 0; i < p.length; i++) {
          let s = total[i] * p[i];
          nbrs[i].forEach((w, k) => {
            if (index.has(w)) s -= weights[i][k] * p[index.get(w)];
          });
          res[i] = s;
        }
        return res;
      };
      const xs = conjugateGradient(apply, bx);
      const ys = conjugateGradient(apply, by);
      inner.forEach((v, i) => pos.set(v, { x: xs[i], y: ys[i] }));
    }
    return pos;
  }

  // ---------- Relaxation ----------

  /**
   * Faces of a straight-line drawing, each as its corners in order, with the
   * sign of its area. Faces that pass a node twice (around a dangling edge
   * or a bridge) are left out.
   * @param {Vertex[]} nodeIds
   * @param {Map<Vertex, Vertex[]>} nbrs
   * @param {Map<Vertex, LayoutPoint>} pos
   * @returns {{ corners: Vertex[], sign: number }[]}
   */
  function drawingFaces(nodeIds, nbrs, pos) {
    const angle = (v, w) => Math.atan2(pos.get(w).y - pos.get(v).y, pos.get(w).x - pos.get(v).x);
    const rot = new Map(nodeIds.map(v => [v, [...nbrs.get(v)].sort((a, b) => angle(v, a) - angle(v, b))]));
    const seen = new PairSet();
    const faces = [];
    for (const v of nodeIds) {
      for (const w of rot.get(v)) {
        if (seen.has(v, w)) continue;
        const corners = [];
        let a = v, b = w;
        while (!seen.has(a, b)) {
          seen.add(a, b);
          corners.push(a);
          const around = rot.get(b);
          const i = around.indexOf(a);
          [a, b] = [b, around[(i - 1 + around.length) % around.length]];
        }
        if (corners.length < 3 || new Set(corners).size !== corners.length) continue;
        let area = 0;
        corners.forEach((c, i) => {
          const p = pos.get(c), q = pos.get(corners[(i + 1) % corners.length]);
          area += p.x * q.y - q.x * p.y;
        });
        faces.push({ corners, sign: Math.sign(area) });
      }
    }
    return faces;
  }

  /** @param {LayoutPoint} p @param {LayoutPoint} a @param {LayoutPoint} b @returns {number} */
  function distToSegment(p, a, b) {
    const dx = b.x - a.x, dy = b.y - a.y;
    const len2 = dx * dx + dy * dy;
    let t = len2 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2 : 0;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
  }

  /** Whether segments ab and cd cross at a point inside both. */
  function properCross(a, b, c, d) {
    const o = (p, q, r) => (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
    const d1 = o(c, d, a), d2 = o(c, d, b), d3 = o(a, b, c), d4 = o(a, b, d);
    return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
           ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
  }

  /**
   * Spreads nodes out with a spring model, only accepting moves that keep the
   * drawing crossing-free, so a planar drawing stays planar.
   * @param {Vertex[]} nodeIds
   * @param {EdgePair[]} edgeList real edges only (no duplicates or self-loops)
   * @param {Map<Vertex, LayoutPoint>} pos crossing-free start; updated in place
   * @param {number} halfW the box is [-halfW, halfW] × [-1, 1]
   * @param {number} [iterations]
   */
  function relax(nodeIds, edgeList, pos, halfW, iterations = 300) {
    const n = nodeIds.length;
    if (n < 2) return;
    const k = Math.sqrt((4 * halfW) / n); // ideal edge length
    const clear = 0.25 * k;
    /** @type {Map<Vertex, Vertex[]>} */
    const nbrs = new Map(nodeIds.map(v => [v, []]));
    for (const [a, b] of edgeList) { nbrs.get(a).push(b); nbrs.get(b).push(a); }

    // Faces stay the same as nodes move (moves never create crossings), so
    // find them once. For each node: the corners whose angle it affects.
    /** @type {Map<Vertex, { a: Vertex, b: Vertex, c: Vertex, sign: number }[]>} */
    const cornersNear = new Map(nodeIds.map(v => [v, []]));
    for (const { corners, sign } of drawingFaces(nodeIds, nbrs, pos)) {
      const m = corners.length;
      corners.forEach((b, i) => {
        const corner = { a: corners[(i - 1 + m) % m], b, c: corners[(i + 1) % m], sign };
        for (const v of [corner.a, b, corner.c]) cornersNear.get(v).push(corner);
      });
    }
    /** Whether a face corner bends the wrong way (making the face dented). */
    const isDent = ({ a, b, c, sign }, v, p) => {
      const at = u => (u === v ? p : pos.get(u));
      const pa = at(a), pb = at(b), pc = at(c);
      const turn = (pb.x - pa.x) * (pc.y - pb.y) - (pb.y - pa.y) * (pc.x - pb.x);
      const scale = Math.hypot(pb.x - pa.x, pb.y - pa.y) * Math.hypot(pc.x - pb.x, pc.y - pb.y);
      return turn * sign < -1e-6 * scale;
    };

    /**
     * How close node v at p comes to another node, to an edge it isn't on,
     * or (through its edges) to a node not on them.
     */
    const clearance = (v, p) => {
      let d = Infinity;
      for (const u of nodeIds) {
        if (u !== v) d = Math.min(d, Math.hypot(pos.get(u).x - p.x, pos.get(u).y - p.y));
      }
      for (const [a, b] of edgeList) {
        if (a !== v && b !== v) d = Math.min(d, distToSegment(p, pos.get(a), pos.get(b)));
      }
      for (const w of nbrs.get(v)) {
        for (const u of nodeIds) {
          if (u !== v && u !== w) d = Math.min(d, distToSegment(pos.get(u), p, pos.get(w)));
        }
      }
      return d;
    };

    /** Whether node v can sit at p without breaking the drawing. */
    const canMove = (v, p) => {
      // No face may get a new dent.
      for (const corner of cornersNear.get(v)) {
        if (isDent(corner, v, p) && !isDent(corner, v, pos.get(v))) return false;
      }
      // Nodes keep clear of other nodes and of edges they aren't on: a move
      // may not bring anything closer than `clear` unless it was already that
      // close, and may never make the closest approach worse.
      const pv = pos.get(v);
      if (clearance(v, p) < Math.min(clear, clearance(v, pv))) return false;
      for (const w of nbrs.get(v)) {
        const q = pos.get(w);
        for (const [a, b] of edgeList) {
          if (a === v || b === v || a === w || b === w) continue;
          if (properCross(p, q, pos.get(a), pos.get(b))) return false;
        }
      }
      return true;
    };

    for (let it = 0; it < iterations; it++) {
      const temp = 0.1 * k * (1 - it / iterations) + 0.002 * k;
      for (const v of nodeIds) {
        const pv = pos.get(v);
        let fx = 0, fy = 0;
        for (const u of nodeIds) {
          if (u === v) continue;
          const pu = pos.get(u);
          const dx = pv.x - pu.x, dy = pv.y - pu.y;
          const d = Math.max(Math.hypot(dx, dy), 1e-9);
          const f = (k * k) / d; // repulsion
          fx += (dx / d) * f; fy += (dy / d) * f;
        }
        for (const w of nbrs.get(v)) {
          const pw = pos.get(w);
          const dx = pw.x - pv.x, dy = pw.y - pv.y;
          const d = Math.hypot(dx, dy);
          const f = (d * d) / k; // attraction along edges
          if (d > 0) { fx += (dx / d) * f; fy += (dy / d) * f; }
        }
        const mag = Math.hypot(fx, fy);
        if (mag === 0) continue;
        for (const step of [temp, temp / 4]) {
          const s = Math.min(mag, step) / mag;
          const p = {
            x: Math.max(-halfW, Math.min(halfW, pv.x + fx * s)),
            y: Math.max(-1, Math.min(1, pv.y + fy * s)),
          };
          if (canMove(v, p)) { pos.set(v, p); break; }
        }
      }
    }
  }

  // ---------- Layout ----------

  /**
   * Computes crossing-free positions for a planar graph. Each connected
   * component is laid out on its own and the components are packed together.
   * @param {Vertex[]} nodeIds
   * @param {EdgePair[]} edgeList
   * @param {{ aspect?: number }} [options] aspect: target width / height
   * @returns {Map<Vertex, LayoutPoint> | null} positions in [-1, 1]², or null if not planar
   */
  function planarLayout(nodeIds, edgeList, options = {}) {
    const aspect = options.aspect > 0 ? options.aspect : 1;
    /** @type {Map<Vertex, LayoutPoint>} */
    const pos = new Map();
    if (nodeIds.length === 0) return pos;
    if (!isPlanar(nodeIds, edgeList)) return null;

    // Simple edge list and connected components.
    const known = new Set(nodeIds);
    const adj = new Map(nodeIds.map(v => [v, new Set()]));
    /** @type {EdgePair[]} */
    const simple = [];
    for (const [a, b] of edgeList) {
      if (a === b || !known.has(a) || !known.has(b) || adj.get(a).has(b)) continue;
      adj.get(a).add(b); adj.get(b).add(a);
      simple.push([a, b]);
    }
    /** @type {Vertex[][]} */
    const components = [];
    const compOf = new Map();
    for (const v of nodeIds) {
      if (compOf.has(v)) continue;
      const comp = [v];
      compOf.set(v, components.length);
      for (let i = 0; i < comp.length; i++) {
        for (const w of adj.get(comp[i])) {
          if (!compOf.has(w)) { compOf.set(w, components.length); comp.push(w); }
        }
      }
      components.push(comp);
    }

    // Lay out each component in a box of the target aspect ratio.
    /** @type {{ ids: Vertex[], pos: Map<Vertex, LayoutPoint>, size: number }[]} */
    const laid = components.map((ids, ci) => {
      const compEdges = simple.filter(([a]) => compOf.get(a) === ci);
      /** @type {Map<Vertex, LayoutPoint>} */
      let p;
      if (ids.length === 1) {
        p = new Map([[ids[0], { x: 0, y: 0 }]]);
      } else if (ids.length === 2) {
        p = new Map([[ids[0], { x: -aspect, y: 0 }], [ids[1], { x: aspect, y: 0 }]]);
      } else {
        p = tutteLayout(ids, planarEmbedding(ids, compEdges));
        for (const pt of p.values()) pt.x *= aspect;
        relax(ids, compEdges, p, aspect);
      }
      return { ids, pos: p, size: Math.sqrt(ids.length) };
    });

    // Shelf-pack the component boxes (each size*aspect wide, size high).
    laid.sort((a, b) => b.size - a.size);
    const gap = 0.6;
    const totalArea = laid.reduce((s, c) => s + (c.size + gap) ** 2 * aspect, 0);
    const rowWidth = Math.max(Math.sqrt(totalArea * aspect), laid[0].size * aspect);
    let x = 0, y = 0, rowH = 0;
    for (const c of laid) {
      const w = c.size * aspect, h = c.size;
      if (x > 0 && x + w > rowWidth) { x = 0; y += rowH + gap; rowH = 0; }
      for (const v of c.ids) {
        const q = c.pos.get(v);
        pos.set(v, { x: x + ((q.x / aspect + 1) / 2) * w, y: y + ((q.y + 1) / 2) * h });
      }
      x += w + gap * aspect;
      rowH = Math.max(rowH, h);
    }

    // Fit everything into [-1, 1]².
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of pos.values()) {
      minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
    }
    const sx = maxX - minX || 1, sy = maxY - minY || 1;
    for (const p of pos.values()) {
      p.x = maxX === minX ? 0 : ((p.x - minX) / sx) * 2 - 1;
      p.y = maxY === minY ? 0 : ((p.y - minY) / sy) * 2 - 1;
    }
    return pos;
  }

  const Planar = { Embedding, planarEmbedding, isPlanar, planarLayout };
  if (typeof module !== 'undefined' && module.exports) module.exports = Planar;
  else global.Planar = Planar;
})(typeof globalThis !== 'undefined' ? globalThis : this);
