// Board geometry: draw a planar graph as a board of cells, and build lattice
// boards (square, hex and triangle cells).
//
// Cells: each face of the drawing is split into one piece per corner node,
// meeting at the face's centre (or, for a face no single point can see all
// of, along a triangulation), and the pieces are cut at edge midpoints. A
// node's cell is its pieces from all the faces around it, so the faces are
// tiled with no gaps. Two nodes joined by an edge share the side between the
// faces on either side of that edge, so the board shows exactly the graph's
// adjacencies. Square-grid nodes give square cells,
// triangular-lattice nodes give hexagons, and honeycomb nodes give triangles.
// Along the outside of the board there is no face to use: there, neighbouring
// cells share a corner beside their edge, and wide gaps are filled with extra
// corners at the usual spacing.
//
// Exposes `Board` as a global in the browser and via module.exports in Node.

(function (global) {
  'use strict';

  /** @typedef {number | string} Vertex */

  /**
   * A position, in whatever units the caller uses (pixels in the viewer).
   * @typedef {Object} Pt
   * @property {number} x
   * @property {number} y
   */

  /**
   * A node with a position.
   * @typedef {Object} PlacedNode
   * @property {Vertex} id
   * @property {number} x
   * @property {number} y
   */

  /**
   * Cell shape of a lattice board.
   * @typedef {'square' | 'hex' | 'triangle'} BoardShape
   */

  const TAU = 2 * Math.PI;
  /**
   * Gap left between open cells that aren't neighbours, as a fraction of the
   * distance between their nodes, on each side of halfway.
   */
  const OPEN_GAP = 0.04;
  const SQRT3 = Math.sqrt(3);

  /**
   * Builds a rows × cols lattice board in unit coordinates (neighbouring cells
   * are 1 apart). Ids run row by row from 1 at the top left.
   * - square:   square cells, 4 neighbours
   * - hex:      hexagonal cells in offset rows, 6 neighbours
   * - triangle: rows of alternating up/down triangles, 3 neighbours
   * @param {BoardShape} shape
   * @param {number} rows
   * @param {number} cols
   * @returns {{ nodes: PlacedNode[], edges: [Vertex, Vertex][] }}
   */
  function lattice(shape, rows, cols) {
    /** @type {PlacedNode[]} */
    const nodes = [];
    /** @type {[Vertex, Vertex][]} */
    const edges = [];
    const id = (r, c) => r * cols + c + 1;
    const inside = (r, c) => r >= 0 && r < rows && c >= 0 && c < cols;
    const link = (r, c, r2, c2) => {
      if (inside(r2, c2)) edges.push([id(r, c), id(r2, c2)]);
    };

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (shape === 'square') {
          nodes.push({ id: id(r, c), x: c, y: r });
          link(r, c, r, c + 1);
          link(r, c, r + 1, c);
        } else if (shape === 'hex') {
          // Odd rows are shifted half a cell right.
          nodes.push({ id: id(r, c), x: c + (r % 2 ? 0.5 : 0), y: (r * SQRT3) / 2 });
          link(r, c, r, c + 1);
          const shift = r % 2 ? 0 : -1;
          link(r, c, r + 1, c + shift);
          link(r, c, r + 1, c + shift + 1);
        } else if (shape === 'triangle') {
          // Triangle side length √3 puts neighbouring centres 1 apart.
          const side = SQRT3, h = 1.5;
          const up = (r + c) % 2 === 0;
          nodes.push({
            id: id(r, c),
            x: (c * side) / 2 + side / 2,
            y: r * h + (up ? (2 * h) / 3 : h / 3),
          });
          link(r, c, r, c + 1);
          if (up) link(r, c, r + 1, c); // shares its flat bottom side
        } else {
          throw new Error(`unknown board shape "${shape}"`);
        }
      }
    }
    return { nodes, edges };
  }

  /** @param {number[]} values @returns {number | null} */
  function median(values) {
    if (!values.length) return null;
    const s = [...values].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  }

  /**
   * Computes a cell polygon for every node. The drawing should have no edge
   * crossings (run Organize first if it does), otherwise cells may overlap.
   * @param {PlacedNode[]} nodes
   * @param {[Vertex, Vertex][]} edges
   * @param {{ fallbackRadius?: number }} [options] cell size used when the
   *   graph has no faces or edges to measure from
   * @returns {Map<Vertex, Pt[]>}
   */
  function cells(nodes, edges, options = {}) {
    /** @type {Map<Vertex, Pt>} */
    const pos = new Map(nodes.map(n => [n.id, { x: n.x, y: n.y }]));
    /** @type {Map<Vertex, Set<Vertex>>} */
    const nbrSets = new Map(nodes.map(n => [n.id, new Set()]));
    for (const [a, b] of edges) {
      if (a === b || !pos.has(a) || !pos.has(b)) continue;
      nbrSets.get(a).add(b);
      nbrSets.get(b).add(a);
    }
    const angle = (from, to) => {
      const p = pos.get(from), q = pos.get(to);
      return Math.atan2(q.y - p.y, q.x - p.x);
    };

    // Neighbours of each node sorted by angle.
    /** @type {Map<Vertex, Vertex[]>} */
    const rot = new Map();
    /** @type {Map<Vertex, Map<Vertex, number>>} */
    const rotIndex = new Map();
    for (const [v, set] of nbrSets) {
      const list = [...set].sort((a, b) => angle(v, a) - angle(v, b));
      rot.set(v, list);
      rotIndex.set(v, new Map(list.map((w, i) => [w, i])));
    }

    // Trace faces. The face containing half-edge v→w fills the wedge at v
    // from w round to the next neighbour by angle.
    /** Sizes of the faces used as cell corners. @type {number[]} */
    const faceSizes = [];
    /**
     * Half-edge v→w -> the cell outline inside its face, running from the
     * midpoint of v–w round to the midpoint of v's other edge on that face
     * (endpoints not included); null for the outer face.
     * @type {Map<Vertex, Map<Vertex, Pt[] | null>>}
     */
    const cornerOf = new Map(nodes.map(n => [n.id, new Map()]));
    /** Nodes sharing a split face with each node. @type {Map<Vertex, Set<Vertex>>} */
    const faceMates = new Map(nodes.map(n => [n.id, new Set()]));
    for (const [v, list] of rot) {
      for (const w of list) {
        if (cornerOf.get(v).has(w)) continue;
        const halfEdges = [];
        const face = [];
        let a = v, b = w;
        while (!cornerOf.get(a).has(b)) {
          cornerOf.get(a).set(b, null);
          halfEdges.push([a, b]);
          face.push(pos.get(a));
          const around = rot.get(b);
          const i = rotIndex.get(b).get(a);
          [a, b] = [b, around[(i - 1 + around.length) % around.length]];
        }
        let area = 0;
        for (let i = 0; i < face.length; i++) {
          const p = face[i], q = face[(i + 1) % face.length];
          area += p.x * q.y - q.x * p.y;
        }
        const distinct = new Set(halfEdges.map(([x]) => x)).size === face.length;
        if (!(area > 0 && distinct && face.length >= 3)) continue;
        const paths = splitFace(face);
        if (!paths) continue;
        faceSizes.push(face.length);
        halfEdges.forEach(([x, y], i) => cornerOf.get(x).set(y, paths[i]));
        for (const [x] of halfEdges) {
          for (const [y] of halfEdges) if (x !== y) faceMates.get(x).add(y);
        }
      }
    }

    // Per node: the corners from inner faces, in angular order.
    /** @type {Map<Vertex, { wedge: number, pt: Pt, angle: number }[]>} */
    const corners = new Map();
    const steps = [], radii = [];
    for (const [v, list] of rot) {
      const p = pos.get(v);
      const found = [];
      list.forEach((w, wedge) => {
        const path = cornerOf.get(v).get(w);
        // Only single-corner faces (the regular case) say what a typical
        // cell looks like.
        const c = path && path.length === 1 ? path[0] : null;
        if (c) found.push({ wedge, pt: c, angle: Math.atan2(c.y - p.y, c.x - p.x) });
      });
      corners.set(v, found);
      for (const c of found) radii.push(Math.hypot(c.pt.x - p.x, c.pt.y - p.y));
      for (let i = 0; i + 1 < found.length; i++) {
        if (found[i + 1].wedge === found[i].wedge + 1) {
          steps.push((found[i + 1].angle - found[i].angle + TAU) % TAU);
        }
      }
    }
    const edgeLengths = edges.filter(([a, b]) => pos.has(a) && pos.has(b) && a !== b)
      .map(([a, b]) => Math.hypot(pos.get(a).x - pos.get(b).x, pos.get(a).y - pos.get(b).y));
    // Angle between neighbouring corners of a cell. If no cell has two inner
    // corners in a row, use the face size: k cells meeting at each corner of a
    // regular tiling have corners π(k-2)/k apart (4 → squares, 3 → hexagons,
    // 6 → triangles).
    const k = median(faceSizes);
    const step = median(steps) ?? (k ? (Math.PI * (k - 2)) / k : Math.PI / 2);
    const defaultRadius = median(radii) ??
      (edgeLengths.length ? median(edgeLengths) * 0.5 * Math.SQRT2 : options.fallbackRadius ?? 20);

    /**
     * Corner beside edge v–w on an open side (outside the board): the edge's
     * midpoint pushed sideways. Both cells along the edge compute the same
     * point, so they share that corner.
     * @param {Vertex} v @param {Vertex} w
     * @param {1 | -1} side +1 for the side towards increasing angle around v
     */
    const sidePoint = (v, w, side) => {
      const p = pos.get(v), q = pos.get(w);
      const dx = q.x - p.x, dy = q.y - p.y;
      const len = Math.hypot(dx, dy) || 1;
      const h = Math.min(len, (len / 2) * Math.tan(step / 2));
      return {
        x: (p.x + q.x) / 2 + (side * -dy * h) / len,
        y: (p.y + q.y) / 2 + (side * dx * h) / len,
      };
    };

    /** @type {Map<Vertex, Pt[]>} */
    const result = new Map();
    /** Cells with at least one open side. @type {Set<Vertex>} */
    const open = new Set();
    for (const [v, list] of rot) {
      const p = pos.get(v);
      const at = (t, r) => ({ x: p.x + r * Math.cos(t), y: p.y + r * Math.sin(t) });
      const dist = q => Math.hypot(q.x - p.x, q.y - p.y);
      const k = list.length;

      if (!k) {
        // Isolated node: a regular polygon of the usual size.
        const n = Math.max(3, Math.round(TAU / step));
        const start = -Math.PI / 2 + Math.PI / n;
        result.set(v, Array.from({ length: n }, (_, i) => at(start + (i * TAU) / n, defaultRadius)));
        continue;
      }

      const poly = [];
      for (let j = 0; j < k; j++) {
        const a = list[j], b = list[(j + 1) % k];
        // The cell side shared with a passes through the edge's midpoint. On a
        // lattice this point lies on the side anyway; on irregular drawings it
        // keeps cells from overlapping (each face is cut from its centre to its
        // edge midpoints).
        const q = pos.get(a);
        poly.push({ x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 });
        let wedge = angle(v, b) - angle(v, a);
        while (wedge <= 1e-9) wedge += TAU;
        const path = cornerOf.get(v).get(a);
        if (path) {
          poly.push(...path);
          continue;
        }
        // Open wedge from a round to b: a corner beside each edge, plus extra
        // corners at the usual spacing to fill a wide gap.
        const pa = sidePoint(v, a, 1), pb = sidePoint(v, b, -1);
        const r = (dist(pa) + dist(pb)) / 2;
        if (wedge < step - 1e-6) {
          // Too narrow for a corner beside each edge: one corner in the middle.
          poly.push(at(angle(v, a) + wedge / 2, r));
          continue;
        }
        const ta = Math.atan2(pa.y - p.y, pa.x - p.x);
        const span = wedge - step; // angle from pa round to pb
        poly.push(pa);
        for (let t = ta + step; t < ta + span - step / 2; t += step) poly.push(at(t, r));
        if (span > 1e-6) poly.push(pb); // else pa and pb are the same corner
      }
      result.set(v, poly);
      if (poly.length > 0 && [...list].some(a => !cornerOf.get(v).get(a))) open.add(v);
    }

    // Faces split the inside of the board exactly, but cells with an open
    // side (the board's edge, or a face that could not be split, such as one
    // with a dangling node) can stick out over other cells. Trim those back
    // from each other open cell they don't share a face with: to halfway for
    // a neighbour, and a little short of halfway otherwise, so cells that
    // aren't neighbours never share a side. Cells without an open side are never
    // trimmed, so trimming can't open gaps inside the board.
    for (const v of open) {
      const p = pos.get(v);
      let poly = result.get(v);
      const reach = Math.max(...poly.map(q => Math.hypot(q.x - p.x, q.y - p.y)));
      for (const u of open) {
        if (u === v || faceMates.get(v).has(u)) continue;
        const q = pos.get(u);
        if (Math.hypot(q.x - p.x, q.y - p.y) >= 2 * reach) continue;
        const t = nbrSets.get(v).has(u) ? 0.5 : 0.5 - OPEN_GAP;
        const m = { x: p.x + t * (q.x - p.x), y: p.y + t * (q.y - p.y) };
        poly = clipLeft(poly, m, { x: m.x - (q.y - p.y), y: m.y + (q.x - p.x) });
        if (!poly.length) break;
      }
      result.set(v, poly);
    }
    return result;
  }

  /** Cross product of b - a and q - a: positive when q is left of a→b. */
  function cross(a, b, q) {
    return (b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x);
  }

  /** @param {Pt[]} pts @returns {Pt} */
  function average(pts) {
    return {
      x: pts.reduce((s, p) => s + p.x, 0) / pts.length,
      y: pts.reduce((s, p) => s + p.y, 0) / pts.length,
    };
  }

  /** @param {Pt} a @param {Pt} b @returns {Pt} */
  function midpoint(a, b) {
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  }

  /**
   * Splits a face (a simple polygon with positive area, corners in order) into
   * one piece per corner, with no gaps or overlaps. Returns, for each corner
   * i, the inner outline of its piece from the midpoint of side i→i+1 round
   * to the midpoint of side i-1→i (midpoints not included).
   *
   * If some point sees every corner (the face is star-shaped, e.g. convex),
   * all pieces meet there: the vertex average when it qualifies, which keeps
   * lattice cells regular, otherwise the middle of the region of such points.
   * Otherwise the face is triangulated and each triangle split at its
   * centroid, so a piece's outline zigzags through centroids and diagonal
   * midpoints.
   * @param {Pt[]} face
   * @returns {Pt[][] | null} null if the face could not be triangulated
   */
  function splitFace(face) {
    const n = face.length;
    const seesAll = q => face.every((a, i) => cross(a, face[(i + 1) % n], q) > 1e-9);
    let centre = average(face);
    if (!seesAll(centre)) {
      // The points that see every corner: the face cut by each side's line.
      let kernel = face;
      for (let i = 0; i < n && kernel.length; i++) {
        kernel = clipLeft(kernel, face[i], face[(i + 1) % n]);
      }
      centre = kernel.length >= 3 ? average(kernel) : null;
      if (centre && !seesAll(centre)) centre = null;
    }
    if (centre) return face.map(() => [centre]);

    const triangles = triangulate(face);
    if (!triangles) return null;
    const paths = face.map((_, i) => {
      // Walk the triangles at corner i from side i→i+1 to side i-1→i, across
      // the diagonals between them.
      const path = [];
      let from = (i + 1) % n;
      const last = (i - 1 + n) % n;
      const used = new Set();
      for (;;) {
        const t = triangles.findIndex((tri, ti) =>
          !used.has(ti) && tri.includes(i) && tri.includes(from));
        if (t < 0) return null;
        used.add(t);
        const tri = triangles[t];
        path.push(average(tri.map(j => face[j])));
        const next = tri.find(j => j !== i && j !== from);
        if (next === last) return path;
        path.push(midpoint(face[i], face[next]));
        from = next;
      }
    });
    return paths.every(Boolean) ? paths : null;
  }

  /**
   * Ear-clipping triangulation of a simple polygon with positive area.
   * @param {Pt[]} poly
   * @returns {[number, number, number][] | null} corner indices, or null if
   *   no ear was found (the polygon is not simple)
   */
  function triangulate(poly) {
    const left = poly.map((_, i) => i);
    /** @type {[number, number, number][]} */
    const out = [];
    while (left.length > 3) {
      const m = left.length;
      let ear = -1;
      for (let k = 0; k < m && ear < 0; k++) {
        const ia = left[(k - 1 + m) % m], ib = left[k], ic = left[(k + 1) % m];
        const a = poly[ia], b = poly[ib], c = poly[ic];
        if (cross(a, b, c) <= 1e-9) continue; // reflex or flat corner
        const blocked = left.some(j => j !== ia && j !== ib && j !== ic &&
          cross(a, b, poly[j]) >= 0 && cross(b, c, poly[j]) >= 0 &&
          cross(c, a, poly[j]) >= 0);
        if (!blocked) ear = k;
      }
      if (ear < 0) return null;
      out.push([left[(ear - 1 + m) % m], left[ear], left[(ear + 1) % m]]);
      left.splice(ear, 1);
    }
    out.push([left[0], left[1], left[2]]);
    return out;
  }

  /**
   * Sutherland–Hodgman clip of a polygon to the half-plane left of a→b.
   * @param {Pt[]} poly @param {Pt} a @param {Pt} b
   * @returns {Pt[]}
   */
  function clipLeft(poly, a, b) {
    const out = [];
    for (let i = 0; i < poly.length; i++) {
      const p = poly[i], q = poly[(i + 1) % poly.length];
      const sp = cross(a, b, p), sq = cross(a, b, q);
      if (sp >= 0) out.push(p);
      if ((sp >= 0) !== (sq >= 0)) {
        const t = sp / (sp - sq);
        out.push({ x: p.x + t * (q.x - p.x), y: p.y + t * (q.y - p.y) });
      }
    }
    return out;
  }

  const Board = { lattice, cells };
  if (typeof module !== 'undefined' && module.exports) module.exports = Board;
  else global.Board = Board;
})(typeof globalThis !== 'undefined' ? globalThis : this);
