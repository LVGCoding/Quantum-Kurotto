import qiskit as qs
import qiskit_ibm_runtime as ibm
import numpy as np
import qiskit_aer as aer
import math
from collections import defaultdict
from scipy.optimize import minimize
from functools import lru_cache

from qiskit.circuit import ParameterVector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

import pickle

service = ibm.QiskitRuntimeService(name="QCOG_API")
backend = service.backend("ibm_rensselaer")
pm = generate_preset_pass_manager(backend=backend, optimization_level=0)


def neighbors(cell, BOARD, ADJ):
    N = len(BOARD)
    r, c = cell

    vertex = r * N + c

    return [
        (v // N, v % N)
        for v in ADJ.get(vertex, [])
        if BOARD[v // N][v % N] != -1
    ]

class PathNode:
    def __init__(self, node=None):
        self.node = node
        self.children = {}
        self.terminal_indices = []

    def add_child(self, node):
        if node not in self.children:
            self.children[node] = PathNode(node)

        return self.children[node]

class PathTree:
    def __init__(self):
        self.root = PathNode()

    def add_path(self, path, index):
        tmp = self.root

        for vertex in path:
            tmp = tmp.add_child(vertex)

        tmp.terminal_indices.append(index)

def build_path_tree(paths):
    tree = PathTree()

    for i, path in enumerate(paths):
        tree.add_path(path, i)

    return tree

def compute_trie_validity(qc, B, r, a, tree):
    def process_children(node, parent_qubit, depth):
        for child in node.children.values():
            child_depth = depth + 1
            if child.children:
                anc = a[child_depth - 1]
                qc.ccx(parent_qubit, B[child.node], anc)
                for index in child.terminal_indices:
                    qc.cx(anc, r[index])
                process_children(child, anc, child_depth)
                qc.ccx(parent_qubit, B[child.node], anc)
            else:
                for index in child.terminal_indices:
                    qc.ccx(parent_qubit, B[child.node], r[index])

    for start in tree.root.children.values():
        for index in start.terminal_indices:
            qc.cx(B[start.node], r[index])
        process_children(start, B[start.node], 0)

def enumerate_paths(start, adjacency, max_length):
    paths = []

    def dfs(path):
        paths.append(path)

        if len(path) - 1 >= max_length:
            return

        current = path[-1]

        for neighbor in adjacency.get(current, []):

            if neighbor not in path:
                dfs(path + [neighbor])

    dfs([start])

    return paths

def experiment_preprocessing(N, BOARD, ADJ, Q, S, paths_by_clue, cells, qubit_of):
    if N != len(BOARD):
        raise ValueError("BOARD AND N MISMATCH")

    Q.clear()
    Q.update({(r, c): BOARD[r][c] for r in range(N) for c in range(N) if BOARD[r][c] > 0})

    S.clear()
    S.update({(r, c): BOARD[r][c]for r in range(N)for c in range(N)if BOARD[r][c] == -1})

    cells.clear()
    cells.extend([(r, c) for r in range(N) for c in range(N)if BOARD[r][c] == 0])

    qubit_of.clear()
    qubit_of.update({cell: i for i, cell in enumerate(cells)})

    # Fixed black cells
    fixed_black = {
        (r, c): ("fixed", (r, c))
        for r in range(N)
        for c in range(N)
        if BOARD[r][c] == -2
    }

    adjacency_list = {}

    # Variable vertices
    for cell, i in qubit_of.items():
        adjacency_list[i] = []

        for neighbor in neighbors(cell, BOARD, ADJ):

            if BOARD[neighbor[0]][neighbor[1]] == 0:
                adjacency_list[i].append(qubit_of[neighbor])

            elif BOARD[neighbor[0]][neighbor[1]] == -2:
                adjacency_list[i].append(fixed_black[neighbor])

    # Fixed black vertices
    for cell, vertex in fixed_black.items():
        adjacency_list[vertex] = []

        for neighbor in neighbors(cell, BOARD, ADJ):

            if BOARD[neighbor[0]][neighbor[1]] == 0:
                adjacency_list[vertex].append(qubit_of[neighbor])

            elif BOARD[neighbor[0]][neighbor[1]] == -2:
                adjacency_list[vertex].append(fixed_black[neighbor])


    # Starting vertices adjacent to each clue
    seeds = {}

    for clue in Q:
        seeds[clue] = []

        for neighbor in neighbors(clue, BOARD, ADJ):

            if BOARD[neighbor[0]][neighbor[1]] == 0:
                seeds[clue].append(qubit_of[neighbor])

            elif BOARD[neighbor[0]][neighbor[1]] == -2:
                seeds[clue].append(fixed_black[neighbor])

    paths_by_clue.clear()

    for clue, seed_list in seeds.items():
        nq = Q[clue]
        paths_by_clue[clue] = defaultdict(list)
        for seed in seed_list:
            paths = enumerate_paths(seed, adjacency_list, nq)

            for path in paths:
                paths_by_clue[clue][path[-1]].append(path)

    num_variable_cells = len(cells)
    num_counter_qubits = math.ceil(math.log2(num_variable_cells + 1))

    B = qs.QuantumRegister(num_variable_cells, "B")
    C = qs.QuantumRegister(num_counter_qubits, "C")
    OB = qs.ClassicalRegister(num_variable_cells, "OB")

    return B, C, OB

def trie_depth(node, depth=0):
    if not node.children:
        return depth
    return max(trie_depth(child, depth + 1) for child in node.children.values())


def allocate_endpoint_workspaces(paths, clue):
    workspaces = {}
    for end_vertex, vertex_paths in paths.items():
        m = len(vertex_paths)
        tree = build_path_tree(vertex_paths)
        max_depth = max((trie_depth(child) for child in tree.root.children.values()), default=0)

        r = qs.QuantumRegister(m, f"r_{clue[0]}_{clue[1]}_{end_vertex}")
        a = qs.QuantumRegister(max(1, max_depth), f"a_{clue[0]}_{clue[1]}_{end_vertex}")
        reach = qs.QuantumRegister(1, f"reach_{clue[0]}_{clue[1]}_{end_vertex}")

        workspaces[end_vertex] = {"r": r, "a": a, "reach": reach, "tree": tree}

    return workspaces


def compute_path_validity(qc, B, r, a, path):
    L = len(path)

    # single-vertex path
    if L == 1:
        qc.cx(B[path[0]], r)
        return

    # two vertex path
    if L == 2:
        qc.ccx(B[path[0]], B[path[1]], r)
        return

    # and gates
    qc.ccx(B[path[0]], B[path[1]], a[0])
    for i in range(2, L - 1):
        qc.ccx(a[i-2], B[path[i]], a[i-1])

    qc.ccx(a[L-3], B[path[L-1]], r)

    # uncompute ancillas
    for i in range(L-2, 1, -1):
        qc.ccx(a[i-2], B[path[i]], a[i-1])
    qc.ccx(B[path[0]], B[path[1]], a[0])

def controlled_increment(qc, C, control):
    for i in range(len(C) - 1, 0, -1):
        qc.mcx([control] + [C[j] for j in range(i)], C[i])
    qc.cx(control, C[0])

def compute_vertex_reachability_parallel(qc, B, C, paths, workspaces):
    for end_vertex in paths:
        w = workspaces[end_vertex]
        compute_trie_validity(qc, B, w["r"], w["a"], w["tree"])

    for end_vertex in paths:
        r = workspaces[end_vertex]["r"]
        reach = workspaces[end_vertex]["reach"][0]

        for qubit in r:
            qc.x(qubit)

        qc.mcx(list(r), reach)

        qc.x(reach)

        for qubit in r:
            qc.x(qubit)


    for end_vertex in paths:
        r = workspaces[end_vertex]["r"]
        reach = workspaces[end_vertex]["reach"][0]

        controlled_increment(qc, C, reach)

        for qubit in r:
            qc.x(qubit)

        qc.x(reach)
        qc.mcx(list(r), reach)

        for qubit in r:
            qc.x(qubit)


    for end_vertex in paths:
        w = workspaces[end_vertex]
        compute_trie_validity(qc, B, w["r"], w["a"], w["tree"])


def compute_vertex_reachability(qc, B, C, r, a, reach, paths):
    for end_vertex in paths:
        vertex_paths = paths[end_vertex]
        m = len(vertex_paths)
        tree = build_path_tree(vertex_paths)
        compute_trie_validity(qc, B, r, a, tree)
        for i in range(m):
            qc.x(r[i])
        qc.mcx([r[i] for i in range(m)], reach)
        qc.x(reach)
        controlled_increment(qc, C, reach)
        qc.mcx([r[i] for i in range(m)], reach)
        qc.x(reach)
        for i in range(m):
            qc.x(r[i])
        compute_trie_validity(qc, B, r, a, tree)


def build_component_count(clue, B, C, paths_by_clue, workspaces):
    paths = paths_by_clue[clue]
    endpoint_registers = []
    for w in workspaces.values():
        endpoint_registers.extend([w["r"], w["a"], w["reach"]])

    qc = qs.QuantumCircuit(B, C, *endpoint_registers, name=f"Clue_{clue}")
    compute_vertex_reachability_parallel(qc, B, C, paths, workspaces)

    return qc.to_gate()


# this does e^(-i gamma )
def apply_squared_penalty(qc, C, nq, gamma, lmbda):
    # (Cq - nq)^2 = Cq^2 - 2Cqnq + nq^2
    # Cq^2 = sum_j (2^{2j} Cj) + 2sum_{i < j} (2^{i+j}CiCj)
    # (Cq - nq)^2 = sum_j ((2^{2j} - 2nq2^j)Cj) + 2sum_{i < j} (2^{i+j}CiCj) + nq^2
    k = len(C)

    # constant term
    # const = nq**2
    # qc.global_phase += -gamma * lmbda * const

    # linear term
    for j in range(k):
        coeff = 2**(2*j) - 2*nq*(2**j)
        if (coeff == 0):
            continue

        theta = -gamma * lmbda * coeff
        qc.p(theta, C[j])
        

    # quadratic term
    for i in range(k):
        for j in range(i+1, k):
            coeff = 2 * 2**i * 2**j

            theta = -gamma * lmbda * coeff
            qc.cp(theta, C[i], C[j])

def build_cost_oracle(clue, gamma, lmbda, B, C, Q, paths_by_clue, workspaces):
    count_gate = build_component_count(clue, B, C, paths_by_clue, workspaces)

    endpoint_registers = []
    for w in workspaces.values():
        endpoint_registers.extend([w["r"], w["a"], w["reach"]])

    qc = qs.QuantumCircuit(B, C, *endpoint_registers, name=f"Clue_{clue}")
    gate_qubits = [*B, *C, *[q for reg in endpoint_registers for q in reg]]

    qc.append(count_gate, gate_qubits)
    apply_squared_penalty(qc, C, Q[clue], gamma, lmbda)
    qc.append(count_gate.inverse(), gate_qubits)

    return qc.to_gate()


def allocate_all_workspaces(Q, paths_by_clue):
    return {clue: allocate_endpoint_workspaces(paths_by_clue[clue], clue) for clue in Q}


def add_workspace_registers(qc, workspaces_by_clue):
    for workspaces in workspaces_by_clue.values():
        for w in workspaces.values():
            qc.add_register(w["r"])
            qc.add_register(w["a"])
            qc.add_register(w["reach"])


def build_full_cost_circuit(qc, gamma, registers, Q, paths_by_clue, workspaces_by_clue, lmbda=2.0):
    B, C, OB = registers

    for clue in Q:
        cost_gate = build_cost_oracle(clue, gamma, lmbda, B, C, Q, paths_by_clue, workspaces_by_clue[clue])
        endpoint_registers = []

        for w in workspaces_by_clue[clue].values():
            endpoint_registers.extend([w["r"], w["a"], w["reach"]])
        gate_qubits = [*B, *C, *[q for reg in endpoint_registers for q in reg]]

        qc.append(cost_gate, gate_qubits)

# start with a row of Hadamards
def build_initial_state(qc, B):
    for qubit in B:
        qc.h(qubit)

# standard QAOA mixing function
def build_mixer(qc, beta, B):
    for qubit in B:
        qc.rx(2*beta, qubit)

# def build_QAOA_layer(qc, beta, gamma, lmbda, registers, Q, paths_by_clue, workspaces_by_clue):
#     B = registers[0]
#     build_full_cost_circuit(qc, gamma, registers, Q, paths_by_clue, workspaces_by_clue, lmbda)
#     build_mixer(qc, beta, B)

def build_QAOA_circuit(gammas, betas, lmbda, registers, Q, paths_by_clue):
    B, C, OB = registers

    workspaces_by_clue = allocate_all_workspaces(Q, paths_by_clue)
    qc = qs.QuantumCircuit(B, C, OB)

    add_workspace_registers(qc, workspaces_by_clue)
    build_initial_state(qc, B)

    for gamma, beta in zip(gammas, betas):
        build_full_cost_circuit(qc, gamma, registers, Q, paths_by_clue, workspaces_by_clue, lmbda)
        build_mixer(qc, beta, B)

    qc.measure(B, OB)

    return qc

def classical_component_count(clue, assignment, cells, paths_by_clue):
    reachable = set()
    for end_vertex, paths in paths_by_clue[clue].items():
        for path in paths:
            if all(isinstance(v, tuple) or assignment[cells[v]] == 1 for v in path):
                reachable.add(end_vertex)
                break
    return len(reachable)

def classical_cost(assignment, Q, cells, paths_by_clue):
    cost = 0
    for clue, nq in Q.items():
        count = classical_component_count(clue, assignment, cells, paths_by_clue)
        cost += (count - nq)**2
    return cost

def cvar(counts, energy_of, alpha, cells, qubit_of, Q, paths_by_clue):
    N = sum(counts.values())
    k = alpha * N
    tot = taken = 0.0
    for E, n in sorted((energy_of(b, cells, qubit_of, Q, paths_by_clue), n) for b, n in counts.items()):
        take = min(n, k - taken)
        tot += take * E; taken += take
        if taken >= k: break
    return tot / k

# @lru_cache(maxsize=None)
def energy_of(bstr, cells, qubit_of, Q, paths_by_clue):                       # counts key is little-endian: rightmost char = qubit 0
    bits = [int(b) for b in bstr[::-1]]
    return classical_cost({c: bits[qubit_of[c]] for c in cells}, Q, cells, paths_by_clue)

def make_objective(run_counts, energy_of, shots, alpha, log, cells, qubit_of, Q, paths_by_clue):
    def f(params):
        counts = run_counts(params, shots)
        N = sum(counts.values())
        p_valid = sum(n for b, n in counts.items() if energy_of(b, cells, qubit_of, Q, paths_by_clue) == 0) / N
        for b in counts:
            e = energy_of(b, cells, qubit_of, Q, paths_by_clue)
            if e < log["best_E"]:
                log["best_E"], log["best_bits"] = e, b
        log["history"].append((np.array(params), p_valid))
        log["evals"] += 1
        return cvar(counts, energy_of, alpha, cells, qubit_of, Q, paths_by_clue)
    return f

def decode_board(bitstring, qubit_of, board):
    bits = [int(b) for b in bitstring[::-1]]
    decoded = [row.copy() for row in board]

    for cell, i in qubit_of.items():
        r, c = cell
        if board[r][c] == 0:
            decoded[r][c] = bits[i]

    return decoded

test_boards = {
    "2x2 1" : (2,[
        [0, 2], 
        [0, -1]
    ],{}),
    "2x2 2" : (2,[
        [0, 1], 
        [-1, -1]
    ],{}),
    "2x2 3" : (2,[
        [0, 3], 
        [0, 0]
    ],{}),
    "2x2 4" : (2,[
        [0, 1], 
        [0, 0]
    ],{}),
    "2x2 5" : (2,[
        [-1, 1], 
        [0, 0]
    ],{}),
    "2x2 6" : (2,[
        [0, 2], 
        [-1, 0]
    ],{}),
    "3x3 1" : (3,[
        [5, 0, 0], 
        [0, 0, 2], 
        [0, 0, 3], 
    ],{}),
    "3x3 2" : (3,[
        [5, 0, 0], 
        [0, -1, 2], 
        [0, 0, 3], 
    ],{}),
    "4x4 1" : (4,[
        [4, -1, 2, 0], 
        [0, 0, -1, 0],
        [0, 0, -1, 2], 
        [4, 5, 0, 1], 
    ],{}),
    "4x4 2" : (4,[
        [3, -1, 3, 0], 
        [0, -1, 0, 0],
        [0, 0, -1, 3], 
        [3, 4, 0, 1], 
    ],{}),
    "4x4 3" : (4,[
        [3, 0, 3, 0], 
        [0, -1, 0, 0],
        [0, 0, -1, 3], 
        [3, 4, 0, 1], 
    ],{}),
    "4x4 4" : (4,[
        [0, 0, 4, 0],
        [4, 0, 6, 1],
        [0, 7, 0, -1],
        [1, -1, 0, 0]
    ],{}),
    "4x4 5" : (4,[
        [-1, 0, 0, 3], 
        [0, -1, -1, 0],
        [0, -1, -1, 0], 
        [4, 0, 0, 2], 
    ],{}),
    "4x4 6" : (4,[
        [0, -1, 0, 0], 
        [4, 0, 2, 2],
        [0, 0, -1, -1], 
        [0, 5, 0, -1], 
    ],{}),
    "4x4 7" : (4,[
        [0, 7, 0, 0], 
        [4, 3, 6, 0],
        [0, 0, -1, 0], 
        [0, -1, 0, 0], 
    ],{}),
    "4x4 8" : (4,[
        [0, 5, 0, 0], 
        [1, 0, 0, 0],
        [-1, 1, -1, 4], 
        [0, 0, -1, 0], 
    ],{})


    # "5x5 1" : (5,[
    #     [0, 0, 5, -1, -1],
    #     [-1, 0, 0, 0, 5],
    #     [0, 7, 5, -1, -1],
    #     [0, -1, -1, 0, 0],
    #     [-1, 0, 0, 4, 2]
    # ]),
    # "5x5 2" : (5,[
    #     [0, 0, 0, 0, 0],
    #     [2, 6, 0, 0, 2],
    #     [0, 0, -1, 2, 0],
    #     [2, 4, 0, 3, 0],
    #     [-1, 0, 2, 0, -1]
    # ]),
    # "5x5 3" : (5,[
    #     [0, 0, 15, 1, 0],
    #     [0, 15, 0, 11, -1],
    #     [0, 15, 0, 0, 0],
    #     [15, 0, 0, 0, 11],
    #     [0, 0, 11, 0, 0]
    # ]),
    # "5x5 4" : (5,[
    #     [0, 6, 0, 0, 5],
    #     [6, 0, 0, 0, 5],
    #     [0, 0, 0, 0, 0],
    #     [0, 0, 1, 0, 2],
    #     [0, 1, 0, 0, 0]
    # ]),
    # "5x5 5" : (5,[
    #     [0, 6, 0, 0, 5],
    #     [6, 0, 0, 0, 5],
    #     [0, -1, 0, 0, 0],
    #     [0, 0, 1, 0, 2],
    #     [0, 1, 0, -1, 0]
    # ]),
    # "5x5 6" : (5,[
    #     [0, 6, 0, 0, 5],
    #     [6, 0, 0, 0, 5],
    #     [-1, -1, 0, 0, 0],
    #     [-1, 0, 1, 0, 2],
    #     [0, 1, 0, -1, 0]
    # ]),
    # "5x5 7" : (5,[
    #     [0, 6, 0, 0, 5],
    #     [6, 0, 0, 0, 5],
    #     [-1, -1, 0, 0, 0],
    #     [-1, -1, 1, 0, 2],
    #     [0, 1, -1, -1, 0]
    # ]),
    # "5x5 8" : (5,[
    #     [0, 6, 0, 0, 5],
    #     [6, 0, 0, 0, 5],
    #     [-1, -1, -1, -1, 0],
    #     [-1, -1, 1, 0, 2],
    #     [0, 1, -1, -1, 0]
    # ]),
    # "6x6 1" : (6,[
    #     [0, 3, 4, 0, 3, 0],
    #     [-1, 0, 0, 6, -1, 0],
    #     [0, 0, 0, 0, 0, 4],
    #     [5, -1, 5, 7, 0, 0],
    #     [0, 0, 0, 0, 5, 0],
    #     [-1, 5, -1, 0, 6, 0]
    # ]),
    # "6x6 2" : (6,[
    #     [0, 15, 0, 4, 0, 2],
    #     [0, -1, 0, -1, 0, 6],
    #     [0, 13, 15, 0, 19, 0],
    #     [0, 0, 0, 0, -1, 0],
    #     [0, 0, 13, 17, 0, 0],
    #     [13, 0, 0, 0, 17, 4]
    # ])
}


# sampler = ibm.SamplerV2(mode=backend)
# shots = 10**3 
shots = 128

from qiskit_aer.primitives import SamplerV2 as AerSampler

sampler = AerSampler()


def make_objective(run_counts, energy_of, shots, alpha, log, cells, qubit_of, Q, paths_by_clue):
    def f(params):
        counts = run_counts(params, shots)
        N = sum(counts.values())
        p_valid = sum(n for b, n in counts.items() if energy_of(b, cells, qubit_of, Q, paths_by_clue) == 0) / N

        for b in counts:
            e = energy_of(b, cells, qubit_of, Q, paths_by_clue)

            if e < log["best_E"]:
                log["best_E"], log["best_bits"] = e, b

        log["history"].append((np.array(params), p_valid))
        log["evals"] += 1

        return cvar(counts, energy_of, alpha,cells, qubit_of, Q, paths_by_clue)

    return f

def cached_energy(ctx):
    cache = ctx.setdefault("E_cache", {})
    def E(b, *_):
        if b not in cache:
            cache[b] = energy_of(b, ctx["cells"], ctx["qubit_of"], ctx["Q"], ctx["paths_by_clue"])
        return cache[b]
    return E

def evaluate_counts(params, counts, ctx):
    log = ctx["log"]
    cells = ctx["cells"]
    qubit_of = ctx["qubit_of"]
    Q = ctx["Q"]
    paths_by_clue = ctx["paths_by_clue"]

    E = cached_energy(ctx)
    N = sum(counts.values())
    if N == 0:
        raise RuntimeError("No measurement counts were returned.")
    
    p_valid = sum(n for b, n in counts.items() if E(b) == 0) / N

    for b in counts:
        e = E(b)

        if e < log["best_E"]:
            log["best_E"] = e
            log["best_bits"] = b
            log["best_params"] = np.array(params).copy()

    log["history"].append((np.array(params), p_valid))
    log["evals"] += 1

    return cvar(counts, E, 0.25, cells, qubit_of, Q, paths_by_clue)

def run_counts_batch(sampler, contexts, parameter_sets, shots):
    assert len(contexts) == len(parameter_sets)

    for params in parameter_sets:
        assert params.ndim == 2
        assert params.shape[1] == 4

    # Prepare all PUBs without submitting anything yet.
    pubs = []

    for ctx, params in zip(contexts, parameter_sets):
        isa = ctx["isa"]

        original_order = ctx["parameter_order"]
        isa_order = list(isa.parameters)

        assert set(original_order) == set(isa_order)
        assert len(original_order) == len(isa_order)

        indices = [
            original_order.index(param)
            for param in isa_order
        ]

        ordered_params = np.asarray(params)[:, indices]
        pubs.append((isa, ordered_params))

    # Divide workloads into jobs.
    max_evals_per_job = 45

    chunks = []
    cur = []
    n = 0

    for i, ps in enumerate(parameter_sets):
        if cur and n + len(ps) > max_evals_per_job:
            chunks.append(cur)
            cur = []
            n = 0

        cur.append(i)
        n += len(ps)

    if cur:
        chunks.append(cur)

    all_counts = [None] * len(pubs)

    # Submit ONE job, wait for completion, then submit the next.
    for job_number, ch in enumerate(chunks, start=1):
        print(f"\nSubmitting job {job_number}/{len(chunks)}...", flush=True)

        job_pubs = [pubs[i] for i in ch]
        job = sampler.run(job_pubs, shots=shots)
        job_id = job.job_id()

        print(f"Job ID: {job_id}", flush=True)
        print("Waiting for job to finish...", flush=True)

        try:
            result = job.result()
            print(f"Job {job_number} completed successfully.", flush=True)
        except Exception as e:
            print(f"Job {job_number} FAILED: {job_id}")
            print("Exception:", repr(e))

            # print("\nIBM error message:")
            # try:
            #     print(job.error_message())
            # except Exception as log_error:
            #     print(log_error)

            # print("\nIBM job logs:")
            # try:
            #     print(job.logs())
            # except Exception as log_error:
            #     print(log_error)

            # print("\nJob metrics:")
            # try:
            #     print(job.metrics())
            # except Exception as log_error:
            #     print(log_error)

            # print("\nBackend properties:")
            # try:
            #     print(job.properties())
            # except Exception as log_error:
            #     print(log_error)

            raise

        for i, pub_result in zip(ch, result):
            all_counts[i] = [pub_result.data.OB.get_counts(loc=k) for k in range(len(parameter_sets[i]))]

    assert all(counts is not None for counts in all_counts)

    return all_counts

def calibrate_batch(contexts, rngs, n_grad=6, target_step=0.1, A=10, alpha_s=0.602):
    c = 0.1
    parameter_sets = []
    directions = []

    for ctx, rng in zip(contexts, rngs):
        x0 = ctx["x0"]
        d_list = []

        for _ in range(n_grad):
            d = rng.choice([-1, 1], size=len(x0))
            d_list.append(d)

        directions.append(d_list)
        params = []

        for d in d_list:
            params.append(x0 + c*d)
            params.append(x0 - c*d)

        parameter_sets.append(np.asarray(params))

    all_counts = run_counts_batch(sampler, contexts, parameter_sets, shots)
    a_values = []

    for ctx, params, counts_list, d_list in zip(contexts, parameter_sets, all_counts, directions):
        gradients = []
        for j, d in enumerate(d_list):
            f_plus = evaluate_counts(params[2*j], counts_list[2*j], ctx)
            f_minus = evaluate_counts(params[2*j+1], counts_list[2*j+1], ctx)
            g = (f_plus - f_minus) / (2*c) * d
            gradients.append(np.linalg.norm(g))

        mean_grad = np.mean(gradients)
        ac = (target_step * (A + 1)**alpha_s / max(mean_grad, 1e-6))

        a_values.append(ac)

    return a_values, c

def checkpoint(contexts, a_values, rngs, k, path="spsa_checkpoint.pkl"):
    state = {ctx["name"]: {"x": ctx["x"], "log": ctx["log"]} for ctx in contexts}
    rng_states = [rng.bit_generator.state for rng in rngs]

    with open(path, "wb") as f:
        pickle.dump({"k": k, "a_values": a_values, "state": state, "rng_states": rng_states}, f)

def spsa_batch(contexts, a_values, c, rngs, iters=50, A=10, alpha_s=0.602, gamma_s=0.101):
    active = list(range(len(contexts)))

    for k in range(iters):
        active = [i for i in active if contexts[i]["log"]["best_E"] != 0]

        if not active:
            break

        parameter_sets = []
        directions = []

        for i in active:
            ctx = contexts[i]
            x = ctx["x"]
            ak = a_values[i] / (k+1+A)**alpha_s
            ck = c / (k+1)**gamma_s
            d = rngs[i].choice([-1, 1], size=x.shape)
            directions.append((ak, ck, d))
            parameter_sets.append(np.asarray([x + ck*d,x - ck*d]))

        all_counts = run_counts_batch(sampler, [contexts[i] for i in active], parameter_sets, shots)

        for j, i in enumerate(active):
            ctx = contexts[i]
            params = parameter_sets[j]
            counts = all_counts[j]
            ak, ck, d = directions[j]

            f_plus = evaluate_counts(params[0],counts[0],ctx)
            f_minus = evaluate_counts(params[1],counts[1],ctx)

            gradient = ((f_plus - f_minus) / (2*ck)) * d
            ctx["x"] = ctx["x"] - ak*gradient

        checkpoint(contexts, a_values, rngs, k)

    return contexts

def prepare_experiment(N, BOARD, ADJ, name, seed):
    p = 2
    gam, bet = ParameterVector("g", p), ParameterVector("b", p)

    Q = {}
    S = {}
    paths_by_clue = {}
    cells = []
    qubit_of = {}

    registers = experiment_preprocessing(N, BOARD, ADJ, Q, S, paths_by_clue, cells, qubit_of)

    lmbda = 2
    qc = build_QAOA_circuit(gam, bet, lmbda, registers, Q, paths_by_clue)
    # print("\tBuilt Circuit")
    if (qc.num_qubits > backend.num_qubits):
        return {
                "status": "Qubit Error",
                "required_qubits": qc.num_qubits,
                "available_qubits": backend.num_qubits,
                "board": BOARD
            }, None

    try:
        isa = pm.run(qc)
        isa.global_phase = 0.0
        # print("\tTranspiled")
    except Exception as e:
        return {
            "status": "Transpilation Error",
            "error": str(e),
            "required_qubits": qc.num_qubits,
            "board": BOARD
        }, None

    if "OB" not in [reg.name for reg in isa.cregs]:
        return {
            "status": "Measurement Register Error",
            "registers": [reg.name for reg in isa.cregs],
            "board": BOARD
        }, None
    
    rng = np.random.default_rng(seed)

    log = {
        "best_E": np.inf,
        "best_bits": None,
        "history": [],
        "evals": 0,
        "best_params": None
    }

    x0 = np.r_[rng.uniform(0, 2*np.pi, p), rng.uniform(0, np.pi, p)]

    ctx = {
        "name": name,
        "qc" : qc,
        "isa": isa,
        "parameter_order" : list(gam) + list(bet),
        "x": x0.copy(),
        "x0": x0.copy(),
        "log": log,
        "cells": cells,
        "qubit_of": qubit_of,
        "Q": Q,
        "paths_by_clue": paths_by_clue,
        "num_qubits" : qc.num_qubits
    }

    return ctx, rng

def run_all_experiments(test_boards, on_hardware=True):
    contexts = []
    rngs = []
    skipped = {}

    seed_sequence = np.random.SeedSequence(0)
    seeds = seed_sequence.spawn(len(test_boards))

    for (name, (N, BOARD, ADJ)), seed in zip(test_boards.items(), seeds):
        print(f"Preparing {name}...")
        ctx, rng = prepare_experiment(N, BOARD, ADJ, name, seed)
        if isinstance(ctx, dict) and ctx.get("status") in ("Qubit Error", "Transpilation Error", "Measurement Register Error"):
            print(f"Skipping {name}: {ctx['status']}")

            if ctx["status"] == "Transpilation Error":
                print(ctx["error"])

            if ctx["status"] == "Qubit Error":
                print("Required", ctx["required_qubits"], "but only", ctx["available_qubits"], "qubits available")

            skipped[name] = ctx
            continue
        ctx["board"] = BOARD
        contexts.append(ctx)
        rngs.append(rng)

    if not on_hardware:
        raise NotImplementedError("Batched only works on real hardware.")

    if not contexts:
        print("No boards fit on the hardware.")
        return skipped

    print("\nCalibrating boards...")
    a_values, c = calibrate_batch(contexts,rngs)
    
    print("\nRunning batched SPSA...")
    contexts = spsa_batch(contexts, a_values, c, rngs, iters=50)

    results = {}
    for ctx in contexts:
        name = ctx["name"]
        results[name] = {
            "status": "completed",
            "log" : ctx["log"],
            "qubit_of" : ctx["qubit_of"],
            "final_params" : ctx["x"],
            "initial_params":  ctx["x0"],
            "num_qubits" : ctx["num_qubits"],
            "board" : ctx["board"],
            "qubit_of" : ctx["qubit_of"]
        }

        # print(f"\n{name}")
        # print("Best energy:", ctx["log"]["best_E"])
        # print("Best bits:", ctx["log"]["best_bits"])
        # print("Evaluations:", ctx["log"]["evals"])
    results.update(skipped)

    return results

def print_board(board):
    for x in board:
        print("\t\t|", end="")
        for y in x:
            print(" "* (3 - len(str(y))) + str(y) + " ", end="")
        print("|")

import json

def save_results(results, filename="qaoa_results.json"):

    def convert(obj):
        if isinstance(obj, dict):
            return {
                str(k) if isinstance(k, tuple) else k: convert(v)
                for k, v in obj.items()
            }

        if isinstance(obj, (list, tuple)):
            return [convert(x) for x in obj]

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, np.integer):
            return int(obj)

        if isinstance(obj, np.floating):
            return float(obj)

        if isinstance(obj, np.bool_):
            return bool(obj)

        return obj

    with open(filename, "w") as f:
        json.dump(convert(results), f, indent=4)

    print(f"Results saved to {filename}")

from qiskit.circuit import ParameterExpression

def is_vacuous(expr, trials=3):
    if not isinstance(expr, ParameterExpression) or len(expr.parameters) == 0:
        return False
    vals = {round(float(expr.bind({p: np.random.uniform(0, 2*np.pi)
                                   for p in expr.parameters})), 12)
            for _ in range(trials)}
    return len(vals) == 1

import pathlib

def build_adjacency_list(text):
    adj = {}

    for line in text:
        if not line.strip():
            continue

        info = line.strip().split(':')

        vertex = int(info[0].strip()) - 1

        neighbors = [
            int(v.strip()) - 1
            for v in info[2].split(',')
            if v.strip()
        ]

        adj[vertex] = neighbors

    return adj

def build_board(text):
    vertex_count = int(text[-1].split(':')[0])
    N = math.ceil(math.sqrt(vertex_count))
    board = [[0 for col in range(N)] for row in range(N)]
    for line in text:
        info = line.split(':')
        zero_index = int(info[0]) - 1
        row = zero_index // N
        col = zero_index - row * N
        if (info[1] == 'w'):
            board[row][col] = -1
        elif (48 <= ord(info[1][0]) and ord(info[1][0]) <= 57):
            board[row][col] = int(info[1])
        elif (info[1] == 'b'):
            board[row][col] = -2
    return N, board


def read_in_boards():
    project = pathlib.Path("/Users/josephcolangelo/Desktop/School/QCOG/project/tests")
    for item in project.iterdir():
        with open(item) as f:
            input_obj = f.read().split('\n')[:-1]
            N, board = build_board(input_obj)
            adj = build_adjacency_list(input_obj)
            test_boards[item.stem] = (N, board, adj)

# if __name__ == "__main__":
#     read_in_boards()
        
    # results = run_all_experiments(test_boards)
    # save_results(results)
    # for name, values in results.items():
    #     if values["status"] != "completed":
    #         print("Status:", values["status"])
    #         continue

    #     print("Board name", name)
    #     print("Initial Board:")
    #     print_board(values["board"])
    #     print("Final Board:")
    #     print_board(decode_board(values["log"]["best_bits"], values["qubit_of"], values["board"]))
    #     print("\n\n")

def circuit_fingerprint(isa):
    ops = isa.count_ops()

    return {
        "qubits": isa.num_qubits,
        "depth": isa.depth(),
        "size": isa.size(),
        "parameters": len(isa.parameters),
        "ops": dict(ops),
        "two_qubit_gates": sum(
            count for name, count in ops.items()
            if name in ("cx", "cz", "ecr", "cp", "rzz")
        )
    }

def workspace_diagnostics(Q, paths_by_clue, workspaces_by_clue):
    for clue in Q:
        print(f"\nClue {clue}, target {Q[clue]}")

        for end, w in workspaces_by_clue[clue].items():
            print(
                f"Endpoint {end}: "
                f"paths={len(paths_by_clue[clue][end])}, "
                f"r={len(w['r'])}, "
                f"a={len(w['a'])}, "
                f"reach={len(w['reach'])}"
            )

if __name__ == "__main__":
    read_in_boards()

    print("Board Name", "Qubit Count", "Gate Count", "Gate Count After Transpilation", "Circuit Depth", "Circuit Depth After Transpilation", sep=" "*15)

    contexts = []
    rngs = []
    skipped = {}

    seed_sequence = np.random.SeedSequence(0)
    seeds = seed_sequence.spawn(len(test_boards))

    for (name, (N, BOARD, ADJ)), seed in zip(test_boards.items(), seeds):
        # print(f"Preparing {name}...")

        # print_board(BOARD)
        print(name + " "*(25 - len(name)), end="")
          
        ctx, rng = prepare_experiment(N, BOARD, ADJ, name, seed)

        print(ctx["qc"].num_qubits, " "*(25-len(str(ctx["qc"].num_qubits))), end="")
        size = ctx["qc"].decompose(reps=2).size()
        print(size, " "*(24 - len(str(size))), end="")
        print(ctx["isa"].size(), " "*(44 - len(str(ctx["isa"].size()))), end="")
        print(ctx["qc"].depth(), " "*(27 - len(str(ctx["qc"].depth()))), end="")
        print(ctx["isa"].depth())

        # if isinstance(ctx, dict) and "status" in ctx:
        #     skipped[name] = ctx
        #     print("Skipped:", ctx["status"])
        #     if ctx["status"] == "Qubit Error":
        #         print("Required", ctx["required_qubits"], "but only", ctx["available_qubits"], "qubits available")
        #     continue

        contexts.append(ctx)
        rngs.append(rng)

    #     print(
    #         f"Prepared {name}: "
    #         f"{ctx['num_qubits']} logical qubits, "
    #         f"{len(ctx['isa'].parameters)} parameters"
    #     )
    # print()

    # for ctx in contexts:
    #     isa = ctx["isa"]
    #     name = ctx["name"]
    #     print(name, circuit_fingerprint(isa))

    # for ctx in contexts:
    #     gp = ctx["isa"].global_phase
    #     assert not isinstance(gp, ParameterExpression), ctx["name"]

    # results = run_all_experiments(test_boards)
    # for name, values in results.items():
    #     if values["status"] != "completed":
    #         print("Status:", values["status"])
    #         continue

    #     print("Board name", name)
    #     print("Initial Board:")
    #     print_board(values["board"])
    #     print("Final Board:")
    #     print_board(decode_board(values["log"]["best_bits"], values["qubit_of"], values["board"]))
    #     print("\n\n")


def physical_mapping_diagnostics(isa):
    physical_qubits = sorted({
        isa.find_bit(q).index
        for inst in isa.data
        for q in inst.qubits
    })

    print("Physical qubits used:", physical_qubits)
    print("Number of physical qubits:", len(physical_qubits))

from collections import Counter

def coupler_diagnostics(isa):
    couplers = Counter()

    for inst in isa.data:
        if inst.operation.num_qubits == 2:
            q0 = isa.find_bit(inst.qubits[0]).index
            q1 = isa.find_bit(inst.qubits[1]).index
            couplers[tuple(sorted((q0, q1)))] += 1

    print("Most frequently used couplers:")
    for coupler, count in couplers.most_common(15):
        print(coupler, count)

# import faulthandler
# if __name__ == "__main__":
#     faulthandler.enable()
#     contexts = []
#     rngs = []
#     skipped = {}

#     seed_sequence = np.random.SeedSequence(0)
#     seeds = seed_sequence.spawn(len(test_boards))

#     for (name, (N, BOARD)), seed in zip(test_boards.items(), seeds):
#         print(f"Preparing {name}...")

#         print("1. Initializing...", flush=True)

#         Q = {}
#         S = {}
#         paths_by_clue = {}
#         cells = []
#         qubit_of = {}

#         print("2. Starting preprocessing...", flush=True)

#         registers = experiment_preprocessing(
#             N, BOARD, Q, S, paths_by_clue, cells, qubit_of
#         )

#         print("3. Preprocessing complete.", flush=True)

#         p = 2
#         gam = ParameterVector("g", p)
#         bet = ParameterVector("b", p)

#         print("4. Starting circuit construction...", flush=True)

#         lmbda = 2
#         qc = build_QAOA_circuit(gam, bet, lmbda, registers, Q, paths_by_clue)

#         print("5. Circuit construction complete.", flush=True)

#         print("Qubits:", qc.num_qubits, flush=True)
#         print("Depth:", qc.depth(), flush=True)
#         print("Operations:", qc.count_ops(), flush=True)

#         print("6. Starting transpilation...", flush=True)

#         isa = pm.run(qc)

#         print("Classical registers:", [
#             (reg.name, len(reg))
#             for reg in isa.cregs
#         ])

#         print("Measurements:", sum(
#             inst.operation.name == "measure"
#             for inst in isa.data
#         ))

#         physical_mapping_diagnostics(isa)
#         coupler_diagnostics(isa)

#         print("7. Transpilation complete.", flush=True)

#         workspaces_by_clue = allocate_all_workspaces(Q, paths_by_clue)
#         workspace_diagnostics(Q, paths_by_clue, workspaces_by_clue)