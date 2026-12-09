#include <functional>
#include <cuda_runtime.h>
#include <cstdlib>
#include <set>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <climits>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;
using ticks = unsigned long long;


//=====================================================================================================
//Usage: 
//srun <executable_name> <board_name>_input.txt <total_threads> <threads_per_block> <print_mode>
//print_mode is 0 if you don't want solution format printed to terminal and 1 if you do
//output writes to: <board_name>_output.txt
//usually run 8192 256 from total_threads and <threads_per_block

//to run the bash script simply use ./bash_solver.sh and it solves all the boards
//***NOTE: Make sure the directories have the proper names input_boards and output_boards!!!***
//***NOTE: Make sure all input files have the format <board_name>_input.txt!!***


//=====================================================================================================
//timing function to use on AIMOS architecture from parallel programming
static __inline__ ticks getticks(void)
{
  unsigned int tbl, tbu0, tbu1;

  do {
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu0));
    __asm__ __volatile__ ("mftb %0" : "=r"(tbl));
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu1));
  } while (tbu0 != tbu1);

  return (((unsigned long long)tbu0) << 32) | tbl;
}


// ====================================================================================================
// Basic error handling

void fail(const string& message) {
    cerr << message << '\n';
    exit(1);
}

#define CK(x) do {                                     \
    cudaError_t e = (x);                               \
    if (e != cudaSuccess) fail(cudaGetErrorString(e));  \
} while (0)


// ====================================================================================================
// Data structure for the board for the input/ouput

struct Row {
    string id;
    string assignment;
    string edges;
    string tail;
};

struct Board {
    vector<Row> rows;

    //clue values and indices of numbered nodes
    vector<int> clue;
    vector<int> cn;

    //indices of unknown nodes
    vector<int> vars;

    //compressed Sparse Row graph representation 
    vector<int> off{0};
    vector<int> adj;

    //the total amount of edges in the board
    int board_edges;

    //converting node type for the solver
    // -1 = unknown
    //  0 = white (including numbered nodes)
    //  1 = black
    vector<signed char> initial;
};


// ==================================================================================================
// Cuda memory management for the solver

template<class T>
struct Device {

    T* p = nullptr;

    explicit Device(size_t n) {

        if (n > numeric_limits<size_t>::max() / sizeof(T))
            exit(1);

        CK(cudaMalloc(
            (void**)&p,
            max(size_t(1), n) * sizeof(T)
        ));
    }

    ~Device() {
        if (p)
            cudaFree(p);
    }

    Device(const Device&) = delete;

    void upload(const vector<T>& v) {

        if (!v.empty()) {

            CK(cudaMemcpy(
                p,
                v.data(),
                v.size() * sizeof(T),
                cudaMemcpyHostToDevice
            ));
        }
    }
};


// ==============================================================================================
// Basic helper functions

string trim(string s) {

    auto a = s.find_first_not_of(" \t\r\n");

    if (a == string::npos)
        return "";

    return s.substr(
        a,
        s.find_last_not_of(" \t\r\n") - a + 1
    );
}


// Read the PowerPC time-base frequency.
// This is different from the CPU clock frequency.

double tickFrequency() {

#if defined(__powerpc__) || defined(__powerpc64__)

    ifstream cpu("/proc/cpuinfo");
    string line;

    while (getline(cpu, line)) {

        auto colon = line.find(':');

        if (colon != string::npos &&
            trim(line.substr(0, colon)) == "timebase") {

            double hz = stod(line.substr(colon + 1));

            if (hz > 0)
                return hz;
        }
    }

    fail("Cannot read PowerPC timebase frequency from /proc/cpuinfo");
    return 0;

#else

    return 1e9;

#endif
}


// ====================================================================================================
// Board input preprocessing

Board preprocess(const string& filename) {

    Board board;

    ifstream in(filename);

    if (!in)
        fail("Cannot open input file");

    auto& rows = board.rows;

    unordered_map<string, int> ids;
    string line;

    //reads each node and preserve its original metadata
    while (getline(in, line)) {

        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        if (trim(line).empty())
            continue;

        size_t a = line.find(':');

        size_t b = a == string::npos
            ? a : line.find(':', a + 1);

        size_t c = b == string::npos
            ? b : line.find(':', b + 1);

        if (c == string::npos ||
            line.find(':', c + 1) == string::npos)
            fail("Expected five fields: " + line);

        Row r {
            line.substr(0, a),
            line.substr(a + 1, b - a - 1),
            line.substr(b + 1, c - b - 1),
            line.substr(c + 1)
        };

        string id = trim(r.id);

        if (id.empty() || ids.count(id))
            fail("Empty or duplicate node ID");

        if (rows.size() >= INT_MAX)
            fail("Too many nodes");

        ids[id] = (int)rows.size();

        rows.push_back(r);

        //adds to the total amount of edges in the board
        board.board_edges++;
        for(int i  = 0; i < r.edges.size()-1; i++){
            if(r.edges[i] == ','){
                board.board_edges++;
            }
        }
    }
    

    int n = (int)rows.size();

    if (!n)
        fail("Empty graph");

    vector<vector<int>> g(n);

    auto& clue = board.clue;
    auto& cn = board.cn;
    auto& vars = board.vars;
    auto& off = board.off;
    auto& adj = board.adj;
    auto& initial = board.initial;

    clue.resize(n);
    initial.resize(n);

    //interprets assignments and construct adjacency lists
    for (int i = 0; i < n; ++i) {

        string a = trim(rows[i].assignment);

        if (a == "*") {

            initial[i] = -1;
            vars.push_back(i);
        }
        else if (a == "b") {

            initial[i] = 1;
        }
        else if (a != "w") {

            auto x = stoull(a);

            if (!x || x > INT_MAX)
                fail("Invalid clue");

            clue[i] = (int)x;
            cn.push_back(i);
        }

        stringstream ss(rows[i].edges);
        string token;

        while (getline(ss, token, ',')) {

            token = trim(token);

            if (token.empty())
                fail("Empty neighbor ID");

            auto it = ids.find(token);

            if (it == ids.end())
                fail("Unknown neighbor: " + token);

            // Treat the graph as undirected.
            if (it->second != i) {

                g[i].push_back(it->second);
                g[it->second].push_back(i);
            }
        }
    }

    //converts adjacency lists into the correct format
    for (auto& v : g) {

        sort(v.begin(), v.end());

        v.erase(
            unique(v.begin(), v.end()),
            v.end()
        );

        if (v.size() > size_t(INT_MAX) - adj.size())
            fail("Too many edges");

        adj.insert(
            adj.end(),
            v.begin(),
            v.end()
        );

        off.push_back((int)adj.size());
    }

    //prioritizes unknown nodes adjacent to clues
    //breaks ties using node degree

    vector<int> score(n);

    for (int v : vars) {

        for (int u : g[v]) {

            score[v] += clue[u] > 0;
        }
    }

    sort(
        vars.begin(),
        vars.end(),
        [&](int a, int b) {

            if (score[a] != score[b])
                return score[a] > score[b];

            if (g[a].size() != g[b].size())
                return g[a].size() > g[b].size();

            return a < b;
        }
    );

    return board;
}




// =================================================================================================
// GPU connected-component function

// Identify connected components using BFS.

// possible = false:
//     Only currently black nodes are included.

// possible = true:
//     Both black and unknown nodes are included.

// Including unknown nodes allows the solver to determine
// the maximum possible area that an island could reach.

__device__ void components(
    int n,
    const int* off,
    const int* adj,
    const signed char* s,
    int* label,
    int* sizes,
    int* queue,
    bool possible
) {

    //initially no nodes belong to a component
    for (int i = 0; i < n; ++i)
        label[i] = -1;

    for (int i = 0; i < n; ++i) {

        if (label[i] >= 0 ||
            (possible ? s[i] == 0 : s[i] != 1))
            continue;

        int head = 0;
        int tail = 1;

        queue[0] = i;
        label[i] = i;

        //breadth-first searches
        while (head < tail) {

            int v = queue[head++];

            for (int j = off[v];
                 j < off[v + 1]; ++j) {

                int u = adj[j];

                if (label[u] < 0 &&
                    (possible ? s[u] != 0 : s[u] == 1)) {

                    label[u] = i;
                    queue[tail++] = u;
                }
            }
        }

        //the number of visited nodes is the island area
        sizes[i] = tail;
    }
}


// ======================================================================================================
// GPU constraint checking and pruning

// Classical Kurotto rule:

// The combined area of all distinct black islands touching
// a numbered node must equal the value of that node.

// For a partial board:

// lower bound <= clue <= upper bound

// Lower bound: currently connected black area.
// Upper bound: maximum potentially connected black area.

__device__ bool feasible(
    int n,
    const int* off,
    const int* adj,
    const int* clue,
    const int* cn,
    int nc,
    const signed char* s,
    int* label,
    int* sizes,
    int* queue,
    int* seen,
    bool complete
) {

    //finds all currently black islands
    components(
        n, off, adj, s,
        label, sizes, queue, false
    );

    for (int i = 0; i < n; ++i)
        seen[i] = -1;

    //checks the lower bound for every numbered node
    for (int k = 0; k < nc; ++k) {

        int v = cn[k];
        int sum = 0;

        for (int j = off[v];
             j < off[v + 1]; ++j) {

            int r = label[adj[j]];

            // Count each distinct island only once.
            if (r >= 0 && seen[r] != k) {

                seen[r] = k;

                sum += sizes[r];
            }
        }

        //complete boards require exact equality
        //partial boards cannot exceed the clue because currently black islands can only grow

        if (complete
            ? sum != clue[v]
            : sum > clue[v])
            return false;
    }

    //a complete board satisfying every clue is valid.
    if (complete)
        return true;

    //include unknown nodes to calculate the upper bound
    components(
        n, off, adj, s,
        label, sizes, queue, true
    );

    for (int i = 0; i < n; ++i)
        seen[i] = -1;

    //check the upper bound for every numbered node
    for (int k = 0; k < nc; ++k) {

        int v = cn[k];
        int sum = 0;

        for (int j = off[v];
             j < off[v + 1]; ++j) {

            int r = label[adj[j]];

            if (r >= 0 && seen[r] != k) {

                seen[r] = k;

                sum += sizes[r];
            }
        }

        // Even if every reachable unknown becomes black this clue cannot be satisfied

        if (sum < clue[v])
            return false;
    }

    return true;
}


// ======================================================================================================
// Parallel solver kernel

__global__ void solve(
    int n,
    const int* off,
    const int* adj,
    const int* clue,
    const int* cn,
    int nc,
    const signed char* initial,
    const int* vars,
    int m,
    int prefix,
    unsigned long long tasks,
    unsigned long long workers,
    signed char* states,
    int* scratch,
    unsigned long long* next,
    int* found,
    signed char* answer
) {

    //calculate global thread ID
    unsigned long long tid =
        (unsigned long long)blockIdx.x *
        blockDim.x + threadIdx.x;

    if (tid >= workers)
        return;

    //each worker has its own board state and BFS workspace

    signed char* s = states + tid * n;

    int* label = scratch + tid * (4ULL * n);
    int* sizes = label + n;
    int* queue = sizes + n;
    int* seen = queue + n;

    //continue obtaining tasks until a solution is found or all search tasks have been exhausted.

    while (!atomicAdd(found, 0)) {

        //dynamically obtain an independent search task
        unsigned long long task =
            atomicAdd(next, 1ULL);

        if (task >= tasks)
            return;

        //initialize this worker's board
        for (int i = 0; i < n; ++i)
            s[i] = initial[i];

        //assigns the search prefix using the task number
        for (int i = 0; i < prefix; ++i)
            s[vars[i]] = (task >> i) & 1ULL;

        int depth = prefix;

        //iterative depth-first backtracking
        while (!atomicAdd(found, 0)) {

            bool ok = feasible(
                n,
                off,
                adj,
                clue,
                cn,
                nc,
                s,
                label,
                sizes,
                queue,
                seen,
                depth == m
            );

            //a complete valid solution was found
            if (ok && depth == m) {

                //only the first successful worker is allowed to write the solution

                if (atomicCAS(found, 0, 1) == 0) {

                    for (int i = 0; i < n; ++i)
                        answer[i] = s[i];
                }

                return;
            }

            //continue down the search tree and try white before black

            if (ok) {

                s[vars[depth++]] = 0;
                continue;
            }

            //backtrack through exhausted black branches

            while (depth > prefix &&
                   s[vars[depth - 1]] == 1) {

                s[vars[--depth]] = -1;
            }

            //this search task is exhausted
            if (depth == prefix)
                break;

            //switches the most recent white node to black
            s[vars[depth - 1]] = 1;
        }
    }
}



// =========================================================================================
//classical CPU solution validation


bool validate(
    const Board& b,
    const vector<signed char>& result
) {

    int n = b.rows.size();

    vector<int> label(n, -1);
    vector<int> sizes;

    //check that every node is assigned and that all preassigned nodes remain unchanged

    for (int i = 0; i < n; ++i) {

        if (result[i] != 0 && result[i] != 1)
            return false;

        if (b.initial[i] != -1 &&
            result[i] != b.initial[i])
            return false;
    }

    //find all black connected components
    for (int i = 0; i < n; ++i) {

        if (result[i] != 1 || label[i] != -1)
            continue;

        int id = sizes.size();

        vector<int> queue{i};

        label[i] = id;

        //sequential breadth-first search
        for (size_t j = 0; j < queue.size(); ++j) {

            int v = queue[j];

            for (int k = b.off[v];
                 k < b.off[v + 1]; ++k) {

                int u = b.adj[k];

                if (result[u] == 1 &&
                    label[u] == -1) {

                    label[u] = id;
                    queue.push_back(u);
                }
            }
        }

        //store the area of the island
        sizes.push_back(queue.size());
    }

    //iterate through every numbered node
    for (int v : b.cn) {

        set<int> touched;

        //determines which distinct islands touch this clue
        for (int k = b.off[v];
             k < b.off[v + 1]; ++k) {

            int id = label[b.adj[k]];

            if (id >= 0)
                touched.insert(id);
        }

        //sum the areas of all distinct touching islands
        int sum = 0;

        for (int id : touched)
            sum += sizes[id];

        //classical Kurotto constraint for touching ilands
        if (sum != b.clue[v])
            return false;
    }

    return true;
}


// ======================================================================================
//generates output filename based on input

string outputName(const string& input) {

    const string suffix = "_input.txt";

    if (input.size() < suffix.size() ||
        input.substr(input.size() - suffix.size()) != suffix)
        fail("Expected <board_name>_input.txt");

    return "output_boards/" + input.substr(
        0,
        input.size() - suffix.size()
    ) + "_output.txt";
}


// ========================================================================================
//print and write solved board to the output file

void writeBoard(
    const Board& b,
    const vector<signed char>& result,
    const string& filename,
    int print_mode
) {

    ofstream out(filename);

    if (!out)
        fail("Cannot open output file");

    for (size_t i = 0; i < b.rows.size(); ++i) {

        const Row& r = b.rows[i];

        //preserves numbered nodes and replace other assignments with b or w

        string assignment =
            b.clue[i]
            ? r.assignment
            : (result[i] == 1 ? "b" : "w");

        //preserves node ID, adjacency list, coordinates, and all extra metadata

        string line =
            r.id + ":" +
            assignment + ":" +
            r.edges + ":" +
            r.tail;

        //doesn't print to terminal if print mode if off
        if(print_mode == 1){
            cout << line << '\n';
        }
        

        //writes identical row to output file
        out << line << '\n';
    }

    out.close();

    if (!out)
        fail("Output write failed");
}


// ===================================================================================
// Main

int main(int argc, char** argv) {

    //command line argument check
    if (argc < 2 || argc > 5) {

        cerr << "Usage: kurotto board_input.txt "
             << "[threads=4096] [block=128]\n";

        return 1;
    }

    //reads the command-line arguments

    int print_mode = stoi(argv[4]);

    unsigned long long requested =
        argc > 2 ? stoull(argv[2]) : 4096;

    unsigned block =
        argc > 3 ? stoul(argv[3]) : 128;

    if (!requested || !block || block > 1024)
        fail("Invalid launch configuration");

    double hz = tickFrequency();


    // --------------------------------------------------------
    //preprocesses the input board 

    string input_path = "input_boards/" + string(argv[1]);
    Board b = preprocess(input_path);

    string output = outputName(argv[1]);

    int n = b.rows.size();
    int m = b.vars.size();
    int prefix = 0;


    //generates approximately eight tasks per worker
    while (prefix < min(m, 62) &&
           (1ULL << prefix) / 8 < requested)
        ++prefix;

    unsigned long long tasks = 1ULL << prefix;

    unsigned long long workers =
        min(requested, tasks);

    unsigned blocks =
        (workers + block - 1) / block;


    // --------------------------------------------------------
    //allocates the GPUs memory

    Device<int> off(b.off.size());
    Device<int> adj(b.adj.size());
    Device<int> clue(n);
    Device<int> cn(b.cn.size());
    Device<int> vars(m);

    Device<int> scratch(workers * 4ULL * n);
    Device<int> found(1);

    Device<signed char> initial(n);
    Device<signed char> states(workers * n);
    Device<signed char> answer(n);

    Device<unsigned long long> next(1);


    // --------------------------------------------------------
    //transfers the input board to the GPU

    off.upload(b.off);
    adj.upload(b.adj);
    clue.upload(b.clue);
    cn.upload(b.cn);
    vars.upload(b.vars);
    initial.upload(b.initial);

    CK(cudaMemset(found.p, 0, sizeof(int)));

    CK(cudaMemset(
        next.p,
        0,
        sizeof(unsigned long long)
    ));

    CK(cudaDeviceSynchronize());


    //starts the parallel timer
    ticks parallelStart = getticks();

    // launchs the parallel solver kernel
    solve<<<blocks, block>>>(
        n,
        off.p,
        adj.p,
        clue.p,
        cn.p,
        b.cn.size(),
        initial.p,
        vars.p,
        m,
        prefix,
        tasks,
        workers,
        states.p,
        scratch.p,
        next.p,
        found.p,
        answer.p
    );

    CK(cudaGetLastError());

    //waits until all GPU workers have terminated
    CK(cudaDeviceSynchronize());

    //ends the parallel timer
    ticks parallelEnd = getticks();
    double parallelSeconds = (double)(parallelEnd - parallelStart) / (double)512000000.0;


    // --------------------------------------------------------
    //retrieves the solution from GPU
    int solved;

    CK(cudaMemcpy(
        &solved,
        found.p,
        sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    vector<signed char> result(n);

    if (solved) {

        CK(cudaMemcpy(
            result.data(),
            answer.p,
            n * sizeof(signed char),
            cudaMemcpyDeviceToHost
        ));
    }


    // --------------------------------------------------------
    //validates the solution board classically

    bool valid =
        solved && validate(b, result);

    cout << "CPU board validation: "
         << (valid ? "PASS" :
             solved ? "FAIL" : "No solution")
         << '\n';


    //---------------------------------------------------------
    //prints the parallel runtime and the board's stats
    cout << "Number of nodes: "
         << n
         << '\n';

    cout << "Number of clues: "
         << n - m
         << '\n';

    cout << "Number of edges: "
         << b.board_edges
         << '\n';

    cout << "Number of unknowns: "
         << m
         << '\n';

    cout << "Parallel runtime (s): "
         << parallelSeconds
         << '\n';

    // --------------------------------------------------------
    //prints and writes solved board

    if (valid)
        writeBoard(b, result, output, print_mode);

    return valid ? 0 : solved ? 1 : 2;
}