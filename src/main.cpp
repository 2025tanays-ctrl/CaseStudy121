#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace std;

struct Graph {
    int vertexCount = 0;
    vector<vector<int>> adjacency;

    explicit Graph(int n = 0) : vertexCount(n), adjacency(n) {}

    bool addEdge(int u, int v) {
        if (u < 0 || v < 0 || u >= vertexCount || v >= vertexCount || u == v) {
            return false;
        }
        // Duplicate edges are ignored.
        auto &a = adjacency[u];
        auto &b = adjacency[v];
        if (find(a.begin(), a.end(), v) != a.end()) return true;
        a.push_back(v);
        b.push_back(u);
        return true;
    }

    long long edgeCount() const {
        long long degreeSum = 0;
        for (const auto &neighbors : adjacency) degreeSum += (long long)neighbors.size();
        return degreeSum / 2;
    }
};

struct Facility {
    int vertex;
    bool open;
};

struct OperationCounts {
    uint64_t queuePushes = 0;
    uint64_t vertexPops = 0;
    uint64_t edgeExaminations = 0;
};

struct BFSResult {
    vector<int> distance;
    OperationCounts operations;
};

bool validateFacilities(int n, const vector<Facility>& facilities, string &error) {
    for (const auto &f : facilities) {
        if (f.vertex < 0 || f.vertex >= n) {
            error = "Facility vertex ID is outside the valid range.";
            return false;
        }
    }
    return true;
}

vector<int> getOpenFacilities(int n, const vector<Facility>& facilities) {
    vector<int> sources;
    vector<bool> seen(n, false);
    for (const auto &f : facilities) {
        if (f.open && !seen[f.vertex]) {
            sources.push_back(f.vertex);
            seen[f.vertex] = true;
        }
    }
    return sources;
}

// Primary algorithm: all open facilities enter one queue at distance 0.
BFSResult multiSourceBFS(const Graph& graph, const vector<Facility>& facilities) {
    BFSResult result;
    result.distance.assign(graph.vertexCount, -1);
    queue<int> q;

    for (int source : getOpenFacilities(graph.vertexCount, facilities)) {
        result.distance[source] = 0;
        q.push(source);
        result.operations.queuePushes++;
    }

    while (!q.empty()) {
        int u = q.front();
        q.pop();
        result.operations.vertexPops++;

        for (int v : graph.adjacency[u]) {
            result.operations.edgeExaminations++;
            if (result.distance[v] == -1) {
                result.distance[v] = result.distance[u] + 1;
                q.push(v);
                result.operations.queuePushes++;
            }
        }
    }
    return result;
}

// Baseline: run a fresh BFS from each open facility and keep the minimum.
BFSResult repeatedSingleSourceBFS(const Graph& graph, const vector<Facility>& facilities) {
    BFSResult result;
    result.distance.assign(graph.vertexCount, -1);
    const vector<int> sources = getOpenFacilities(graph.vertexCount, facilities);

    for (int source : sources) {
        vector<int> localDistance(graph.vertexCount, -1);
        queue<int> q;
        localDistance[source] = 0;
        q.push(source);
        result.operations.queuePushes++;

        while (!q.empty()) {
            int u = q.front();
            q.pop();
            result.operations.vertexPops++;

            for (int v : graph.adjacency[u]) {
                result.operations.edgeExaminations++;
                if (localDistance[v] == -1) {
                    localDistance[v] = localDistance[u] + 1;
                    q.push(v);
                    result.operations.queuePushes++;
                }
            }
        }

        for (int v = 0; v < graph.vertexCount; ++v) {
            if (localDistance[v] != -1 &&
                (result.distance[v] == -1 || localDistance[v] < result.distance[v])) {
                result.distance[v] = localDistance[v];
            }
        }
    }
    return result;
}

// Independent small-graph oracle: Floyd-Warshall, then minimum distance to any open facility.
vector<int> floydWarshallOracle(const Graph& graph, const vector<Facility>& facilities) {
    const int n = graph.vertexCount;
    const int INF = INT_MAX / 4;
    vector<vector<int>> d(n, vector<int>(n, INF));
    for (int i = 0; i < n; ++i) d[i][i] = 0;
    for (int u = 0; u < n; ++u)
        for (int v : graph.adjacency[u]) d[u][v] = 1;

    for (int k = 0; k < n; ++k)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (d[i][k] < INF && d[k][j] < INF)
                    d[i][j] = min(d[i][j], d[i][k] + d[k][j]);

    vector<int> answer(n, -1);
    vector<int> sources = getOpenFacilities(n, facilities);
    for (int v = 0; v < n; ++v) {
        int best = INF;
        for (int s : sources) best = min(best, d[v][s]);
        if (best < INF) answer[v] = best;
    }
    return answer;
}

bool sameDistances(const vector<int>& a, const vector<int>& b) {
    return a == b;
}

void printDistances(const vector<int>& distances) {
    for (int i = 0; i < (int)distances.size(); ++i) {
        cout << "Neighborhood " << i << ": ";
        if (distances[i] == -1) cout << "unreachable (-1)\n";
        else cout << distances[i] << '\n';
    }
}

Graph generateRandomGraph(int n, int m, uint32_t seed) {
    Graph graph(n);
    if (n <= 1) return graph;
    const long long maxEdges = 1LL * n * (n - 1) / 2;
    m = (int)min<long long>(m, maxEdges);

    // A chain ensures the generated graph is connected when m >= n - 1.
    set<pair<int,int>> used;
    for (int i = 0; i + 1 < n && (int)used.size() < m; ++i) {
        used.insert({i, i + 1});
        graph.addEdge(i, i + 1);
    }

    mt19937 rng(seed);
    uniform_int_distribution<int> pick(0, n - 1);
    while ((int)used.size() < m) {
        int u = pick(rng), v = pick(rng);
        if (u == v) continue;
        if (u > v) swap(u, v);
        if (used.insert({u, v}).second) graph.addEdge(u, v);
    }
    return graph;
}

vector<Facility> generateFacilities(int n, int k, uint32_t seed) {
    vector<int> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = i;
    mt19937 rng(seed);
    shuffle(ids.begin(), ids.end(), rng);
    k = max(0, min(k, n));
    vector<Facility> facilities;
    for (int i = 0; i < k; ++i) facilities.push_back({ids[i], true});
    return facilities;
}

double median(vector<double> values) {
    sort(values.begin(), values.end());
    if (values.empty()) return 0.0;
    size_t mid = values.size() / 2;
    if (values.size() % 2) return values[mid];
    return (values[mid - 1] + values[mid]) / 2.0;
}

void runBenchmarks(const string& outputPath = "benchmarks/raw_results.csv") {
    struct Config { int n, m, k; };
    const vector<Config> configs = {
        {100, 200, 2},
        {500, 1000, 5},
        {1000, 2500, 10},
        {5000, 12000, 25},
        {10000, 25000, 50},
        {20000, 50000, 100}
    };
    const int repetitions = 5;
    ofstream out(outputPath);
    if (!out) {
        cerr << "Could not open benchmark output: " << outputPath << '\n';
        return;
    }
    out << "vertices,edges,facilities,algorithm,run,runtime_ms,queue_pushes,vertex_pops,edge_examinations,correctness\n";

    cout << "\nBenchmarking (5 runs per algorithm/configuration)...\n";
    cout << left << setw(9) << "Vertices" << setw(10) << "Edges"
         << setw(12) << "Facilities" << setw(18) << "Multi median(ms)"
         << setw(20) << "Repeated median(ms)" << "Correct\n";

    for (size_t ci = 0; ci < configs.size(); ++ci) {
        const auto cfg = configs[ci];
        Graph graph = generateRandomGraph(cfg.n, cfg.m, 1212026u + (uint32_t)ci);
        vector<Facility> facilities = generateFacilities(cfg.n, cfg.k, 991u + (uint32_t)ci);

        BFSResult expected = multiSourceBFS(graph, facilities);
        vector<double> multiTimes, repeatedTimes;
        bool allCorrect = true;

        for (int run = 1; run <= repetitions; ++run) {
            BFSResult result;
            auto start = chrono::steady_clock::now();
            result = multiSourceBFS(graph, facilities);
            auto stop = chrono::steady_clock::now();
            double ms = chrono::duration<double, milli>(stop - start).count();
            multiTimes.push_back(ms);
            bool correct = sameDistances(result.distance, expected.distance);
            allCorrect = allCorrect && correct;
            out << cfg.n << ',' << cfg.m << ',' << cfg.k << ",multi_source," << run << ','
                << fixed << setprecision(6) << ms << ','
                << result.operations.queuePushes << ',' << result.operations.vertexPops << ','
                << result.operations.edgeExaminations << ',' << (correct ? "PASS" : "FAIL") << '\n';

            start = chrono::steady_clock::now();
            result = repeatedSingleSourceBFS(graph, facilities);
            stop = chrono::steady_clock::now();
            ms = chrono::duration<double, milli>(stop - start).count();
            repeatedTimes.push_back(ms);
            correct = sameDistances(result.distance, expected.distance);
            allCorrect = allCorrect && correct;
            out << cfg.n << ',' << cfg.m << ',' << cfg.k << ",repeated_single_source," << run << ','
                << fixed << setprecision(6) << ms << ','
                << result.operations.queuePushes << ',' << result.operations.vertexPops << ','
                << result.operations.edgeExaminations << ',' << (correct ? "PASS" : "FAIL") << '\n';
        }

        cout << left << setw(9) << cfg.n << setw(10) << cfg.m << setw(12) << cfg.k
             << setw(18) << fixed << setprecision(3) << median(multiTimes)
             << setw(20) << median(repeatedTimes) << (allCorrect ? "PASS" : "FAIL") << '\n';
    }
    cout << "\nRaw measurements saved to: " << outputPath << '\n';
}

struct TestCase {
    string name;
    Graph graph;
    vector<Facility> facilities;
    vector<int> expected;
};

vector<TestCase> buildTests() {
    vector<TestCase> tests;

    {
        Graph g(6);
        g.addEdge(0,1); g.addEdge(1,2); g.addEdge(2,3); g.addEdge(3,4); g.addEdge(4,5);
        tests.push_back({"Normal connected graph", g, {{0,true}}, {0,1,2,3,4,5}});
    }
    {
        Graph g(5);
        g.addEdge(0,1); g.addEdge(1,2); g.addEdge(2,3);
        tests.push_back({"Multiple facilities", g, {{0,true},{3,true}}, {0,1,1,0,-1}});
    }
    {
        Graph g(4);
        g.addEdge(0,1); g.addEdge(2,3);
        tests.push_back({"No facilities", g, {}, {-1,-1,-1,-1}});
    }
    {
        Graph g(4);
        g.addEdge(0,1); g.addEdge(1,2); g.addEdge(2,3);
        tests.push_back({"All facilities closed", g, {{0,false},{3,false}}, {-1,-1,-1,-1}});
    }
    {
        Graph g(6);
        g.addEdge(0,1); g.addEdge(1,2); g.addEdge(3,4);
        tests.push_back({"Disconnected graph", g, {{0,true}}, {0,1,2,-1,-1,-1}});
    }
    {
        Graph g(5);
        g.addEdge(0,2); g.addEdge(1,2); g.addEdge(2,3); g.addEdge(3,4);
        tests.push_back({"Equal-distance facilities", g, {{0,true},{1,true}}, {0,0,1,2,3}});
    }
    {
        Graph g(3);
        tests.push_back({"Isolated vertices", g, {{1,true}}, {-1,0,-1}});
    }
    {
        Graph g(1);
        tests.push_back({"Single vertex facility", g, {{0,true}}, {0}});
    }
    {
        Graph g(4);
        g.addEdge(0,1); g.addEdge(1,2);
        tests.push_back({"Zero-edge reachability", g, {{3,true}}, {-1,-1,-1,0}});
    }
    {
        Graph g(4);
        g.addEdge(0,1); g.addEdge(1,2); g.addEdge(2,3);
        tests.push_back({"Closed facility excluded", g, {{0,false},{3,true}}, {3,2,1,0}});
    }
    {
        Graph g(4);
        g.addEdge(0,1); g.addEdge(1,2); g.addEdge(2,3);
        tests.push_back({"Duplicate facility IDs", g, {{1,true},{1,true}}, {1,0,1,2}});
    }
    return tests;
}

void runAutomatedTests() {
    auto tests = buildTests();
    int passed = 0;
    cout << "\nAutomated correctness tests\n";
    cout << "---------------------------\n";
    for (const auto &test : tests) {
        BFSResult multi = multiSourceBFS(test.graph, test.facilities);
        BFSResult repeated = repeatedSingleSourceBFS(test.graph, test.facilities);
        vector<int> oracle = floydWarshallOracle(test.graph, test.facilities);

        bool expectedOK = multi.distance == test.expected;
        bool algorithmsAgree = multi.distance == repeated.distance;
        bool oracleOK = multi.distance == oracle;
        bool ok = expectedOK && algorithmsAgree && oracleOK;
        cout << (ok ? "[PASS] " : "[FAIL] ") << test.name << '\n';
        if (!ok) {
            cout << "  Expected: ";
            for (int x : test.expected) cout << x << ' ';
            cout << "\n  Multi:    ";
            for (int x : multi.distance) cout << x << ' ';
            cout << "\n  Repeated: ";
            for (int x : repeated.distance) cout << x << ' ';
            cout << "\n  Oracle:   ";
            for (int x : oracle) cout << x << ' ';
            cout << '\n';
        }
        if (ok) ++passed;
    }
    cout << "\nResult: " << passed << '/' << tests.size() << " tests passed.\n";
}

bool readCustomGraph(Graph &graph, vector<Facility> &facilities) {
    int n, m;
    cout << "Enter number of vertices and edges (V E): ";
    if (!(cin >> n >> m) || n < 0 || m < 0) {
        cout << "Invalid V or E.\n";
        cin.clear(); cin.ignore(numeric_limits<streamsize>::max(), '\n');
        return false;
    }
    graph = Graph(n);
    cout << "Enter " << m << " undirected edges (u v), using IDs 0 to " << n - 1 << ":\n";
    for (int i = 0; i < m; ++i) {
        int u, v;
        if (!(cin >> u >> v) || !graph.addEdge(u, v)) {
            cout << "Invalid edge at row " << i + 1 << ". Self-loops and invalid IDs are rejected.\n";
            cin.clear(); cin.ignore(numeric_limits<streamsize>::max(), '\n');
            return false;
        }
    }
    int f;
    cout << "Enter number of facilities: ";
    if (!(cin >> f) || f < 0) {
        cout << "Invalid facility count.\n";
        cin.clear(); cin.ignore(numeric_limits<streamsize>::max(), '\n');
        return false;
    }
    facilities.clear();
    cout << "Enter each facility as: vertex_id status (1=open, 0=closed):\n";
    for (int i = 0; i < f; ++i) {
        int id, status;
        if (!(cin >> id >> status) || id < 0 || id >= n || (status != 0 && status != 1)) {
            cout << "Invalid facility entry.\n";
            cin.clear(); cin.ignore(numeric_limits<streamsize>::max(), '\n');
            return false;
        }
        facilities.push_back({id, status == 1});
    }
    return true;
}

void runCustomAlgorithm(bool runMulti) {
    Graph graph;
    vector<Facility> facilities;
    if (!readCustomGraph(graph, facilities)) return;
    BFSResult result = runMulti ? multiSourceBFS(graph, facilities)
                                : repeatedSingleSourceBFS(graph, facilities);
    cout << "\n" << (runMulti ? "Multi-Source BFS" : "Repeated Single-Source BFS") << " distances:\n";
    printDistances(result.distance);
    cout << "Operations: queue pushes=" << result.operations.queuePushes
         << ", vertex pops=" << result.operations.vertexPops
         << ", edge examinations=" << result.operations.edgeExaminations << '\n';
}

void compareCustomGraph() {
    Graph graph;
    vector<Facility> facilities;
    if (!readCustomGraph(graph, facilities)) return;
    BFSResult multi = multiSourceBFS(graph, facilities);
    BFSResult repeated = repeatedSingleSourceBFS(graph, facilities);
    cout << "\nMulti-Source BFS:\n";
    printDistances(multi.distance);
    cout << "\nRepeated Single-Source BFS:\n";
    printDistances(repeated.distance);
    cout << "\nComparison: " << (multi.distance == repeated.distance ? "MATCH" : "MISMATCH") << '\n';
}

int main() {
    while (true) {
        cout << "\n============================================\n";
        cout << " CASE STUDY 121: EMERGENCY FACILITY DISTANCE\n";
        cout << "============================================\n";
        cout << "1. Run Multi-Source BFS on a custom graph\n";
        cout << "2. Run Repeated Single-Source BFS on a custom graph\n";
        cout << "3. Compare both algorithms on a custom graph\n";
        cout << "4. Run automated correctness tests\n";
        cout << "5. Run performance benchmarks\n";
        cout << "6. Exit\n";
        cout << "Choose an option: ";

        int choice;
        if (!(cin >> choice)) {
            if (cin.eof()) break;
            cout << "Invalid menu input.\n";
            cin.clear();
            cin.ignore(numeric_limits<streamsize>::max(), '\n');
            continue;
        }

        switch (choice) {
            case 1: runCustomAlgorithm(true); break;
            case 2: runCustomAlgorithm(false); break;
            case 3: compareCustomGraph(); break;
            case 4: runAutomatedTests(); break;
            case 5: runBenchmarks(); break;
            case 6: cout << "Exiting.\n"; return 0;
            default: cout << "Choose a number from 1 to 6.\n";
        }
    }
    return 0;
}
