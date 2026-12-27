// Independent evaluation of the frozen model. Only grid tokens and weights
// enter this file. Ground-truth masks and lengths stay in the Python scorer.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

using State = std::array<double, 3>;
using Moves = std::array<double, 4>;

static bool simulate(const uint8_t *x, int side, const double *write,
                     const double *skew, const double *bias, double temperature,
                     uint8_t *mask, uint8_t &certified) {
    const int size = side * side;
    const int offset[] = {-side, side, -1, 1};
    const int start = int(std::find(x, x + size, 2) - x);
    const int goal = int(std::find(x, x + size, 3) - x);
    if (start == size || goal == size) return false;

    // A FIFO implements the synchronous wave. All parents at first arrival
    // have the same vector, by induction from the unique seed, so copying
    // the first message is equivalent to averaging simultaneous messages.
    std::vector<int> cells{goal};
    std::vector<uint8_t> seen(size);
    std::vector<State> q(size);
    seen[goal] = 1;
    q[goal][0] = 1;
    for (size_t i = 0; i < cells.size(); ++i) {
        int u = cells[i];
        State next{};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                next[b] += q[u][a] * write[3*a + b];
        for (int delta : offset) {
            int v = u + delta;
            if (x[v] && !seen[v]) {
                q[v] = next;
                seen[v] = 1;
                cells.push_back(v);
            }
        }
    }
    if (!seen[start]) return false;
    int budget = int(std::count_if(x, x + size, [](uint8_t a) { return a != 0; }));
    std::vector<Moves> policy(size);
    std::vector<int> best(size);
    for (int u : cells) {
        if (u == goal) continue;
        Moves &p = policy[u];
        State row{};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                row[b] += q[u][a] * skew[3*a + b];
        for (int d = 0; d < 4; ++d) {
            int v = u + offset[d];
            p[d] = -INFINITY;
            if (!x[v]) continue;
            p[d] = bias[d];
            for (int a = 0; a < 3; ++a) p[d] += row[a] * q[v][a];
        }
        best[u] = int(std::max_element(p.begin(), p.end()) - p.begin());
        if (temperature > 0) {
            double peak = p[best[u]], sum = 0;
            for (auto &a : p) sum += (a = std::exp((a - peak) / temperature));
            for (auto &a : p) a /= sum;
        }
    }

    // One path carrying > 1/2 of the mass proves *every* threshold bit,
    // even if that path revisits a cell. Otherwise compute the full flow.
    double probability = 1;
    int u = start;
    mask[u] = 1;
    for (int t = 0; t < budget && u != goal; ++t) {
        int d = best[u];
        if (temperature > 0) probability *= policy[u][d];
        if (probability <= 0.500000001) break;
        u += offset[d];
        mask[u] = 1;
    }
    if (probability > 0.500000001) {
        certified = 1;
        return true;
    }

    std::fill(mask, mask + size, 0);
    std::vector<double> mass(size), next(size);
    mass[start] = mask[start] = 1;
    for (int t = 0; t < budget; ++t) {
        for (int v : cells) {
            if (mass[v] == 0 || v == goal) continue;
            for (int d = 0; d < 4; ++d)
                next[v + offset[d]] += mass[v] * policy[v][d];
        }
        double remaining = 0;
        for (int v : cells) {
            if (next[v] > 0.5) mask[v] = 1;
            if (v != goal) remaining += next[v];
            mass[v] = next[v];
            next[v] = 0;
        }
        if (remaining < 0.499999999) break;
    }
    return true;
}

extern "C" int predict(const uint8_t *x, int count, int side,
                       const double *write, const double *skew, const double *bias,
                       double temperature, uint8_t *out, uint8_t *certified) {
    for (int i = 0; i < count; ++i) {
        if (!simulate(x, side, write, skew, bias, temperature, out, certified[i]))
            return 1;
        x += side * side;
        out += side * side;
    }
    return 0;
}
