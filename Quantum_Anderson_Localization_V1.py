# Quantum_Anderson_Localization



from pathlib import Path
from itertools import combinations
import math
import random
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from numba import njit

from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation, UnitaryGate
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)

FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_2986.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_plus_1742.csv"),
)

N = 39
K = 7
STEPS = 2

REGULARIZATIONS = (0.001, 0.0001)
GRAD_TOL = 2e-5
PROGRESS_SECONDS = 30.0
DETAILS = False


"""
Quantum Anderson Localization V1

Model koristi diskretni Andersonov kvantni hod:
- naucene lokalne potencijale;
- prenos amplituda po naucenom ciklusu;
- interferenciju propagirane i referentne amplitude.

Ciklus se izvodi iz istorijskih prelaza.
Numericki susedi 1,2,3,... nisu unapred povezani.
Nema slucajnog nereda niti slucajnog generisanja kombinacija.

Lokalni potencijal:
    V_i = pi*tanh(
        a_i + beta*f_i + gamma*g_i + delta*prefix_i
    )

prefix_i zavisi samo od vec izabranih brojeva iste kombinacije.
Tokom ucenja koristi se odgovarajuci poznati prefiks ciljne sedmorke.
Pri NEXT pretrazi koristi se prefiks koji pretraga trenutno razmatra.

Propagator se definise kao konacan proizvod faznih i prenosnih kola.
To je diskretni model, a ne tvrdnja o tacnom resavanju kontinualne
evolucije ili termodinamickom Andersonovom prelazu.

Svaki od sedam registara ima sest qubita.
Simuliraju se lokalne amplitude, bez punog statevectora od 42 qubita.
Qiskit proverava lokalni propagator i interferenciju sa referencom.

Uslovna tezina sledeceg sortiranog broja:
    q(i | prefix) proportional to
        C(N-i-1, remaining) * |reference_i + gain*psi_i|^2

Kombinatorni faktor sprecava pristrasnost nastalu samim sortiranjem.
Proizvod sedam uslova jeste normalizovana raspodela cele sedmorke.
Zato zbir sedam logaritamskih gubitaka jeste puni NLL kombinacije.

Ucenje parametara i pretraga su klasicni.
Gradijent amplitudnog modela racuna se adjoint postupkom.

NEXT maksimum trazi se grananjem po prefiksima.
Gornje granice koriste masu prefiksa i granice Bornovih tezina.
Ogranicenje najvise cetiri uzastopna broja vazi samo za NEXT izbor.
"""


def finite(name, values):
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(f"{name}: neispravna numericka vrednost.")


def read_csv(path):
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    finite("CSV", data)

    if data.ndim != 2 or data.shape[1] != K:
        raise ValueError("CSV mora imati sedam kolona bez hedera.")
    if len(data) < 100:
        raise ValueError("Premalo redova za hronolosku podelu.")
    if not np.all(data == np.rint(data)):
        raise ValueError("CSV mora sadrzati cele brojeve.")

    draws = np.sort(data.astype(np.int64), axis=1)

    if draws.min() < 1 or draws.max() > N:
        raise ValueError("Dozvoljeni brojevi su 1..39.")
    if np.any(np.diff(draws, axis=1) == 0):
        raise ValueError("Ponovljen broj unutar jednog kola.")

    return draws


def indicators(draws, n):
    result = np.zeros((len(draws), n))
    result[np.arange(len(draws))[:, None], draws - 1] = 1.0
    return result


def make_features(draws, n=N):
    x = indicators(draws, n)
    older = np.vstack((x[:1], x[:-1]))

    fast, _ = lfilter(
        [0.35], [1.0, -0.65], x,
        axis=0, zi=(0.65 * x[0])[None, :],
    )
    slow, _ = lfilter(
        [0.06], [1.0, -0.94], x,
        axis=0, zi=(0.94 * x[0])[None, :],
    )

    return np.ascontiguousarray(
        np.stack((fast - slow, x - older), axis=2)
    )


def graph_from_order(order):
    order = np.asarray(order, dtype=np.int64)
    n = len(order)

    groups = []

    first = np.arange(0, n - 1, 2)
    second = np.arange(1, n - 1, 2)

    groups.append((order[first], order[first + 1]))
    groups.append((order[second], order[second + 1]))
    groups.append(
        (
            np.array([order[-1]], dtype=np.int64),
            np.array([order[0]], dtype=np.int64),
        )
    )

    edges = np.concatenate(
        [np.column_stack((left, right)) for left, right in groups],
        axis=0,
    ).astype(np.int64)

    neighbors = np.empty((n, 2), dtype=np.int64)

    for position, node in enumerate(order):
        neighbors[node, 0] = order[(position - 1) % n]
        neighbors[node, 1] = order[(position + 1) % n]

    return {
        "order": order,
        "groups": groups,
        "edges": edges,
        "neighbors": neighbors,
    }


def learn_graph(draws, n=N):
    x = indicators(draws, n)
    left = x[:-1] - x[:-1].mean(axis=0)
    right = x[1:] - x[1:].mean(axis=0)

    denominator = np.outer(
        np.sqrt(np.sum(left * left, axis=0)),
        np.sqrt(np.sum(right * right, axis=0)),
    )

    correlation = np.zeros((n, n))
    np.divide(
        left.T @ right,
        denominator,
        out=correlation,
        where=denominator > 0.0,
    )

    strength = np.abs((correlation + correlation.T) / 2.0)
    np.fill_diagonal(strength, 0.0)

    start = int(np.argmax(strength.sum(axis=1)))
    order = [start]
    unused = set(range(n))
    unused.remove(start)

    while unused:
        previous = order[-1]
        following = max(
            unused,
            key=lambda i: (strength[previous, i], -i),
        )
        order.append(following)
        unused.remove(following)

    return graph_from_order(order)


def completion_table(n, count):
    result = np.zeros((count, n))

    for position in range(count):
        remaining = count - position - 1

        for number in range(n):
            available = n - number - 1
            if available >= remaining:
                result[position, number] = math.comb(
                    available, remaining
                )

        # Zajednicka skala jednog uslova ne menja njegovu raspodelu.
        result[position] /= result[position].max()

    return result


def initial_theta(n):
    theta = np.zeros(n + 5)
    theta[n:n + 5] = [0.8, 0.6, 0.5, 0.3, 1.0]
    return theta


def physical(theta, n):
    sigmoid = 0.5 * (1.0 + np.tanh(theta[n + 3] / 2.0))
    hopping = 1.5 * sigmoid
    dhopping = 1.5 * sigmoid * (1.0 - sigmoid)

    limit = 0.8 / math.sqrt(n)
    gain = limit * np.tanh(theta[n + 4])
    dgain = limit * (1.0 - np.tanh(theta[n + 4]) ** 2)

    return hopping, dhopping, gain, dgain


def hop(state, left, right, angle):
    result = state.copy()
    middle = (state[:, left] + state[:, right]) / 2.0
    difference = (state[:, left] - state[:, right]) / 2.0
    phase = np.exp(-2j * angle)

    result[:, left] = middle + phase * difference
    result[:, right] = middle - phase * difference
    return result


def propagate(raw, hopping, groups, keep_tape=True):
    rows, n = raw.shape
    phase = np.exp(-1j * np.pi * np.tanh(raw) / STEPS)

    state = np.full(
        (rows, n), 1.0 / math.sqrt(n), dtype=np.complex128
    )
    tape = []

    for _ in range(STEPS):
        state = state * phase

        if keep_tape:
            tape.append(("phase", state, None, None))

        for left, right in groups:
            if keep_tape:
                tape.append(("hop", state, left, right))
            state = hop(state, left, right, hopping / STEPS)

    return state, phase, tape


def reverse_propagation(adjoint, phase, tape, hopping):
    gradient_potential = np.zeros(adjoint.shape)
    gradient_hopping = 0.0
    hop_phase = np.exp(-2j * hopping / STEPS)

    for gate, state, left, right in reversed(tape):
        if gate == "phase":
            gradient_potential += 2.0 * np.real(
                np.conj(adjoint) * (-1j * state / STEPS)
            )
            adjoint = adjoint * np.conj(phase)

        else:
            difference = (state[:, left] - state[:, right]) / 2.0
            derivative_left = (
                -2j * hop_phase * difference / STEPS
            )

            gradient_hopping += 2.0 * np.real(
                np.sum(
                    np.conj(adjoint[:, left] - adjoint[:, right])
                    * derivative_left
                )
            )

            adjoint = hop(
                adjoint, left, right, -hopping / STEPS
            )

    return gradient_potential, gradient_hopping


class AndersonLikelihood:
    def __init__(self, features, targets, graph, regularization):
        self.features = np.asarray(features, dtype=np.float64)
        self.targets = np.asarray(targets, dtype=np.int64)

        self.rows, self.n, _ = self.features.shape
        self.count = self.targets.shape[1]
        self.graph = graph
        self.regularization = float(regularization)

        self.base = completion_table(self.n, self.count)
        self.row_index = np.arange(self.rows)
        self.indices = np.arange(self.n)

        self.cached_theta = None
        self.cached_result = None
        self.cached_losses = None

    def value_gradient(self, theta):
        if (
            self.cached_theta is not None
            and np.array_equal(theta, self.cached_theta)
        ):
            return self.cached_result

        finite("Parametri", theta)

        n = self.n
        hopping, dhopping, gain, dgain = physical(theta, n)
        reference = 1.0 / math.sqrt(n)

        f = self.features[:, :, 0]
        g = self.features[:, :, 1]

        base_raw = (
            theta[:n][None, :]
            + theta[n] * f
            + theta[n + 1] * g
        )

        prefix = np.zeros((self.rows, n))
        previous_number = np.full(self.rows, -1, dtype=np.int64)

        losses = np.zeros(self.rows)
        gradient = np.zeros(n + 5)

        for position in range(self.count):
            raw = base_raw + theta[n + 2] * prefix

            state, phase, tape = propagate(
                raw, hopping, self.graph["groups"]
            )

            amplitude = reference + gain * state
            weights = np.abs(amplitude) ** 2

            allowed = self.indices[None, :] > previous_number[:, None]
            weighted = (
                weights * self.base[position][None, :] * allowed
            )
            normalizer = weighted.sum(axis=1)

            selected = self.targets[:, position]
            selected_weight = weights[self.row_index, selected]
            selected_base = self.base[position, selected]

            if (
                np.any(normalizer <= 0.0)
                or np.any(selected_weight <= 0.0)
                or np.any(selected_base <= 0.0)
                or np.any(selected <= previous_number)
            ):
                raise FloatingPointError("Neispravan uslov sedmorke.")

            losses += (
                np.log(normalizer)
                - np.log(selected_weight)
                - np.log(selected_base)
            )

            probabilities = weighted / normalizer[:, None]

            sensitivity = probabilities / weights
            sensitivity[self.row_index, selected] -= 1.0 / selected_weight

            gradient[n + 4] += dgain * 2.0 * np.real(
                np.sum(sensitivity * np.conj(amplitude) * state)
            )

            adjoint = gain * sensitivity * amplitude

            potential_gradient, hopping_gradient = reverse_propagation(
                adjoint, phase, tape, hopping
            )

            raw_gradient = potential_gradient * (
                np.pi * (1.0 - np.tanh(raw) ** 2)
            )

            gradient[:n] += raw_gradient.sum(axis=0)
            gradient[n] += np.sum(raw_gradient * f)
            gradient[n + 1] += np.sum(raw_gradient * g)
            gradient[n + 2] += np.sum(raw_gradient * prefix)
            gradient[n + 3] += dhopping * hopping_gradient

            neighbors = self.graph["neighbors"][selected]
            prefix[self.row_index, neighbors[:, 0]] += 0.5
            prefix[self.row_index, neighbors[:, 1]] += 0.5

            previous_number = selected

        gradient /= self.rows
        gradient += self.regularization * theta

        value = float(
            losses.mean()
            + 0.5 * self.regularization * np.dot(theta, theta)
        )

        finite("NLL", losses)
        finite("Gradijent", gradient)

        self.cached_theta = theta.copy()
        self.cached_result = (value, gradient)
        self.cached_losses = losses
        return self.cached_result


def fit(features, targets, graph, regularization, start=None):
    n = features.shape[1]
    theta = initial_theta(n) if start is None else np.array(start, copy=True)
    model = AndersonLikelihood(features, targets, graph, regularization)

    iteration = 0
    last_time = time.monotonic()

    def callback(current):
        nonlocal iteration, last_time
        iteration += 1

        if time.monotonic() - last_time >= PROGRESS_SECONDS:
            _, gradient = model.value_gradient(current)
            print(
                f"Ucenje: iteracija {iteration} | "
                f"gradijent: {np.max(np.abs(gradient)):.6g}",
                flush=True,
            )
            last_time = time.monotonic()

    best_value, best_gradient = model.value_gradient(theta)
    best_theta = theta.copy()
    best_gradient = best_gradient.copy()

    for _ in range(2):
        result = minimize(
            model.value_gradient,
            theta,
            method="BFGS",
            jac=True,
            callback=callback,
            options={"gtol": GRAD_TOL / 4.0, "maxiter": 350},
        )

        value, gradient = model.value_gradient(result.x)

        if value < best_value:
            best_value = value
            best_gradient = gradient.copy()
            best_theta = result.x.copy()

        if np.max(np.abs(gradient)) <= GRAD_TOL:
            return result.x.copy()

        if np.max(np.abs(best_gradient)) <= GRAD_TOL:
            return best_theta.copy()

        theta = best_theta.copy()

    raise RuntimeError(
        "Optimizacija nije konvergirala; "
        f"gradijent={np.max(np.abs(best_gradient)):.6g}."
    )


def evaluate(theta, features, targets, graph):
    model = AndersonLikelihood(features, targets, graph, 0.0)
    value, _ = model.value_gradient(theta)
    return float(value)


def legal(combo):
    values = sorted(int(value) for value in combo)

    if len(set(values)) != len(values):
        return False

    run = 1
    for i in range(1, len(values)):
        run = run + 1 if values[i] == values[i - 1] + 1 else 1
        if run >= 5:
            return False

    return True


def prepare_decoder(theta, features, graph, count):
    n = features.shape[0]
    hopping, _, gain, _ = physical(theta, n)

    raw = (
        theta[:n]
        + theta[n] * features[:, 0]
        + theta[n + 1] * features[:, 1]
    )

    phases = np.empty((n, 3), dtype=np.complex128)

    for neighbors_selected in range(3):
        potential = np.pi * np.tanh(
            raw + theta[n + 2] * neighbors_selected / 2.0
        )
        phases[:, neighbors_selected] = np.exp(
            -1j * potential / STEPS
        )

    log_counts = np.full((n + 1, count + 1), np.inf)

    for available in range(n + 1):
        for remaining in range(min(count, available) + 1):
            log_counts[available, remaining] = math.log(
                math.comb(available, remaining)
            )

    reference = 1.0 / math.sqrt(n)
    ratio = (
        (reference + abs(gain)) / (reference - abs(gain))
    ) ** 2

    return (
        phases,
        np.exp(-2j * hopping / STEPS),
        gain,
        completion_table(n, count),
        log_counts,
        math.log(ratio),
    )


@njit
def conditional_probabilities(
    depth, previous_number, neighbor_counts,
    phases, hop_phase, gain, base, edges
):
    n = phases.shape[0]
    reference = 1.0 / math.sqrt(n)
    state = np.full(n, reference, dtype=np.complex128)

    for _ in range(STEPS):
        for i in range(n):
            state[i] *= phases[i, neighbor_counts[i]]

        for edge in range(len(edges)):
            first = edges[edge, 0]
            second = edges[edge, 1]

            middle = (state[first] + state[second]) / 2.0
            difference = (state[first] - state[second]) / 2.0

            state[first] = middle + hop_phase * difference
            state[second] = middle - hop_phase * difference

    probabilities = np.zeros(n)
    total = 0.0

    for i in range(previous_number + 1, n):
        amplitude = reference + gain * state[i]
        weight = (
            amplitude.real * amplitude.real
            + amplitude.imag * amplitude.imag
        )
        probabilities[i] = base[depth, i] * weight
        total += probabilities[i]

    if total > 0.0:
        probabilities /= total

    return probabilities


@njit
def search_prefix(
    depth, previous_number, run, log_probability,
    neighbor_counts, path, best, best_path, nodes,
    phases, hop_phase, gain, base, edges, neighbors,
    log_counts, log_ratio, count
):
    nodes[0] += 1
    n = phases.shape[0]
    remaining = count - depth
    available = n - previous_number - 1

    if available < remaining:
        return

    upper = log_probability + min(
        0.0,
        remaining * log_ratio - log_counts[available, remaining],
    )

    if upper <= best[0] + 1e-12:
        return

    probabilities = conditional_probabilities(
        depth, previous_number, neighbor_counts,
        phases, hop_phase, gain, base, edges,
    )

    if depth == count - 1:
        for number in range(previous_number + 1, n):
            if probabilities[number] <= 0.0:
                continue

            next_run = run + 1 if number == previous_number + 1 else 1
            if next_run > 4:
                continue

            value = log_probability + math.log(probabilities[number])

            if value > best[0]:
                best[0] = value
                for i in range(depth):
                    best_path[i] = path[i]
                best_path[depth] = number

        return

    order = np.argsort(probabilities)

    for index in range(n - 1, -1, -1):
        number = order[index]
        probability = probabilities[number]

        if probability <= 0.0:
            continue

        next_run = run + 1 if number == previous_number + 1 else 1
        if next_run > 4:
            continue

        next_log = log_probability + math.log(probability)
        if next_log <= best[0] + 1e-12:
            continue

        first = neighbors[number, 0]
        second = neighbors[number, 1]

        neighbor_counts[first] += 1
        neighbor_counts[second] += 1
        path[depth] = number

        search_prefix(
            depth + 1, number, next_run, next_log,
            neighbor_counts, path, best, best_path, nodes,
            phases, hop_phase, gain, base, edges, neighbors,
            log_counts, log_ratio, count,
        )

        neighbor_counts[first] -= 1
        neighbor_counts[second] -= 1


def decode(theta, features, graph, count=K):
    n = features.shape[0]
    phases, hop_phase, gain, base, log_counts, log_ratio = prepare_decoder(
        theta, features, graph, count
    )

    neighbor_counts = np.zeros(n, dtype=np.int64)
    path = np.zeros(count, dtype=np.int64)
    best = np.array([-np.inf])
    best_path = np.zeros(count, dtype=np.int64)
    nodes = np.zeros(1, dtype=np.int64)

    search_prefix(
        0, -1, 0, 0.0,
        neighbor_counts, path, best, best_path, nodes,
        phases, hop_phase, gain, base,
        graph["edges"], graph["neighbors"],
        log_counts, log_ratio, count,
    )

    combo = best_path.tolist()

    if (
        not np.isfinite(best[0])
        or len(set(combo)) != count
        or not legal(combo)
    ):
        raise RuntimeError("NEXT pretraga nije dala ispravnu kombinaciju.")

    checked_nll = evaluate(
        theta,
        features[None, :, :],
        np.asarray(combo, dtype=np.int64)[None, :],
        graph,
    )

    if not np.isclose(-checked_nll, best[0], atol=2e-10, rtol=0.0):
        raise RuntimeError("NEXT verovatnoca se ne poklapa sa modelom.")

    return combo, float(best[0]), int(nodes[0])


def full_unitary(raw, hopping, graph, dimension=None):
    n = len(raw)
    dimension = n if dimension is None else dimension
    unitary = np.eye(dimension, dtype=np.complex128)

    phase = np.ones(dimension, dtype=np.complex128)
    phase[:n] = np.exp(-1j * np.pi * np.tanh(raw) / STEPS)

    hop_phase = np.exp(-2j * hopping / STEPS)

    for _ in range(STEPS):
        unitary = phase[:, None] * unitary

        for first, second in graph["edges"]:
            a = unitary[first].copy()
            b = unitary[second].copy()
            middle = (a + b) / 2.0
            difference = (a - b) / 2.0

            unitary[first] = middle + hop_phase * difference
            unitary[second] = middle - hop_phase * difference

    return unitary


def check_qiskit(theta, features, graph):
    n = len(features)
    hopping, _, gain, _ = physical(theta, n)

    raw = (
        theta[:n]
        + theta[n] * features[:, 0]
        + theta[n + 1] * features[:, 1]
    )

    qubits = int(math.ceil(math.log2(n)))
    dimension = 1 << qubits
    unitary = full_unitary(raw, hopping, graph, dimension)

    if not np.allclose(
        unitary.conj().T @ unitary,
        np.eye(dimension),
        atol=2e-12,
    ):
        raise AssertionError("Propagator nije unitaran.")

    initial = np.zeros(dimension, dtype=np.complex128)
    initial[:n] = 1.0 / math.sqrt(n)

    circuit = QuantumCircuit(qubits)
    circuit.append(StatePreparation(initial), list(range(qubits)))
    circuit.unitary(unitary, list(range(qubits)))

    actual = np.asarray(Statevector.from_instruction(circuit).data)
    expected, _, _ = propagate(
        raw[None, :], hopping, graph["groups"], keep_tape=False
    )

    if not np.allclose(actual[:n], expected[0], atol=2e-12):
        raise AssertionError("Lokalni propagator i Qiskit se razlikuju.")

    if not np.allclose(actual[n:], 0.0, atol=2e-12):
        raise AssertionError("Amplituda je izasla iz dozvoljenog prostora.")

    # Koherentna interferencija sa referentnom amplitudom.
    reference_circuit = QuantumCircuit(qubits + 1)
    flag = qubits

    reference_circuit.append(
        StatePreparation(initial), list(range(qubits))
    )
    reference_circuit.ry(2.0 * math.atan(gain), flag)
    reference_circuit.append(
        UnitaryGate(unitary).control(1),
        [flag] + list(range(qubits)),
    )
    reference_circuit.h(flag)

    state = np.asarray(
        Statevector.from_instruction(reference_circuit).data
    )

    selected = np.abs(state[:dimension]) ** 2
    selected /= selected.sum()

    expected_weight = np.abs(initial + gain * actual) ** 2
    expected_weight /= expected_weight.sum()

    if not np.allclose(selected, expected_weight, atol=2e-12):
        raise AssertionError("Qiskit provera interferencije nije prosla.")


def internal_checks():
    draws = np.array(
        [
            [1, 4, 8], [2, 5, 9], [1, 6, 7], [3, 4, 9],
            [2, 6, 8], [1, 5, 7], [3, 6, 9], [2, 4, 7],
        ],
        dtype=np.int64,
    )

    n = 9
    features = make_features(draws, n)
    prefix = make_features(draws[:5], n)

    if not np.allclose(features[:5], prefix, atol=1e-12):
        raise AssertionError("Provera hronologije nije prosla.")

    graph = learn_graph(draws, n)

    if sorted(graph["order"].tolist()) != list(range(n)):
        raise AssertionError("Graf nije permutacija svih brojeva.")

    theta = initial_theta(n)
    theta[:n] = 0.1 * np.sin(np.arange(n) + 0.3)

    model = AndersonLikelihood(
        features[:-1], draws[1:] - 1, graph, 0.001
    )

    _, analytic = model.value_gradient(theta)
    numerical = np.empty_like(theta)
    step = 1e-5

    for p in range(len(theta)):
        plus = theta.copy()
        minus = theta.copy()
        plus[p] += step
        minus[p] -= step

        numerical[p] = (
            model.value_gradient(plus)[0]
            - model.value_gradient(minus)[0]
        ) / (2.0 * step)

    if not np.allclose(analytic, numerical, rtol=3e-4, atol=3e-7):
        raise AssertionError(
            "Gradijent nije prosao; razlika="
            f"{np.max(np.abs(analytic - numerical)):.6g}."
        )

    for count in (3, 5):
        combinations_array = np.asarray(
            list(combinations(range(n), count)),
            dtype=np.int64,
        )
        repeated_features = np.repeat(
            features[-1:], len(combinations_array), axis=0
        )

        exhaustive_model = AndersonLikelihood(
            repeated_features, combinations_array, graph, 0.0
        )
        exhaustive_model.value_gradient(theta)
        losses = exhaustive_model.cached_losses.copy()

        if not np.isclose(np.exp(-losses).sum(), 1.0, atol=2e-11):
            raise AssertionError("Normalizacija cele kombinacije nije prosla.")

        combo, log_probability, _ = decode(
            theta, features[-1], graph, count
        )

        valid = np.array(
            [legal(row) for row in combinations_array], dtype=bool
        )
        brute = float(np.max(-losses[valid]))

        if not legal(combo) or not np.isclose(
            log_probability, brute, atol=2e-10, rtol=0.0
        ):
            raise AssertionError("NEXT maksimum nije prosao iscrpnu proveru.")

        neutral = theta.copy()
        neutral[n + 4] = 0.0

        neutral_model = AndersonLikelihood(
            repeated_features, combinations_array, graph, 0.0
        )
        neutral_model.value_gradient(neutral)

        if not np.allclose(
            neutral_model.cached_losses,
            math.log(math.comb(n, count)),
            atol=2e-11,
        ):
            raise AssertionError(
                "Kombinatorni faktor dovrsavanja nije prosao proveru."
            )

    hopping, _, _, _ = physical(theta, n)
    uniform, _, _ = propagate(
        np.zeros((1, n)), hopping, graph["groups"], keep_tape=False
    )

    if not np.allclose(uniform, 1.0 / math.sqrt(n), atol=2e-12):
        raise AssertionError("Homogeni granicni slucaj nije prosao.")

    check_qiskit(theta, features[-1], graph)


def run_csv(path):
    draws = read_csv(path)
    features = make_features(draws)
    targets = draws[1:] - 1

    transitions = len(targets)
    train_stop = int(0.70 * transitions)
    valid_stop = int(0.85 * transitions)

    training_graph = learn_graph(draws[:train_stop + 1])
    candidates = []

    for regularization in REGULARIZATIONS:
        print(
            f"Ucenje lokalnih potencijala: reg={regularization:g}.",
            flush=True,
        )

        try:
            theta = fit(
                features[:train_stop],
                targets[:train_stop],
                training_graph,
                regularization,
            )
            validation = evaluate(
                theta,
                features[train_stop:valid_stop],
                targets[train_stop:valid_stop],
                training_graph,
            )
            candidates.append((validation, regularization, theta))

        except (RuntimeError, ArithmeticError) as error:
            print(
                f"PROVERA: reg={regularization:g} odbacen: {error}",
                flush=True,
            )

    if not candidates:
        raise RuntimeError("Nijedan kandidat nije prosao provere.")

    validation, regularization, theta = min(
        candidates, key=lambda item: item[0]
    )

    print(
        f"Validacija NLL: {validation:.6f} | reg: {regularization:g}",
        flush=True,
    )

    print("Ucenje modela za test.", flush=True)
    test_graph = learn_graph(draws[:valid_stop + 1])

    test_theta = fit(
        features[:valid_stop],
        targets[:valid_stop],
        test_graph,
        regularization,
        start=theta,
    )

    test_nll = evaluate(
        test_theta,
        features[valid_stop:transitions],
        targets[valid_stop:],
        test_graph,
    )
    neutral_nll = math.log(math.comb(N, K))

    print(f"Test NLL: {test_nll:.6f}", flush=True)
    print(
        f"Test dobitak prema neutralnoj raspodeli: "
        f"{neutral_nll - test_nll:+.6f} po kolu.",
        flush=True,
    )

    if test_nll >= neutral_nll:
        print(
            "PROVERA: model na testu nije nadmasio neutralnu raspodelu.",
            flush=True,
        )

    # Dijagnosticka ablacija: iste ostale komponente, ali bez
    # naucenih statickih razlika lokalnih potencijala.
    # Nije zasebno treniran konkurentski model.
    without_static_disorder = test_theta.copy()
    without_static_disorder[:N] = test_theta[:N].mean()

    ablation_nll = evaluate(
        without_static_disorder,
        features[valid_stop:transitions],
        targets[valid_stop:],
        test_graph,
    )

    print(
        f"Test doprinos lokalnih razlika: "
        f"{ablation_nll - test_nll:+.6f} po kolu.",
        flush=True,
    )

    print("Zavrsno ucenje: svi istorijski prelazi.", flush=True)
    final_graph = learn_graph(draws)

    final_theta = fit(
        features[:transitions],
        targets,
        final_graph,
        regularization,
        start=test_theta,
    )

    _, _, gain, _ = physical(final_theta, N)

    if abs(gain) < 1e-10:
        raise RuntimeError(
            "Interferencioni doprinos je degenerisan; "
            "NEXT nije informativan."
        )

    print(
        "Pretraga NEXT: grananje po normalizovanim kvantnim uslovima.",
        flush=True,
    )
    combo, log_probability, nodes = decode(
        final_theta, features[-1], final_graph
    )

    next_combo = [number + 1 for number in combo]
    print(f"NEXT: {next_combo}", flush=True)

    if np.array_equal(np.asarray(next_combo), draws[-1]):
        print(
            "PROVERA: NEXT se poklapa sa poslednjim kolom.",
            flush=True,
        )

    lower = sum(number <= 19 for number in next_combo)
    if lower >= 6 or K - lower >= 6:
        print(
            "PROVERA: najmanje sest brojeva je u istoj polovini opsega.",
            flush=True,
        )

    if DETAILS:
        hopping, _, _, _ = physical(final_theta, N)
        raw = (
            final_theta[:N]
            + final_theta[N] * features[-1, :, 0]
            + final_theta[N + 1] * features[-1, :, 1]
        )
        unitary = full_unitary(raw, hopping, final_graph)
        _, modes = np.linalg.eig(unitary)
        modes /= np.linalg.norm(modes, axis=0, keepdims=True)

        participation = 1.0 / np.sum(np.abs(modes) ** 4, axis=0)

        print(f"Poseceni prefiksi: {nodes}")
        print(f"NEXT log-verovatnoca: {log_probability:.9f}")
        print(
            f"Srednji participation ratio modova: "
            f"{participation.mean():.6f}"
        )

    return {
        "path": path,
        "draws": draws,
        "combo": tuple(next_combo),
        "theta": final_theta,
        "order": final_graph["order"],
    }


def compare_results(results):
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            first, second = results[i], results[j]

            if first["combo"] != second["combo"]:
                continue

            print(
                f"PROVERA: isti NEXT za {first['path'].name} "
                f"i {second['path'].name}.",
                flush=True,
            )
            print(
                f"Isti CSV sadrzaj: "
                f"{np.array_equal(first['draws'], second['draws'])}; "
                f"isti redosled grafa: "
                f"{np.array_equal(first['order'], second['order'])}; "
                f"razlika parametara: "
                f"{np.linalg.norm(first['theta'] - second['theta']):.6g}.",
                flush=True,
            )


def main():
    print(
        "Quantum Anderson Localization V1: nauceni lokalni potencijali.",
        flush=True,
    )
    print(
        "Diskretni kvantni hod na grafu istorijskih veza; bez slucajnog nereda.",
        flush=True,
    )
    print(
        "Tacan NLL cele sedmorke; lokalne amplitude i adjoint gradijenti.",
        flush=True,
    )
    print(
        "NEXT: maksimum do numericke tolerancije; "
        "najvise cetiri uzastopna broja.",
        flush=True,
    )
    print("Pokretanje internih provera.", flush=True)

    internal_checks()
    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        print()
        print(f"CSV: {path.name}", flush=True)

        try:
            results.append(run_csv(path))
        except Exception as error:
            failed = True
            print(f"STOP za ovaj CSV: {error}", flush=True)

    compare_results(results)

    if failed:
        print()
        print(
            "Obrada nije kompletna: neki CSV-ovi nisu prosli provere.",
            flush=True,
        )
        return 1

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print()
        print("Obrada prekinuta korisnickim zahtevom.", flush=True)
        sys.exit(130)
    except Exception as error:
        print(f"STOP: {error}", flush=True)
        sys.exit(1)



"""
Quantum Anderson Localization V1: nauceni lokalni potencijali.
Diskretni kvantni hod na grafu istorijskih veza; bez slucajnog nereda.
Tacan NLL cele sedmorke; lokalne amplitude i adjoint gradijenti.
NEXT: maksimum do numericke tolerancije; najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4728_k95.csv
Ucenje lokalnih potencijala: reg=0.001.
Ucenje lokalnih potencijala: reg=0.0001.
Validacija NLL: 16.563536 | reg: 0.001
Ucenje modela za test.
Ucenje: iteracija 238 | gradijent: 2.96187e-05
Test NLL: 16.554503
Test dobitak prema neutralnoj raspodeli: -0.005864 po kolu.
PROVERA: model na testu nije nadmasio neutralnu raspodelu.
Test doprinos lokalnih razlika: +0.005142 po kolu.
Zavrsno ucenje: svi istorijski prelazi.
Ucenje: iteracija 202 | gradijent: 0.000157392
Pretraga NEXT: grananje po normalizovanim kvantnim uslovima.
NEXT: [3, 7, 8, 23, 26, 34, 38]

CSV: loto7_4728_k95_loto_2986.csv
Ucenje lokalnih potencijala: reg=0.001.
Ucenje lokalnih potencijala: reg=0.0001.
Validacija NLL: 16.554020 | reg: 0.0001
Ucenje modela za test.
Test NLL: 16.560806
Test dobitak prema neutralnoj raspodeli: -0.012167 po kolu.
PROVERA: model na testu nije nadmasio neutralnu raspodelu.
Test doprinos lokalnih razlika: +0.000147 po kolu.
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: grananje po normalizovanim kvantnim uslovima.
NEXT: [5, 10, 22, 28, 32, 33, 39]

CSV: loto7_4728_k95_loto_plus_1742.csv
Ucenje lokalnih potencijala: reg=0.001.
Ucenje lokalnih potencijala: reg=0.0001.
Validacija NLL: 16.579316 | reg: 0.001
Ucenje modela za test.
Test NLL: 16.565706
Test dobitak prema neutralnoj raspodeli: -0.017067 po kolu.
PROVERA: model na testu nije nadmasio neutralnu raspodelu.
Test doprinos lokalnih razlika: +0.006163 po kolu.
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: grananje po normalizovanim kvantnim uslovima.
NEXT: [4, 8, 10, 19, 26, 34, 37]
"""



"""
Učenje kada amplituda treba da ostane lokalizovana, a kada da se prenosi između povezanih stanja.

- Naučene lokalne potencijale: razlike među stanjima izvoditi iz istorijskih prelaza, bez dodavanja slučajnog nereda.
- Odnos lokalizacije i prenosa: učiti koliko istorijski obrazac ostaje vezan za određena stanja, a koliko utiče na druga.
- Participation ratio: koristiti kao dijagnostiku koncentracije amplituda, bez nametanja poželjne širine raspodele.

Brojevi se ne povezuju lancem 1-2-3-…-39. To bi unapred privilegovalo numeričke susede. Veze se izvode iz podataka.

U model uključen faktor broja mogućih dovršavanja sedmorke. On sprečava da samo sortiranje izlaza stvori pristrasnost ka početku ili kraju opsega. Veze kvantnog hoda uče se iz podataka, bez lanca.

Uči lokalne potencijale i odnos lokalizacije i prenosa na grafu izvedenom iz podataka. Koristi tačan NLL cele sedmorke i proverava NEXT maksimum.
"""
