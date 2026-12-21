"""Throwaway check: RRXOR generator, stationary distribution, MSP belief-state count.

Run: uv run python -I research/rrxor_msp_check.py
"""

import numpy as np

# Hidden states in epsilon-transformers order: "S", "0", "1", "T", "F".
NAMES = ["S", "0", "1", "T", "F"]
S, ZERO, ONE, TRUE, FALSE = range(5)


def rrxor(p1: float = 0.5, p2: float = 0.5) -> np.ndarray:
    """Return the RRXOR generator, `T[x, i, j] = Pr(x, j | i)`."""
    T = np.zeros((2, 5, 5))
    T[0, S, ZERO], T[1, S, ONE] = p1, 1 - p1  # first random bit
    T[0, ZERO, FALSE], T[1, ZERO, TRUE] = p2, 1 - p2  # second random bit
    T[0, ONE, TRUE], T[1, ONE, FALSE] = p2, 1 - p2
    T[1, TRUE, S] = 1.0  # XOR = 1
    T[0, FALSE, S] = 1.0  # XOR = 0
    return T


def stationary(T: np.ndarray) -> np.ndarray:
    """Return the left eigenvector of `T.sum(0)` for eigenvalue 1."""
    w, v = np.linalg.eig(T.sum(0).T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()


def update(b: np.ndarray, T: np.ndarray, x: int) -> np.ndarray | None:
    """Return the Bayesian update of belief `b` on token `x`, or None if impossible."""
    u = b @ T[x]
    return u / u.sum() if u.sum() > 1e-12 else None


def beliefs_up_to(T: np.ndarray, pi: np.ndarray, L: int) -> list:
    """Return (length, belief) for every sequence of length 0..L with nonzero prob."""
    frontier, out = [pi], [(0, pi)]
    for n in range(1, L + 1):
        frontier = [
            u
            for b in frontier
            for x in range(T.shape[0])
            if (u := update(b, T, x)) is not None
        ]
        out += [(n, b) for b in frontier]
    return out


def key(b: np.ndarray, decimals: int) -> tuple:
    """Return a hashable rounded belief."""
    return tuple((np.round(b, decimals) + 0.0).tolist())


def main() -> None:
    """Print the generator, stationary distribution and MSP statistics."""
    T = rrxor()
    assert np.allclose(T.sum((0, 2)), 1.0)
    # Paper appendix A.3 matrices, transcribed row-major.
    T0_paper = np.array(
        [[0, .5, 0, 0, 0], [0, 0, 0, 0, .5], [0, 0, 0, .5, 0], [0] * 5, [1, 0, 0, 0, 0]]
    )
    T1_paper = np.array(
        [[0, 0, .5, 0, 0], [0, 0, 0, .5, 0], [0, 0, 0, 0, .5], [1, 0, 0, 0, 0], [0] * 5]
    )
    assert np.array_equal(T[0], T0_paper) and np.array_equal(T[1], T1_paper)
    print("T[0] =\n", T[0], "\nT[1] =\n", T[1])
    pi = stationary(T)
    print("stationary pi =", dict(zip(NAMES, np.round(pi, 6).tolist(), strict=True)))

    for decimals in (5, 8, 10):
        allb = beliefs_up_to(T, pi, 10)
        n_distinct = len({key(b, decimals) for _, b in allb})
        print(f"len<=10, round {decimals}: {len(allb)} beliefs, {n_distinct} distinct")
    allb = beliefs_up_to(T, pi, 11)
    n_distinct = len({key(b, 5) for _, b in allb})
    print(f"len<=11 (reference depth), round 5: {len(allb)} beliefs, {n_distinct}")

    # Distinct beliefs, keeping one exact representative and its first length.
    reps: dict[tuple, np.ndarray] = {}
    first: dict[tuple, int] = {}
    for n, b in beliefs_up_to(T, pi, 14):
        k = key(b, 8)
        if k not in reps:
            reps[k], first[k] = b, n
    counts = [sum(v <= L for v in first.values()) for L in range(15)]
    print("cumulative distinct by max length 0..14:", counts)

    # MSP graph on the distinct beliefs, and its recurrent part.
    states = list(reps)
    idx = {k: i for i, k in enumerate(states)}
    succ: dict[int, set[int]] = {i: set() for i in range(len(states))}
    for k in states:
        for x in range(2):
            u = update(reps[k], T, x)
            if u is not None:
                succ[idx[k]].add(idx[key(u, 8)])

    def reachable(i: int) -> set[int]:
        """Return the states reachable from `i`, including `i`."""
        seen, stack = {i}, [i]
        while stack:
            for j in succ[stack.pop()]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return seen

    R = {i: reachable(i) for i in succ}
    recurrent = [i for i in succ if all(i in R[j] for j in R[i])]
    print(
        f"MSP: {len(states)} states, {len(recurrent)} recurrent, "
        f"{len(states) - len(recurrent)} transient"
    )
    print(
        "recurrent beliefs:",
        [{NAMES[s]: v for s, v in enumerate(states[i]) if v} for i in recurrent],
    )
    preds = sorted({round(float((reps[k] @ T[0]).sum()), 8) for k in states})
    print(f"distinct Pr(next=0) among MSP states: {preds}")
    B = np.array([reps[k] for k in states])
    print("affine rank of beliefs:", np.linalg.matrix_rank(B[1:] - B[0], tol=1e-9))
    print("all 36 beliefs (first length, belief):")
    for k in sorted(states, key=lambda k: (first[k], k)):
        print(f"  {first[k]:2d}  {np.round(k, 4).tolist()}")


if __name__ == "__main__":
    main()
