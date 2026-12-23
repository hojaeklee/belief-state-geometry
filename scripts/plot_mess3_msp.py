"""Write figures/mess3_msp.png, the belief state geometry of Mess3 (Fig. 1, right)."""

from pathlib import Path

from belief_state_geometry.msp import reachable_beliefs
from belief_state_geometry.plot import plot_simplex
from belief_state_geometry.processes import mess3

OUT = Path(__file__).resolve().parent.parent / "figures" / "mess3_msp.png"


def main() -> None:
    r"""Plot every belief reachable in at most 10 tokens at $x=0.15$, $\alpha=0.6$."""
    beliefs = reachable_beliefs(mess3(0.15, 0.6), L=10)
    plot_simplex(beliefs, OUT)
    print(f"{len(beliefs)} beliefs -> {OUT}")


if __name__ == "__main__":
    main()
