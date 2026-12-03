from typing import Dict, Tuple, List

# Grid coordinates: (row, col)
State = Tuple[int, int]
Action = str

ACTIONS: Dict[Action, Tuple[int, int]] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

ACTION_SYMBOLS: Dict[Action, str] = {
    "UP": "↑",
    "DOWN": "↓",
    "LEFT": "←",
    "RIGHT": "→",
}

PERPENDICULAR_ACTIONS: Dict[Action, Tuple[Action, Action]] = {
    "UP": ("LEFT", "RIGHT"),
    "DOWN": ("LEFT", "RIGHT"),
    "LEFT": ("UP", "DOWN"),
    "RIGHT": ("UP", "DOWN"),
}


class StochasticGridWorld:
    """
    4x4 Grid-World Markov Decision Process (MDP).
    - Agent moves in intended direction with probability `intended_prob` (e.g., 0.8),
      and slips perpendicularly with probability `(1 - intended_prob) / 2` each (0.1).
    - Bumping into outer walls or obstacle cells keeps the agent in its current cell.
    """

    def __init__(
        self,
        rows: int = 4,
        cols: int = 4,
        terminals: Dict[State, float] = None,
        walls: set = None,
        step_reward: float = -0.04,
        intended_prob: float = 0.8,
        gamma: float = 0.95,
    ):
        self.rows = rows
        self.cols = cols
        self.terminals = terminals or {(0, 3): +1.0, (1, 3): -1.0}
        self.walls = walls or {(1, 1)}
        self.step_reward = step_reward
        self.intended_prob = intended_prob
        self.slip_prob = (1.0 - intended_prob) / 2.0
        self.gamma = gamma

    def is_valid_state(self, s: State) -> bool:
        r, c = s
        return 0 <= r < self.rows and 0 <= c < self.cols and s not in self.walls

    def _move(self, s: State, action: Action) -> State:
        dr, dc = ACTIONS[action]
        next_s = (s[0] + dr, s[1] + dc)
        return next_s if self.is_valid_state(next_s) else s

    def get_transitions(self, s: State, action: Action) -> List[Tuple[float, State]]:
        """Returns list of (probability, next_state) pairs for taking `action` in state `s`."""
        if s in self.terminals:
            return [(1.0, s)]

        left_slip, right_slip = PERPENDICULAR_ACTIONS[action]
        outcomes = [
            (self.intended_prob, self._move(s, action)),
            (self.slip_prob, self._move(s, left_slip)),
            (self.slip_prob, self._move(s, right_slip)),
        ]
        return outcomes

    def get_reward(self, s: State) -> float:
        return self.terminals.get(s, self.step_reward)


def value_iteration(
    env: StochasticGridWorld, theta: float = 1e-6, max_iterations: int = 1000
) -> Tuple[Dict[State, float], Dict[State, Action], int]:
    """
    Computes optimal state-value function V*(s) and deterministic policy pi*(s)
    using the Bellman Optimality Equation.
    """
    states = [
        (r, c)
        for r in range(env.rows)
        for c in range(env.cols)
        if (r, c) not in env.walls
    ]
    V: Dict[State, float] = {s: 0.0 for s in states}

    iterations = 0
    for i in range(1, max_iterations + 1):
        iterations = i
        delta = 0.0
        new_V = V.copy()

        for s in states:
            if s in env.terminals:
                new_V[s] = env.get_reward(s)
                continue

            action_values = []
            for action in ACTIONS:
                q_sa = env.get_reward(s) + env.gamma * sum(
                    prob * V[next_s] for prob, next_s in env.get_transitions(s, action)
                )
                action_values.append(q_sa)

            best_val = max(action_values)
            delta = max(delta, abs(best_val - V[s]))
            new_V[s] = best_val

        V = new_V
        if delta < theta:
            break

    # Extract optimal greedy policy pi*(s) from converged V*(s)
    policy: Dict[State, Action] = {}
    for s in states:
        if s in env.terminals:
            continue
        best_action = max(
            ACTIONS.keys(),
            key=lambda a: env.get_reward(s)
            + env.gamma
            * sum(prob * V[next_s] for prob, next_s in env.get_transitions(s, a)),
        )
        policy[s] = best_action

    return V, policy, iterations


def render_results(env: StochasticGridWorld, V: Dict[State, float], policy: Dict[State, Action]):
    print("\n--- Optimal State Values V*(s) ---")
    for r in range(env.rows):
        row_cells = []
        for c in range(env.cols):
            s = (r, c)
            if s in env.walls:
                row_cells.append("  WALL  ")
            else:
                row_cells.append(f"{V[s]:+7.3f} ")
        print(" | ".join(row_cells))

    print("\n--- Optimal Policy π*(s) ---")
    for r in range(env.rows):
        row_cells = []
        for c in range(env.cols):
            s = (r, c)
            if s in env.walls:
                row_cells.append("  WALL  ")
            elif s in env.terminals:
                val = env.terminals[s]
                label = "GOAL(+1)" if val > 0 else "TRAP(-1)"
                row_cells.append(f"{label:^8}")
            else:
                symbol = ACTION_SYMBOLS[policy[s]]
                row_cells.append(f"   {symbol}    ")
        print(" | ".join(row_cells))


def main():
    env = StochasticGridWorld(
        rows=4,
        cols=4,
        terminals={(0, 3): +1.0, (1, 3): -1.0},
        walls={(1, 1)},
        step_reward=-0.04,
        intended_prob=0.8,
        gamma=0.95,
    )

    print("=== MDP Value Iteration in Stochastic 4x4 Grid-World ===")
    print(f"Discount Factor (gamma): {env.gamma} | Step Cost: {env.step_reward} | Slip Prob: {1 - env.intended_prob:.1f}")

    V_opt, pi_opt, num_iters = value_iteration(env)
    print(f"Converged in {num_iters} iterations.")

    render_results(env, V_opt, pi_opt)


if __name__ == "__main__":
    main()
