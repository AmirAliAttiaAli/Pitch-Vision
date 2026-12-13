"""Learn a possession-value grid and score successful ball movements."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.expected_threat"

from ..expected_goals.model import NON_GOAL_OUTCOMES
from ..tactical_data.preprocessing import Pitch

ACTION_TYPES = {"pass", "carry", "shot", "miscontrol", "dispossessed"}
MATCH = ["source", "match_id"]


@dataclass(frozen=True)
class Grid:
    """Cells on a metric pitch, numbered row by row from the top-left corner."""

    nx: int = 16
    ny: int = 12
    pitch: Pitch = Pitch()

    def __post_init__(self) -> None:
        if not all(isinstance(size, int) and size > 0 for size in (self.nx, self.ny)):
            raise ValueError("The number of grid columns and rows must be positive integers.")

    @property
    def size(self) -> int:
        return self.nx * self.ny

    def locate(self, x: pd.Series, y: pd.Series) -> np.ndarray:
        """Return cell numbers with -1 for missing or out-of-bounds locations."""
        x = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        y = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        valid = (x >= 0) & (x <= self.pitch.length) & (y >= 0) & (y <= self.pitch.width)
        cells = np.full(len(x), -1, dtype=int)
        columns = np.minimum((x[valid] * self.nx / self.pitch.length).astype(int), self.nx - 1)
        rows = np.minimum((y[valid] * self.ny / self.pitch.width).astype(int), self.ny - 1)
        cells[valid] = rows * self.nx + columns
        return cells


@dataclass(frozen=True)
class XTModel:
    """Learned probabilities and values in the grid's cell order."""

    grid: Grid
    values: np.ndarray
    shot_probability: np.ndarray
    goal_probability: np.ndarray
    move_probability: np.ndarray
    transition: np.ndarray
    action_counts: np.ndarray
    iterations: int


def prepare_actions(events: pd.DataFrame, grid: Grid = Grid()) -> pd.DataFrame:
    """Build a common action table from actor-oriented metric event coordinates."""
    required = {*MATCH, "event_id", "period", "event_type", "team_id", "player_id"}
    if missing := required.difference(events.columns):
        raise ValueError(f"Missing xT event columns: {sorted(missing)}")
    events = events.reset_index(drop=True)
    kind = events["event_type"].astype("string").str.strip().str.casefold()
    actions = events.loc[kind.isin(ACTION_TYPES) & events["period"].isin([1, 2, 3, 4])].copy()
    actions["event_type"] = kind.loc[actions.index]
    for column in ("outcome", "subtype"):
        if column not in actions:
            actions[column] = pd.NA
        actions[column] = actions[column].astype("string").str.strip().str.casefold().replace("", pd.NA)
    # Penalties terminate a sequence, but their set-piece conversion is outside this baseline.
    penalty = actions["event_type"].eq("shot") & actions["subtype"].eq("penalty").fillna(False)
    actions.loc[penalty, "event_type"] = "penalty"
    if actions[MATCH + ["event_id"]].isna().any().any() or actions.duplicated(MATCH + ["event_id"]).any():
        raise ValueError("xT requires unique action IDs within each source and match.")
    if "possession_team_id" in actions:
        owner = actions["possession_team_id"].astype("string")
        actor = actions["team_id"].astype("string")
        actions = actions.loc[owner.isna() | owner.eq(actor).fillna(False)].copy()

    start = ["attack_x_m", "attack_y_m"]
    end = ["end_attack_x_m", "end_attack_y_m"]
    if set(start).issubset(actions.columns):
        columns = start + end
    elif (actions["source"].eq("statsbomb").fillna(False).all()
          and "coordinate_frame" in actions
          and actions["coordinate_frame"].eq("provider_relative").fillna(False).all()):
        columns = ["x_m", "y_m", "end_x_m", "end_y_m"]
        if missing := set(columns[:2]).difference(actions.columns):
            raise ValueError(f"Missing xT coordinates: {sorted(missing)}")
    elif actions.empty:
        columns = start + end
    else:
        raise ValueError("Supply actor-oriented attack_x_m and attack_y_m for this event feed.")
    locations = actions.reindex(columns=columns).apply(pd.to_numeric, errors="coerce")
    actions[["start_x_m", "start_y_m", "destination_x_m", "destination_y_m"]] = locations.to_numpy()
    actions["start_cell"] = grid.locate(locations.iloc[:, 0], locations.iloc[:, 1])
    actions["end_cell"] = grid.locate(locations.iloc[:, 2], locations.iloc[:, 3])
    outcome = actions["outcome"]
    complete = outcome.isin({"complete", "completed", "success", "successful"})
    move = actions["event_type"].isin(["pass", "carry"])
    # StatsBomb carries have location and destination, with no explicit success field.
    retained_carry = (actions["source"].eq("statsbomb") & actions["event_type"].eq("carry") & outcome.isna())
    actions["is_move"] = move
    actions["successful_move"] = move & (complete | retained_carry) & actions["end_cell"].ge(0)
    known_shot = actions["event_type"].eq("shot") & outcome.isin(NON_GOAL_OUTCOMES | {"goal"})
    actions["goal"] = outcome.eq("goal").where(known_shot).astype("Int8")
    return actions.reset_index(drop=True)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0)


def fit_xt(
    events: pd.DataFrame, grid: Grid = Grid(), *, tolerance: float = 1e-10, max_iterations: int = 2000,
) -> XTModel:
    """Fit a Markov value equation using empirical action and transition counts."""
    if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Use a positive tolerance and iteration limit.")
    actions = prepare_actions(events, grid)
    valid_start = actions["start_cell"].ge(0)
    shot = actions["event_type"].eq("shot")
    actions = actions.loc[valid_start & (~shot | actions["goal"].notna()) & actions["event_type"].ne("penalty")]
    if actions.empty:
        raise ValueError("No eligible actions with valid starting locations.")
    starts = actions["start_cell"].to_numpy(dtype=int)
    moves = actions["is_move"].to_numpy(dtype=bool)
    successful = actions["successful_move"].to_numpy(dtype=bool)
    shots = actions["event_type"].eq("shot").to_numpy(dtype=bool)
    goals = actions["goal"].eq(1).fillna(False).to_numpy(dtype=bool)
    action_count = np.bincount(starts, minlength=grid.size)
    shot_count = np.bincount(starts[shots], minlength=grid.size)
    goal_count = np.bincount(starts[goals], minlength=grid.size)
    move_count = np.bincount(starts[moves], minlength=grid.size)
    transition_count = np.zeros((grid.size, grid.size), dtype=int)
    ends = actions["end_cell"].to_numpy(dtype=int)
    np.add.at(transition_count, (starts[successful], ends[successful]), 1)
    transition = _ratio(transition_count, move_count[:, None])
    p_shot, p_goal, p_move = _ratio(shot_count, action_count), _ratio(goal_count, shot_count), _ratio(move_count, action_count)
    immediate = p_shot * p_goal
    continuation = p_move[:, None] * transition
    values = np.zeros(grid.size)
    for iteration in range(1, max_iterations + 1):
        updated = immediate + continuation @ values
        if np.max(np.abs(updated - values)) <= tolerance:
            return XTModel(grid, updated, p_shot, p_goal, p_move, transition, action_count, iteration)
        values = updated
    raise RuntimeError(f"xT did not converge within {max_iterations} iterations.")


def score_xt(events: pd.DataFrame, model: XTModel) -> pd.DataFrame:
    """Score successful passes and carries by the change in threat between cells."""
    actions = prepare_actions(events, model.grid)
    actions["start_xt"] = np.nan
    actions["end_xt"] = np.nan
    has_start = actions["start_cell"].ge(0)
    scorable = has_start & actions["successful_move"]
    actions.loc[has_start, "start_xt"] = model.values[actions.loc[has_start, "start_cell"].to_numpy(dtype=int)]
    actions.loc[scorable, "end_xt"] = model.values[actions.loc[scorable, "end_cell"].to_numpy(dtype=int)]
    actions["xt_added"] = actions["end_xt"] - actions["start_xt"]
    return actions


def aggregate_xt(scored: pd.DataFrame, *, by_player: bool = False, by_period: bool = False) -> pd.DataFrame:
    """Sum net and positive xT by match, optionally by player and period."""
    keys = MATCH + ["team_id"] + (["period"] if by_period else []) + (["player_id"] if by_player else [])
    rows = scored.loc[scored["xt_added"].notna()].copy()
    rows["positive_xt"] = rows["xt_added"].clip(lower=0)
    return rows.groupby(keys, observed=True, dropna=False).agg(
        scored_moves=("xt_added", "size"), net_xt=("xt_added", "sum"), positive_xt=("positive_xt", "sum"),
    ).reset_index()


def save_xt(model: XTModel, path: Path | str) -> None:
    """Save the numeric model and grid dimensions in a compressed NumPy archive."""
    with Path(path).open("wb") as destination:
        np.savez_compressed(
            destination, version=1, nx=model.grid.nx, ny=model.grid.ny,
            pitch=[model.grid.pitch.length, model.grid.pitch.width], values=model.values,
            shot_probability=model.shot_probability, goal_probability=model.goal_probability,
            move_probability=model.move_probability, transition=model.transition,
            action_counts=model.action_counts, iterations=model.iterations,
        )


def load_xt(path: Path | str) -> XTModel:
    """Load an xT archive without deserializing Python objects."""
    with np.load(path, allow_pickle=False) as data:
        if int(data["version"]) != 1:
            raise ValueError("Unsupported xT archive version.")
        grid = Grid(int(data["nx"]), int(data["ny"]), Pitch(*data["pitch"].tolist()))
        vectors = [data[key] for key in ("values", "shot_probability", "goal_probability", "move_probability")]
        if any(vector.shape != (grid.size,) for vector in vectors) or data["transition"].shape != (grid.size, grid.size):
            raise ValueError("Saved xT arrays do not match the grid dimensions.")
        return XTModel(grid, *vectors, data["transition"], data["action_counts"], int(data["iterations"]))
