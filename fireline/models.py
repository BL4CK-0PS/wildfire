from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
import hashlib
import json
import math
import numpy as np

GRID_SIZE = 64
N = GRID_SIZE  # Backward-compatible alias used by existing modules.
CELL_SIZE_M = 100.0
CELL_AREA_HA = (CELL_SIZE_M * CELL_SIZE_M) / 10_000.0
TICK_MINUTES = 10.0
BURNED_THRESHOLD = 0.2


class BurnState(IntEnum):
    UNBURNED = 0
    BURNING = 1
    BURNED = 2
    EXTINGUISHED = 3


class UnitKind(str, Enum):
    CREW = "crew"
    ENGINE = "engine"
    DOZER = "dozer"
    AERIAL = "aerial"


class TaskType(str, Enum):
    HOLD = "hold"
    MOVE = "move"
    SUPPRESS = "suppress"
    FIREBREAK = "firebreak"
    REFILL = "refill"


def wind_components(speed: float, dir_deg: float) -> tuple[float, float]:
    """Convert wind speed (m/s) and compass TO-direction (0=N, 90=E) to (u_east, v_north)."""
    theta = math.radians(dir_deg)
    return speed * math.sin(theta), speed * math.cos(theta)


def upsample(grid, size: int) -> np.ndarray:
    """Bilinear resize of a square grid whose corners match the output corners."""
    coarse = np.asarray(grid, dtype=np.float64)
    at, to = np.linspace(0, 1, coarse.shape[0]), np.linspace(0, 1, size)
    rows = np.array([np.interp(to, at, row) for row in coarse])
    return np.array([np.interp(to, at, col) for col in rows.T]).T.astype(np.float32)


def generate_elevation(rng: np.random.Generator, size: int = N) -> np.ndarray:
    """Generate smooth rolling terrain elevation (meters) with realistic slopes."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    yn = ys / float(size)
    xn = xs / float(size)

    elev = np.full((size, size), 150.0, dtype=np.float32)
    # Deterministic gentle ridge + two rolling hills so slope sensitivity is meaningful.
    p1 = float(rng.uniform(0, 2 * math.pi))
    p2 = float(rng.uniform(0, 2 * math.pi))
    elev += 45.0 * np.sin(2.0 * math.pi * xn + p1) * np.cos(math.pi * yn)
    elev += 35.0 * np.cos(2.0 * math.pi * yn + p2)
    for _ in range(3):
        cy = float(rng.uniform(0.15, 0.85)) * size
        cx = float(rng.uniform(0.15, 0.85)) * size
        amp = float(rng.uniform(35.0, 90.0))
        sigma = float(rng.uniform(7.0, 14.0))
        dist2 = (ys - cy) ** 2 + (xs - cx) ** 2
        elev += (amp * np.exp(-dist2 / (2.0 * sigma * sigma))).astype(np.float32)
    return elev.astype(np.float32)


@dataclass
class Scenario:
    seed: int = 7
    steps: int = 48
    wind_speed: float = 5.0
    wind_dir_deg: float = 90.0
    moisture: float = 0.25
    substeps: int = 4
    ignitions: tuple = ((32, 20),)
    assets: tuple = ((32, 52), (12, 48), (50, 48))
    scenario_id: str = "default"
    grid_size: int = N
    cell_size_m: float = CELL_SIZE_M
    tick_minutes: float = TICK_MINUTES
    base_location: tuple[int, int] = (32, 4)
    refill_locations: tuple[tuple[int, int], ...] = (
        (8, 8),
        (55, 8),
        (8, 55),
        (55, 55),
        (32, 4),
    )
    enable_spotting: bool = True
    wind_u: float | None = None
    wind_v: float | None = None
    initial_firebreaks: tuple[tuple[int, int], ...] = ()
    smooth_terrain: bool = True
    # Square grid of real elevations (m), north row first; upsampled to the simulation grid.
    elevation: tuple[tuple[float, ...], ...] | None = None
    # Square grid of fuel load 0..1 from real land cover (0 = water); replaces synthetic fuel.
    fuel: tuple[tuple[float, ...], ...] | None = None

    def resolved_wind(self) -> tuple[float, float]:
        if self.wind_u is not None and self.wind_v is not None:
            return float(self.wind_u), float(self.wind_v)
        return wind_components(self.wind_speed, self.wind_dir_deg)

    def validate(self) -> None:
        if self.grid_size != N:
            raise ValueError(f"Unsupported grid_size {self.grid_size}; canonical grid is {N}x{N}")
        if self.steps < 0:
            raise ValueError(f"steps must be >= 0, got {self.steps}")
        if self.substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {self.substeps}")
        if not math.isfinite(self.cell_size_m) or self.cell_size_m <= 0:
            raise ValueError(f"cell_size_m must be finite and > 0, got {self.cell_size_m}")
        if not math.isfinite(self.tick_minutes) or self.tick_minutes <= 0:
            raise ValueError(f"tick_minutes must be finite and > 0, got {self.tick_minutes}")
        if not math.isfinite(self.wind_speed) or self.wind_speed < 0:
            raise ValueError(f"wind_speed must be finite and >= 0, got {self.wind_speed}")
        if not math.isfinite(self.wind_dir_deg):
            raise ValueError(f"wind_dir_deg must be finite, got {self.wind_dir_deg}")
        if not math.isfinite(self.moisture) or not (0.0 <= self.moisture <= 1.0):
            raise ValueError(f"moisture must be in [0, 1], got {self.moisture}")
        wu, wv = self.resolved_wind()
        if not (math.isfinite(wu) and math.isfinite(wv)):
            raise ValueError("wind_u/wind_v must be finite")
        for label, coords in (
            ("ignitions", self.ignitions),
            ("assets", self.assets),
            ("refill_locations", self.refill_locations),
            ("initial_firebreaks", self.initial_firebreaks),
            ("base_location", (self.base_location,)),
        ):
            for cell in coords:
                if len(cell) != 2:
                    raise ValueError(f"{label} entry must be (row, col), got {cell}")
                r, c = int(cell[0]), int(cell[1])
                if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                    raise ValueError(f"{label} cell {(r, c)} out of bounds [0, {self.grid_size})")

    def config_hash(self) -> str:
        payload = {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "steps": self.steps,
            "grid_size": self.grid_size,
            "cell_size_m": self.cell_size_m,
            "tick_minutes": self.tick_minutes,
            "substeps": self.substeps,
            "wind_speed": self.wind_speed,
            "wind_dir_deg": self.wind_dir_deg,
            "wind_u": self.wind_u,
            "wind_v": self.wind_v,
            "moisture": self.moisture,
            "ignitions": [list(c) for c in self.ignitions],
            "assets": [list(c) for c in self.assets],
            "base_location": list(self.base_location),
            "refill_locations": [list(c) for c in self.refill_locations],
            "initial_firebreaks": [list(c) for c in self.initial_firebreaks],
            "enable_spotting": self.enable_spotting,
            "smooth_terrain": self.smooth_terrain,
        }
        if self.elevation is not None:  # omitted otherwise so existing hashes stay stable
            payload["elevation"] = [list(row) for row in self.elevation]
        if self.fuel is not None:
            payload["fuel"] = [list(row) for row in self.fuel]
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class Unit:
    id: str
    kind: str
    row: int
    col: int
    speed: int
    capacity: float
    remaining: float
    cooldown: int = 0
    target: tuple[int, int] | None = None
    drops: int = 0
    status: str = "idle"
    available: bool = True
    firebreaks_built: int = 0
    travel_distance: float = 0.0
    resource_used: float = 0.0
    refills: int = 0
    move_budget: float = 0.0
    home: tuple[int, int] | None = None

    def copy(self) -> Unit:
        return Unit(
            id=self.id,
            kind=self.kind,
            row=int(self.row),
            col=int(self.col),
            speed=int(self.speed),
            capacity=float(self.capacity),
            remaining=float(self.remaining),
            cooldown=int(self.cooldown),
            target=tuple(self.target) if self.target is not None else None,
            drops=int(self.drops),
            status=self.status,
            available=bool(self.available),
            firebreaks_built=int(self.firebreaks_built),
            travel_distance=float(self.travel_distance),
            resource_used=float(self.resource_used),
            refills=int(self.refills),
            move_budget=float(self.move_budget),
            home=tuple(self.home) if self.home is not None else None,
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "row": int(self.row),
            "col": int(self.col),
            "speed": int(self.speed),
            "capacity": float(self.capacity),
            "remaining": float(self.remaining),
            "cooldown": int(self.cooldown),
            "target": list(self.target) if self.target is not None else None,
            "drops": int(self.drops),
            "status": self.status,
            "available": bool(self.available),
            "firebreaks_built": int(self.firebreaks_built),
            "travel_distance": float(self.travel_distance),
            "resource_used": float(self.resource_used),
            "refills": int(self.refills),
        }


@dataclass(frozen=True)
class ActionAssignment:
    unit_id: str
    task: str
    target: tuple[int, int] | None = None
    resource_cost: float | None = None


@dataclass(frozen=True)
class ActionPlan:
    based_on_state_version: int
    valid_until_tick: int
    assignments: tuple[ActionAssignment, ...] = ()
    plan_id: str = ""
    source: str = "deterministic"


@dataclass(frozen=True)
class ValidationIssue:
    unit_id: str | None
    code: str
    message: str


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    accepted: tuple[ActionAssignment, ...] = ()
    rejected: tuple[ValidationIssue, ...] = ()


@dataclass(frozen=True)
class ActionOutcome:
    unit_id: str
    task: str
    target: tuple[int, int] | None
    executed: bool
    reason: str
    resource_spent: float = 0.0
    cells_affected: int = 0


@dataclass
class SimulationSnapshot:
    """Immutable read-only view of authoritative SimulationState for decision/API/UI layers."""

    tick: int
    state_version: int
    scenario_id: str
    burn_state: np.ndarray
    burn_progress: np.ndarray
    fuel_load: np.ndarray
    fuel_moisture: np.ndarray
    fire_intensity: np.ndarray
    elevation: np.ndarray
    wind_u: np.ndarray
    wind_v: np.ndarray
    firebreak_resistance: np.ndarray
    firebreak: np.ndarray
    suppression: np.ndarray
    burned: np.ndarray
    units: tuple[Unit, ...]
    substep: int = 0
    breach_count: int = 0
    spot_ignitions: int = 0


@dataclass
class State:
    fuel: np.ndarray
    moisture: np.ndarray
    elevation: np.ndarray
    burn: np.ndarray
    intensity: np.ndarray
    burned: np.ndarray
    firebreak: np.ndarray
    suppression: np.ndarray
    tick: int = 0
    burn_state: np.ndarray = field(default_factory=lambda: np.zeros((N, N), dtype=np.uint8))
    firebreak_resistance: np.ndarray = field(
        default_factory=lambda: np.zeros((N, N), dtype=np.float32)
    )
    wind_u: np.ndarray = field(default_factory=lambda: np.zeros((N, N), dtype=np.float32))
    wind_v: np.ndarray = field(default_factory=lambda: np.zeros((N, N), dtype=np.float32))
    state_version: int = 0
    substep: int = 0
    scenario_id: str = "default"
    breach_count: int = 0
    spot_ignitions: int = 0
    units: list[Unit] = field(default_factory=list)

    @property
    def burn_progress(self) -> np.ndarray:
        return self.burn

    @property
    def fuel_load(self) -> np.ndarray:
        return self.fuel

    @property
    def fuel_moisture(self) -> np.ndarray:
        return self.moisture

    @property
    def fire_intensity(self) -> np.ndarray:
        return self.intensity

    @classmethod
    def create(cls, sc: Scenario) -> State:
        sc.validate()
        rng = np.random.default_rng(sc.seed)
        size = sc.grid_size
        fuel = rng.uniform(0.45, 1.0, (size, size)).astype(np.float32)
        moisture = np.clip(
            sc.moisture + rng.normal(0.0, 0.05, (size, size)), 0.05, 0.90
        ).astype(np.float32)
        if sc.smooth_terrain:
            elevation = generate_elevation(rng, size)
        else:
            elevation = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
        if sc.elevation is not None:
            elevation = upsample(sc.elevation, size)
        if sc.fuel is not None:
            fuel = upsample(sc.fuel, size)

        wu, wv = sc.resolved_wind()
        wind_u = np.full((size, size), wu, dtype=np.float32)
        wind_v = np.full((size, size), wv, dtype=np.float32)
        firebreak_resistance = np.zeros((size, size), dtype=np.float32)
        firebreak = np.zeros((size, size), dtype=bool)
        for r, c in sc.initial_firebreaks:
            firebreak_resistance[r, c] = 0.90
            firebreak[r, c] = True

        return cls(
            fuel=fuel,
            moisture=moisture,
            elevation=elevation,
            burn=np.zeros((size, size), dtype=np.float32),
            intensity=np.zeros((size, size), dtype=np.float32),
            burned=np.zeros((size, size), dtype=bool),
            firebreak=firebreak,
            suppression=np.zeros((size, size), dtype=np.float32),
            tick=0,
            burn_state=np.zeros((size, size), dtype=np.uint8),
            firebreak_resistance=firebreak_resistance,
            wind_u=wind_u,
            wind_v=wind_v,
            state_version=0,
            substep=0,
            scenario_id=sc.scenario_id,
            breach_count=0,
            spot_ignitions=0,
            units=[],
        )

    def snapshot(self) -> SimulationSnapshot:
        """Create an immutable snapshot with read-only array copies."""
        def _ro(arr: np.ndarray) -> np.ndarray:
            cp = arr.copy()
            cp.setflags(write=False)
            return cp

        return SimulationSnapshot(
            tick=int(self.tick),
            state_version=int(self.state_version),
            scenario_id=self.scenario_id,
            burn_state=_ro(self.burn_state),
            burn_progress=_ro(self.burn),
            fuel_load=_ro(self.fuel),
            fuel_moisture=_ro(self.moisture),
            fire_intensity=_ro(self.intensity),
            elevation=_ro(self.elevation),
            wind_u=_ro(self.wind_u),
            wind_v=_ro(self.wind_v),
            firebreak_resistance=_ro(self.firebreak_resistance),
            firebreak=_ro(self.firebreak),
            suppression=_ro(self.suppression),
            burned=_ro(self.burned),
            units=tuple(u.copy() for u in self.units),
            substep=int(self.substep),
            breach_count=int(self.breach_count),
            spot_ignitions=int(self.spot_ignitions),
        )
