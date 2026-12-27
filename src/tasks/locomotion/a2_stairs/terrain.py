# Copyright (c) 2026-2027 zh
"""物理踏板、接触查询及课程采样共用同一行号。"""

from dataclasses import dataclass

import mujoco
import torch
from mjlab.terrains import BoxFlatTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import TerrainGeometry

from ..go2_supermimic.mdp.a2_course import HALF_WIDTH, THICKNESS
from ..go2_supermimic.mdp.terrains import TerrainMap, TerrainSurface


@dataclass(frozen=True)
class Flight:
    count: int
    rise: float
    tread: float

    def __post_init__(self):
        if not (0 <= self.count <= 40 and 0 < self.rise <= .20 and .2 <= self.tread <= .30):
            raise ValueError("Invalid flight dimensions")

    @property
    def edge(self):
        return max(0, self.count - 1) * self.tread / 2

    def slabs(self):
        # 最后一级与顶台一体，地面由 BoxFlatTerrainCfg 创建。
        return [(-self.edge + i*self.tread,
                 -self.edge + (i+1)*self.tread if i+1 < self.count else 16.,
                 (i+1)*self.rise) for i in range(self.count)]


COURSES = (
    (Flight(0, .10, .30),),
    (Flight(1, .10, .30), Flight(2, .12, .28)),
    (Flight(2, .15, .26), Flight(3, .17, .24)),
    (Flight(3, .20, .20), Flight(6, .20, .20)),
    (Flight(6, .20, .20), Flight(12, .20, .20)),
    (Flight(20, .20, .20), Flight(40, .20, .20)),
    (Flight(40, .20, .20),),
)
FLIGHTS = tuple(dict.fromkeys(f for stage in COURSES for f in stage))
TARGET = FLIGHTS[-1]


@dataclass
class Curriculum:
    stage: int = 0
    streak: int = 0

    def check(self, successes, total, *, hardest_success=None, hardest_episodes=None, gait_ok=True):
        if not 0 <= successes <= total or total <= 0:
            raise ValueError("Invalid full-route counts")
        if hardest_episodes is None and hardest_success is None:
            hardest_success, hardest_episodes = successes, total
        if (hardest_episodes is None or hardest_success is None
                or not 0 < hardest_episodes <= total or not 0 <= hardest_success <= min(hardest_episodes, successes)
                or successes-hardest_success > total-hardest_episodes):
            raise ValueError("Invalid hardest-route counts")
        passed = gait_ok and successes*5 >= total*4 and hardest_success*5 >= hardest_episodes*4
        self.streak = self.streak + 1 if passed else 0
        if self.streak >= 2:
            self.stage = min(self.stage + 1, len(COURSES)-1)
            self.streak = 0

    def weights(self, device):
        weights = torch.zeros(len(FLIGHTS), device=device)
        if self.stage == 0:
            # 平地阶段 80% 平地往返 + 20% 入门梯预览。
            weights[0] = .80
            for flight in COURSES[1]:
                weights[FLIGHTS.index(flight)] += .20 / len(COURSES[1])
            return weights
        # 楼梯阶段严格固定 20% 平地往返，其余 80% 全部分配给楼梯，避免 Stage 1 重复计入平地。
        weights[0] = .20
        prev_stage = self.stage - 1 if self.stage >= 2 else self.stage
        next_stage = self.stage + 1 if self.stage + 1 < len(COURSES) else self.stage
        for stage, share in ((self.stage, .50), (prev_stage, .15), (next_stage, .15)):
            choices = COURSES[stage]
            for flight in choices:
                weights[FLIGHTS.index(flight)] += share / len(choices)
        return weights


@dataclass(kw_only=True)
class Stairs(BoxFlatTerrainCfg):
    flights: tuple

    def function(self, difficulty, spec, rng):
        result = super().function(difficulty, spec, rng)
        cx, cy, _ = result.origin
        flight = self.flights[round(difficulty * (len(self.flights)-1))]
        for l, r, h in flight.slabs():
            box = spec.body("terrain").add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(cx+(l+r)/2, cy, h-THICKNESS/2), size=((r-l)/2, HALF_WIDTH, THICKNESS/2))
            result.geometries.append(TerrainGeometry(geom=box))
        return result


class Map(TerrainMap):
    def __init__(self, cfg, flights):
        self.flights = flights
        super().__init__(cfg)

    def make_generator(self, cfg):
        return TerrainGeneratorCfg(seed=cfg.seed, size=(32., 8.), num_rows=len(self.flights),
            num_cols=1, curriculum=True, border_width=.5, border_height=.10, color_scheme="none",
            difficulty_range=(0., 1.), sub_terrains={"roundtrip": Stairs(proportion=1., flights=self.flights)})


class Surface:
    def __init__(self, model, device, terrain):
        self.map = terrain
        self.surface = TerrainSurface.from_model(model, device, terrain)
        self.slabs = torch.zeros(1, terrain.rows, 40, 3, device=device)
        for row, flight in enumerate(terrain.flights):
            if flight.count:
                self.slabs[0, row, :flight.count] = torch.tensor(flight.slabs(), device=device)

    def height_unchecked(self, xy):
        return self.surface.height_unchecked(xy)
