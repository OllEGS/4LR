"""Модель доставки из ЛР № 3 и правила восстановления после сбоев."""

from __future__ import annotations

from collections.abc import Callable, Set
from dataclasses import dataclass
from functools import partial
from heapq import heappop, heappush
from itertools import count


AGING = 8
COURIER_TIMEOUT = 2
ROAD_TIMEOUT = 12

# Карта из ЛР № 1–3. Все дороги двусторонние, веса в минутах.
ROADS = {
    ("W", "H"): 4, ("H", "D"): 5, ("W", "D"): 12,
    ("B", "W"): 6, ("B", "H"): 3, ("W", "J"): 6, ("J", "D"): 7,
}


def shortest_path(start: str, goal: str, closed: Set[frozenset[str]] = frozenset()) -> tuple[int, tuple[str, ...]] | None:
    """Дейкстра по двусторонней сети с положительными весами."""
    frontier = [(0, (start,))]
    settled = set()
    while frontier:
        minutes, path = heappop(frontier)
        vertex = path[-1]
        if vertex in settled:
            continue
        if vertex == goal:
            return minutes, path
        settled.add(vertex)
        for (left, right), cost in ROADS.items():
            if frozenset((left, right)) in closed:
                continue
            neighbor = {left: right, right: left}.get(vertex)
            if neighbor is not None and neighbor not in settled:
                heappush(frontier, (minutes + cost, path + (neighbor,)))
    return None


@dataclass(frozen=True)
class Request:
    released: int
    destination: str
    storage: int
    allowance: int


WORKLOAD = (
    Request(0, "J", 5, 32), Request(0, "D", 5, 17), Request(0, "B", 2, 13),
    Request(0, "D", 3, 24), Request(2, "J", 2, 26), Request(3, "B", 4, 21),
    Request(6, "D", 3, 28),
)


@dataclass
class Order:
    number: int
    request: Request
    holder: str = "W"
    version: int = 0
    state: str = "NEW"
    authorized: str | None = None
    failure: str = ""
    requested_at: int | None = None
    granted_at: int | None = None
    picked_up_at: int | None = None
    delivered_at: int | None = None

    @property
    def id(self) -> str:
        return f"O{self.number}"

    @property
    def client(self) -> str:
        return f"C{self.number}"

    @property
    def primary(self) -> str:
        return f"K{self.number}"

    @property
    def reserve(self) -> str:
        return f"R{self.number}"

    @property
    def spare(self) -> str:
        return f"S{self.number}"

    @property
    def deadline(self) -> int:
        return self.request.released + self.request.allowance

    @property
    def queue_key(self) -> tuple[int, int]:
        return self.requested_at, self.number

@dataclass(frozen=True)
class RoadClosure:
    starts: int
    ends: int | None
    edges: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class FaultPlan:
    hub_down: tuple[int, int] | None = None
    courier_down: tuple[int, int] | None = None
    spare_available: bool = True
    closures: tuple[RoadClosure, ...] = ()


ROAD_CLOSED = RoadClosure(8, None, (("H", "D"),))
SCENARIOS = {
    "control": FaultPlan(),
    "courier-out": FaultPlan(courier_down=(8, 2)),
    "hub-out": FaultPlan(hub_down=(4, 11)),
    "road-closed": FaultPlan(closures=(ROAD_CLOSED,)),
    "isolation": FaultPlan(closures=(RoadClosure(8, 17, (("H", "D"), ("W", "D"), ("J", "D"))),)),
    "combined": FaultPlan(hub_down=(7, 12), courier_down=(8, 2), closures=(ROAD_CLOSED,)),
    "no-spare": FaultPlan(courier_down=(8, 2), spare_available=False),
}


@dataclass(frozen=True)
class Lease:
    order_id: str
    ready_at: int
    version: int


@dataclass(frozen=True)
class Pickup:
    order: Order
    courier: str
    version: int


@dataclass(frozen=True)
class RouteWait:
    order: Order
    courier: str
    version: int
    position: str


@dataclass(frozen=True)
class RoadEntry:
    order_id: str
    time: int
    edge: frozenset[str]


class Hub:
    def __init__(self) -> None:
        self.waiting: list[Order] = []
        self.cell: Lease | None = None
        self.paused_pickup: Pickup | None = None

    @staticmethod
    def slack(order: Order, now: int) -> int:
        travel, _ = shortest_path("H", order.request.destination)
        return order.deadline - now - order.request.storage - travel

    def request(self, model: Simulation, order: Order, courier: str, version: int) -> None:
        if order.state != "TO_HUB" or (order.holder, order.version) != (courier, version):
            raise RuntimeError(f"Заявка на {order.id} отклонена по состоянию или полномочиям")
        model.send(courier, "H", "REQUEST_SLOT",
                   f"{order.id}, v{version}, адрес {order.request.destination}, "
                   f"срок t={order.deadline}, ячейка на {order.request.storage} мин")
        order.requested_at = model.time
        order.state = "WAITING"
        self.waiting.append(order)
        model.send("H", courier, "QUEUED", order.id)
        model.schedule(0, self.allocate, model, arbitration=True)

    def allocate(self, model: Simulation) -> None:
        if self.cell is not None or not self.waiting:
            return
        if not model.hub_online:
            model.log("H: приём приостановлен. Грузы остаются у основных курьеров")
            return
        winner, reason = self.choose(model.time)
        if len(self.waiting) > 1 and model.trace:
            candidates = ", ".join(
                f"{order.id} (ожидание {model.time - order.requested_at}, "
                f"запас {self.slack(order, model.time)})" for order in self.waiting
            )
            model.log(f"H: конфликт [{candidates}] → {winner.id}, {reason}")
        self.waiting.remove(winner)
        model.send("H", winner.primary, "GRANT_SLOT",
                   f"{winner.id}, v{winner.version}, {reason}")
        self.handoff(model, winner, winner.primary, winner.version)

    def choose(self, now: int) -> tuple[Order, str]:
        aged = [order for order in self.waiting if now - order.requested_at >= AGING]
        if aged:
            return min(aged, key=lambda order: order.queue_key), "защита от долгого ожидания"
        return min(self.waiting, key=lambda order: (self.slack(order, now), order.queue_key)), "минимальный запас времени"

    def handoff(self, model: Simulation, order: Order, courier: str, version: int) -> None:
        if (not model.hub_online or self.cell is not None or order.state != "WAITING"
                or (order.holder, order.version) != (courier, version)):
            raise RuntimeError(f"Нельзя поместить {order.id} в ячейку")
        model.send(courier, "H", "HANDOFF", f"{order.id}, v{version}")
        order.granted_at = model.time
        order.holder = "H"
        order.state = "STORED"
        model.send("H", "DSP", "AT_HUB", f"{order.id}, v{version}")
        self.assign_pickup(model, order, order.reserve, order.request.storage)

    def assign_pickup(self, model: Simulation, order: Order, courier: str, delay: int) -> None:
        order.version += 1
        order.authorized = courier
        self.cell = Lease(order.id, model.time + delay, order.version)
        model.send("DSP", courier, "ASSIGN_RESERVE", f"{order.id}, v{order.version}")
        model.send(courier, "DSP", "ACCEPT", f"{order.id}, v{order.version}")
        model.schedule(delay, self.pickup, model, Pickup(order, courier, order.version))

    def pickup(self, model: Simulation, request: Pickup) -> None:
        order, courier, version = request.order, request.courier, request.version
        if (self.cell is None or self.cell.order_id != order.id or model.time < self.cell.ready_at
                or self.cell.version != version or order.version != version
                or order.state != "STORED" or order.holder != "H" or courier != order.authorized):
            raise RuntimeError(f"Отклонена выдача {order.id} курьеру {courier} по версии {version}")
        if not model.hub_online:
            model.log(f"H: выдача {order.id} приостановлена, посылка в ячейке")
            if model.protected:
                self.paused_pickup = request
            return
        if courier in model.unavailable:
            model.send("H", "DSP", "PICKUP_MISSED", f"{order.id}, {courier}, v{version}")
            if model.protected:
                model.schedule(COURIER_TIMEOUT, self.replace_reserve, model, order)
            else:
                model.stop(order, "резервный курьер не прибыл")
            return
        model.send(courier, "H", "PICKUP_HUB", f"{order.id}, v{version}")
        self.cell = None
        order.holder = courier
        order.state = "TO_CLIENT"
        order.picked_up_at = model.time
        model.send("H", "DSP", "PICKED_UP", f"{order.id}, v{version}")
        model.schedule(0, self.allocate, model, arbitration=True)
        _, path = shortest_path("H", order.request.destination)
        model.advance(order, courier, version, path)

    def replace_reserve(self, model: Simulation, order: Order) -> None:
        model.log(f"DSP: истёк тайм-аут выдачи {order.id} ({COURIER_TIMEOUT} мин)")
        if not model.plan.spare_available:
            model.send("DSP", "H", "NO_RESERVE", order.id)
            model.stop(order, "доступного заменяющего курьера нет")
            return
        model.send("DSP", "H", "REASSIGN", f"{order.id}, {order.authorized} → {order.spare}")
        self.assign_pickup(model, order, order.spare, delay=0)

    def resume(self, model: Simulation) -> None:
        request = self.paused_pickup
        self.paused_pickup = None
        if request is not None:
            model.schedule(0, self.pickup, model, request)
        model.schedule(0, self.allocate, model, arbitration=True)


class Simulation:
    def __init__(self, plan: FaultPlan, protected: bool, trace: bool = False):
        self.plan = plan
        self.protected = protected
        self.trace = trace
        self.time = 0
        self.messages = 0
        self.peak_occupancy = 0
        self.hub = Hub()
        self.hub_online = True
        self.unavailable: set[str] = set()
        self.closed: set[frozenset[str]] = set()
        self.route_waits: dict[str, RouteWait] = {}
        self.road_entries: list[RoadEntry] = []
        self.orders = [Order(i, request) for i, request in enumerate(WORKLOAD, 1)]
        self.sequence = count()
        self.events: list[tuple[int, int, int, Callable[[], None]]] = []

    def schedule(self, delay: int, callback: Callable, *args, arbitration: bool = False) -> None:
        # Поступления и освобождения в ту же минуту обрабатываются перед арбитражем.
        heappush(self.events, (self.time + delay, int(arbitration), next(self.sequence),
                               partial(callback, *args)))

    def log(self, detail: str) -> None:
        if self.trace:
            print(f"[{self.time:03} мин] {detail}")

    def send(self, sender: str, receiver: str, verb: str, detail: str) -> None:
        self.messages += 1
        self.log(f"{sender} → {receiver} | {verb} | {detail}")

    def release(self, order: Order) -> None:
        self.send(order.client, "DSP", "REQUEST", f"{order.id}, адрес {order.request.destination}")
        order.version = 1
        self.send("DSP", order.primary, "ASSIGN", f"{order.id}, v{order.version}")
        self.send(order.primary, "W", "PICKUP_W", f"{order.id}, v{order.version}")
        order.holder = order.primary
        order.state = "TO_HUB"
        minutes, path = shortest_path("W", "H")
        self.log(f"{order.primary}: {' → '.join(path)} ({minutes} мин)")
        self.schedule(minutes, self.hub.request, self, order, order.primary, order.version)

    def advance(self, order: Order, courier: str, version: int, path: tuple[str, ...]) -> None:
        if len(path) == 1:
            self.deliver(order, courier, version, path[0])
            return
        start, end = path[:2]
        edge = frozenset((start, end))
        if edge in self.closed:
            self.log(f"{courier}: {order.id}, участок {start}–{end} закрыт в точке {start}")
            if self.protected:
                self.reroute(RouteWait(order, courier, version, start), allow_new_wait=True)
            else:
                self.stop(order, "запланированный участок закрыт")
            return
        duration = ROADS.get((start, end)) or ROADS[(end, start)]
        self.road_entries.append(RoadEntry(order.id, self.time, edge))
        self.log(f"{courier}: {order.id}, {start} → {end} ({duration} мин)")
        self.schedule(duration, self.advance, order, courier, version, path[1:])

    def reroute(self, wait: RouteWait, *, allow_new_wait: bool = False) -> None:
        order = wait.order
        route = shortest_path(wait.position, order.request.destination, self.closed)
        if route is not None:
            self.route_waits.pop(order.id, None)
            _, path = route
            self.send(wait.courier, "DSP", "ROUTE_UPDATE", f"{order.id}, {' → '.join(path)}")
            self.advance(order, wait.courier, wait.version, path)
        elif allow_new_wait:
            self.route_waits[order.id] = wait
            self.send(wait.courier, "DSP", "ROUTE_WAIT", f"{order.id}, позиция {wait.position}")
            self.schedule(ROAD_TIMEOUT, self.expire_route, wait)

    def expire_route(self, wait: RouteWait) -> None:
        if self.route_waits.get(wait.order.id) is wait:
            del self.route_waits[wait.order.id]
            self.stop(wait.order, f"маршрут не найден за {ROAD_TIMEOUT} мин")

    def deliver(self, order: Order, courier: str, version: int, position: str) -> None:
        if (order.state != "TO_CLIENT" or (order.holder, order.version) != (courier, version)
                or courier != order.authorized or position != order.request.destination):
            raise RuntimeError(f"Нельзя подтвердить доставку {order.id}")
        order.state = "DELIVERED"
        order.holder = order.client
        order.delivered_at = self.time
        self.send(courier, "DSP", "DELIVERED", f"{order.id}, v{version}")
        self.send("DSP", order.client, "INFORM", f"{order.id}, DELIVERED")

    def stop(self, order: Order, reason: str) -> None:
        order.state = "RECOVERY"
        order.failure = reason
        self.send("DSP", order.client, "INFORM", f"{order.id}, RECOVERY, держатель {order.holder}, {reason}")

    def set_hub(self, online: bool) -> None:
        self.hub_online = online
        if not online:
            self.log("СБОЙ H: приём и выдача остановлены")
            return
        self.log("ВОССТАНОВЛЕНИЕ H: приём и выдача доступны")
        if self.protected:
            self.send("H", "DSP", "HUB_READY", "возобновление работы")
            self.hub.resume(self)

    def fail_courier(self, number: int) -> None:
        name = f"R{number}"
        self.unavailable.add(name)
        self.log(f"СБОЙ {name}: резервный курьер недоступен")

    def set_roads(self, edges: tuple[tuple[str, str], ...], closed: bool) -> None:
        keys = [frozenset(edge) for edge in edges]
        label = ", ".join("–".join(edge) for edge in edges)
        if closed:
            self.closed.update(keys)
            self.log(f"СБОЙ ДОРОГ: закрыты {label}")
            return
        self.closed.difference_update(keys)
        self.log(f"ВОССТАНОВЛЕНИЕ ДОРОГ: открыты {label}")
        if self.protected:
            self.send("ROAD", "DSP", "ROAD_OPEN", label)
            for wait in tuple(self.route_waits.values()):
                self.reroute(wait)

    def setup_faults(self) -> None:
        if self.plan.hub_down:
            starts, ends = self.plan.hub_down
            self.schedule(starts, self.set_hub, False)
            self.schedule(ends, self.set_hub, True)
        if self.plan.courier_down:
            time, number = self.plan.courier_down
            self.schedule(time, self.fail_courier, number)
        for closure in self.plan.closures:
            self.schedule(closure.starts, self.set_roads, closure.edges, True)
            if closure.ends is not None:
                self.schedule(closure.ends, self.set_roads, closure.edges, False)

    def verify_state(self) -> None:
        stored = [order.id for order in self.orders if order.holder == "H"]
        expected = [self.hub.cell.order_id] if self.hub.cell else []
        if stored != expected:
            raise RuntimeError(f"Учёт грузов не совпадает с состоянием ячейки: {stored}")
        self.peak_occupancy = max(self.peak_occupancy, len(stored))

    def run(self) -> None:
        self.setup_faults()
        for order in self.orders:
            self.schedule(order.request.released, self.release, order)
        while self.events:
            self.time, _, _, callback = heappop(self.events)
            callback()
            self.verify_state()
        for order in self.orders:
            if order.state == "WAITING":
                reason = "ячейка осталась занята" if self.hub.cell else "приём не возобновлён"
                self.stop(order, reason)
            elif order.state == "STORED":
                self.stop(order, "выдача не возобновлена")
        self.verify_state()
        if any(o.state not in {"DELIVERED", "RECOVERY"} for o in self.orders):
            raise RuntimeError("В прогоне остались заказы без итогового состояния")
