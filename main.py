"""ЛР № 4. Сравнение устойчивости МАС курьерской доставки."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean

from delivery import SCENARIOS, Order, Simulation


MODES = ("baseline", "protected")


@dataclass(frozen=True)
class Result:
    scenario: str
    mode: str
    orders: int
    delivered: int
    delivered_pct: float
    on_time: int
    on_time_pct: float
    recovery: int
    mean_delivery_min: float | None
    last_delivery_min: int | None
    messages: int
    peak_occupancy: int
    slot_overlap_pairs: int
    closed_edge_entries: int


def measures(name: str, mode: str, model: Simulation) -> Result:
    delivered = [o for o in model.orders if o.delivered_at is not None]
    on_time = sum(o.delivered_at <= o.deadline for o in delivered)
    n = len(model.orders)
    # Незакрытый интервал хранения остаётся открытым до конца наблюдения.
    end = model.time + 1
    stored = [o for o in model.orders if o.granted_at is not None]
    overlaps = sum(max(a.granted_at, b.granted_at) < min(a.picked_up_at or end, b.picked_up_at or end)
                   for a, b in combinations(stored, 2))
    blocked_entries = sum(
        any(entry.edge in {frozenset(edge) for edge in closure.edges}
            and closure.starts <= entry.time and (closure.ends is None or entry.time < closure.ends)
            for closure in model.plan.closures)
        for entry in model.road_entries
    )
    return Result(
        name, mode, n, len(delivered), 100 * len(delivered) / n, on_time, 100 * on_time / n,
        n - len(delivered),
        mean(o.delivered_at - o.request.released for o in delivered) if delivered else None,
        max((o.delivered_at for o in delivered), default=None), model.messages, model.peak_occupancy,
        overlaps, blocked_entries,
    )


def order_result(name: str, mode: str, order: Order) -> dict:
    return {"scenario": name, "mode": mode, "order": order.id, "released": order.request.released,
            "destination": order.request.destination, "deadline": order.deadline,
            "requested_at": order.requested_at, "granted_at": order.granted_at,
            "picked_up_at": order.picked_up_at, "delivered_at": order.delivered_at,
            "state": order.state, "on_time": int(order.delivered_at is not None and order.delivered_at <= order.deadline),
            "version": order.version, "holder": order.holder, "last_authorized": order.authorized,
            "reason": order.failure}


def show_summary(results: list[Result]) -> None:
    print("Сценарий      Режим      Доставлено  В срок  RECOVERY  Tср     Tпосл  Сообщ.  Пик  Пересеч.  Закр.")
    for r in results:
        average_time = f"{r.mean_delivery_min:.2f}" if r.mean_delivery_min is not None else "—"
        last_time = str(r.last_delivery_min) if r.last_delivery_min is not None else "—"
        print(f"{r.scenario:<14}{r.mode:<11}{f'{r.delivered}/{r.orders}':<12}{r.on_time:<8}"
              f"{r.recovery:<10}{average_time:<8}{last_time:<7}{r.messages:<8}{r.peak_occupancy:<5}"
              f"{r.slot_overlap_pairs:<10}{r.closed_edge_entries}")
    print("Tср — среднее время доставленных заказов, Tпосл — время последней доставки, "
          "Закр. — въезды на закрытые участки. Время в модельных минутах.")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all")
    parser.add_argument("--mode", choices=("compare", *MODES), default="compare")
    parser.add_argument("--trace", action="store_true", help="показать ход симуляции")
    parser.add_argument("--csv", type=Path, help="записать сводные метрики")
    parser.add_argument("--orders-csv", type=Path, help="записать результаты по заказам")
    args = parser.parse_args()
    modes = MODES if args.mode == "compare" else (args.mode,)
    names = SCENARIOS if args.scenario == "all" else (args.scenario,)
    results = []
    order_rows = []
    for name in names:
        for mode in modes:
            if args.trace:
                print(f"\n=== {name} | {mode} ===")
            model = Simulation(SCENARIOS[name], protected=mode == "protected", trace=args.trace)
            model.run()
            results.append(measures(name, mode, model))
            if args.orders_csv:
                order_rows.extend(order_result(name, mode, order) for order in model.orders)
    if args.trace:
        print()
    show_summary(results)
    if args.csv:
        write_csv(args.csv, [asdict(result) for result in results])
    if args.orders_csv:
        write_csv(args.orders_csv, order_rows)


if __name__ == "__main__":
    main()
