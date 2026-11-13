from typing import TypedDict

import numpy as np
import pandas as pd

import examples.inventory.stock as stock


class Simulation(TypedDict):
    stock: pd.Series
    summary: pd.DataFrame


def handle(history: str = 'sample', sku: str = '', service_level: float = 95.0, holding_rate: float = 25.0,
           order_cost: float = 50.0) -> Simulation:
    '''
    One product's stock day by day through its history, run under its reorder-point policy, such
    as for the product a viewer selected in inventory.policy's table: how low it gets, when
    orders arrive, and how often it runs out.

    The run replays the product's actual daily demand. It starts with the reorder point plus one
    order in stock. Each day, the orders due arrive first, then the day's demand is served from
    the stock on hand, and what can't be served is lost. Then, while the stock on hand and on
    order is at or below the reorder point, an order of the EOQ goes out, to arrive after the
    lead time: at the start of the day the lead time later, or, for a lead time of 0 days (same-day
    delivery, or a blank one), at the start of the next day, as for 1 day. The policy comes from the same history, as inventory.policy computes it, so a
    product whose demand swings with the seasons runs short in its busy season: the policy
    assumes the year's average demand throughout.

    Args:
        history: "sample" for the made-up hardware store's 50 products in 2025, or the name or
            http(s) URL of a CSV file of daily demand, as inventory.policy reads.
        sku: the product's SKU, such as SKU-019, as utils.selection.row_value reads it from the
            table's selection; the product of highest annual value when left empty, as when
            nothing is selected.
        service_level: the policy's service level, in %, as inventory.policy takes it.
        holding_rate: the cost of holding stock for a year, in % of its unit cost.
        order_cost: the cost of placing one order.

    Returns:
        stock: a timeseries indexed by (timestamp, id), each day at midnight UTC, with the ids
            "<product> on hand" (the units left at the day's end), "Reorder point" and "Safety
            stock".
        summary: a DataFrame of the run, one row per measure, with the columns measure and value:
            the policy, the fill rate (the share of the units demanded that were
            served, in %), the cycle service level targeted, which is service_level, and achieved
            (the share of replenishment cycles that ended without running out, in %), the days
            with demand it couldn't serve, the orders placed, the average
            stock in units and in value, and the year's holding and ordering cost.
    '''
    table = stock.history(history)
    picked = stock.pick(table, sku)
    policy = stock.policies(table, service_level, holding_rate, order_cost).set_index('sku').loc[picked]
    days = table[table['sku'] == picked]
    demand = days['units'].to_numpy(dtype=float)
    lead = int(policy['lead_time_days'])
    reorder, quantity = float(policy['reorder_point']), float(policy['order_quantity'])
    on_hand = reorder + quantity
    arriving = np.zeros(len(demand) + lead + 1)
    on_order = 0.0
    level, lost, short_days, cycles, short_cycles, short = [], 0.0, 0, 0, 0, False
    for day, wanted in enumerate(demand):
        if arriving[day]:
            on_hand += arriving[day]
            on_order -= arriving[day]
            cycles += 1
            short_cycles += short
            short = False
        served = min(on_hand, wanted)
        on_hand -= served
        if served < wanted:
            lost += wanted - served
            short_days += 1
            short = True
        while on_hand + on_order <= reorder:
            # An order goes out after the day's arrivals were taken in, so it arrives a day later at
            # the soonest
            arriving[day + max(lead, 1)] += quantity
            on_order += quantity
        level.append(on_hand)
    level = np.asarray(level)
    stamps = pd.DatetimeIndex(days['date'])
    ids = [f'{policy["product"]} on hand', 'Reorder point', 'Safety stock']
    frame = pd.DataFrame({ids[0]: level, ids[1]: reorder, ids[2]: float(policy['safety_stock'])},
                         index=pd.Index(stamps, name='timestamp')).rename_axis(columns='id')
    orders = int(round(arriving.sum() / quantity)) if quantity else 0
    years = len(demand) / 365
    unit_cost = float(policy['unit_cost'])
    holding = level.mean() * unit_cost * holding_rate / 100
    summary = [
        ('Reorder point (units)', reorder),
        ('Order quantity, the EOQ (units)', quantity),
        ('Safety stock (units)', float(policy['safety_stock'])),
        ('Lead time (days)', float(lead)),
        ('Fill rate (%)', (1 - lost / demand.sum()) * 100 if demand.sum() else 100.0),
        ('Cycle service level targeted (%)', float(service_level)),
        ('Cycle service level achieved (%)', (1 - short_cycles / cycles) * 100 if cycles else 100.0),
        ('Days out of stock', float(short_days)),
        ('Orders placed', float(orders)),
        ('Average stock (units)', level.mean()),
        ('Average stock value', level.mean() * unit_cost),
        ('Holding and ordering cost a year', holding + orders / years * order_cost if years else holding),
    ]
    return Simulation(
        stock=frame.stack(future_stack=True).astype(float),
        summary=pd.DataFrame({'measure': [name for name, _ in summary],
                              'value': [round(float(value), 2) for _, value in summary]}),
    )


input_fixtures = dict(history='sample', sku='SKU-019')
