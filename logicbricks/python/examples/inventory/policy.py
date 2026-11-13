import pandas as pd

import examples.inventory.stock as stock


def handle(history: str = 'sample', service_level: float = 95.0, holding_rate: float = 25.0,
           order_cost: float = 50.0) -> pd.DataFrame:
    '''
    Each product's ABC class and reorder-point policy, from its daily demand: how much safety
    stock to hold, the stock level to reorder at, and how much to order (the economic order
    quantity, EOQ), for a table to select a product from.

    ABC analysis ranks the products by their annual value, units a year times unit cost: class A
    is the products that make up the first 80% of the total, B the next 15% and C the rest, so A
    gets the closest watch. For each product, with d its mean daily demand, σ its standard
    deviation, L the lead time in days (1 for a lead time of 0, as the stock is reviewed once a
    day) and z the normal quantile of the service level:
    - safety stock = z × σ × √L, the stock that covers demand above the mean while an order is
      on its way, so that it lasts with probability `service_level`;
    - reorder point = d × L + safety stock: order when the stock on hand and on order falls to it;
    - EOQ = √(2 × D × S / H), with D the units a year, S the cost of an order and H the cost of
      holding a unit for a year, the order size that makes the two costs equal.
    Lead times are taken as fixed, and demand on different days as independent.

    Args:
        history: "sample" for the made-up hardware store's 50 products in 2025 (see the README's
            Sample data), or the name or http(s) URL of a CSV file, as utils.df.read_csv reads,
            with one row per SKU and day and the columns date, sku, units, unit_cost and
            lead_time_days, and optionally product and category.
        service_level: the chance, in %, that a replenishment cycle ends without running out,
            from 50 up to 100; 95 when left empty.
        holding_rate: the cost of holding stock for a year, in % of its unit cost; 25 when left
            empty.
        order_cost: the cost of placing one order, in the unit cost's currency; 50 when left
            empty.

    Returns:
        A DataFrame with one row per product, highest annual value first, with the columns sku,
        product, category, class (A, B or C), annual_value, value_share (its share of the
        total annual value, from 0 to 1, which a table's 0.0% format shows as a %), daily_mean,
        daily_sd, lead_time_days, safety_stock, reorder_point and order_quantity (in units,
        rounded up, but the EOQ rounded).
    '''
    table = stock.policies(stock.history(history), service_level, holding_rate, order_cost)
    out = table[['sku', 'product', 'category', 'class', 'annual_value', 'value_share', 'daily_mean', 'daily_sd',
                 'lead_time_days', 'safety_stock', 'reorder_point', 'order_quantity']].copy()
    out['value_share'] = out['value_share'] / 100
    for column, places in [('annual_value', 0), ('value_share', 4), ('daily_mean', 2), ('daily_sd', 2)]:
        out[column] = out[column].round(places)
    return out.reset_index(drop=True)


input_fixtures = dict(history='sample', service_level=97.5)
