import pandas as pd

import examples.sites.towns as towns_


def handle(towns: pd.DataFrame, warehouse: str = '', warehouses: int = 3) -> pd.DataFrame:
    '''
    The towns one warehouse serves, for a table, such as the warehouse selected in
    sites.locate's table: each with its demand and its distance, farthest first.
    sites.locate describes k-medians.

    Args:
        towns: one row per town with the columns town, x_km and y_km, and optionally demand,
            such as sites.sample_towns gives.
        warehouse: the warehouse, such as W2; the one with the most demand when left empty, as
            when nothing is selected.
        warehouses: how many warehouses, 1 to 12; 3 when left empty.

    Returns:
        A DataFrame with one row per town the warehouse serves, farthest first, with the columns
        warehouse, town, demand, km and share (of the warehouse's demand, in %).
    '''
    table = towns_.towns(towns)
    towns_.check(warehouses, table, 'sites.served')
    result = towns_.place(table, warehouses)
    names = [f'W{j + 1}' for j in range(len(result['sites']))]
    name = (warehouse or '').strip()
    if not name:
        loads = [table.loc[result['nearest'] == j, 'demand'].sum() for j in range(len(names))]
        name = names[max(range(len(names)), key=lambda j: loads[j])]
    if name not in names:
        raise KeyError(f'sites.served: no warehouse {name!r}; there are {names}.')
    mine = table[result['nearest'] == names.index(name)].assign(km=result['distance'][result['nearest'] ==
                                                                                       names.index(name)])
    out = pd.DataFrame({'warehouse': name, 'town': mine['town'], 'demand': mine['demand'], 'km': mine['km'].round(1),
                        'share': (mine['demand'] / mine['demand'].sum() * 100).round(1)})
    return out.sort_values(['km', 'town'], ascending=[False, True], kind='stable').reset_index(drop=True)


input_fixtures = dict(towns=towns_.sample().head(15), warehouse='W1', warehouses=2)
