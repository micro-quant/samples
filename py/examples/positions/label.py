def handle(fund: str, manager: str, strategy: str, substrategy: str) -> str:
    '''
    Builds a title for a selection of positions, such as "AlphaFund / Smith".

    :param fund: The selected fund, or empty.
    :param manager: The selected manager, or empty.
    :param strategy: The selected strategy, or empty.
    :param substrategy: The selected substrategy, or empty.
    :return: The parts that are set, in that order, joined by " / "; empty when none is set.
    '''
    parts = [part for part in (fund, manager, strategy, substrategy) if part is not None and part != '']
    return ' / '.join(parts)

input_fixtures = dict(fund='AlphaFund', manager='Smith', strategy='', substrategy='')
