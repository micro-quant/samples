def handle() -> [str]:
    '''Returns a simple list of BLS IDs

    Eight seasonally adjusted consumer price index series (CPI-U): all items, food, energy,
    all items less food and energy, and some of their components. Use them as ids for bls.bls_ts.
    '''
    # TBD we might want to return a map and/or better make this dynamic to convert inputs to codes
    return ['CUSR0000SA0', 'CUSR0000SAF1', 'CUSR0000SA0E', 'CUSR0000SA0L1E', 'CUSR0000SACL1E', 'CUSR0000SASLE', 'CUSR0000SAH1', 'CUSR0000SA0L12E']
