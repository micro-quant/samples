import pandas as pd

import examples.survival.trial as trial


def handle() -> pd.DataFrame:
    '''
    A made-up clinical trial, for the other survival bricks: 400 patients randomised 1:1 to a
    control arm or a new treatment, each with the months from randomisation to the event, such
    as the disease progressing, or to their last visit, when they're censored. The treatment
    lowers the hazard of the event by about a third, more in patients under 65. It's generated
    from a fixed seed, so it's the same on every run, and nobody's real data is in it.

    Returns:
        One row per patient with the columns patient (P001 to P400), arm (Control or Treatment),
        age, sex (F or M), months (to a tenth) and event (1 for the event, 0 for censored).
    '''
    return trial.sample()


input_fixtures = dict()
