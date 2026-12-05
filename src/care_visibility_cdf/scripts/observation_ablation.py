"""Default-off observation ablations, independent of every safety flag."""
import os

def no_search():
    return os.environ.get('CARE_AV_NO_VIEW_SEARCH', 'false') == 'true'

def analytic_score():
    return os.environ.get('CARE_AV_ANALYTIC_SCORE', 'false') == 'true'
