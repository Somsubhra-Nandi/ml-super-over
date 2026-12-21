"""Read only the five supplied tables used in this analysis."""
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
def load(path):
    path=Path(path)
    names=['train','test','players','venues','teams']
    if path.is_dir():
        ds=[pd.read_csv(path/(name+'.csv')) for name in names]
    else:
        with ZipFile(path) as z:
            ds=[pd.read_csv(z.open(name+'.csv')) for name in names]
    d,t,p,v,teams=ds
    return d,t,p.set_index('player_id'),v.set_index('venue_id'),teams.set_index('team_id')
