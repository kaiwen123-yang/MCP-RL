"""A confirmed local event survives contacts later on the return leg."""
def confirmed(history,act):
    if not (act['chosen'] is not None and act['outcome']=='sustained_reload' and history['sustained']):
        return False
    onset=history['first_sustained_onset_s']
    if onset is None:
        return False
    first=round(onset*5000)
    end=first+200
    intrusion=history['interference_s']
    if intrusion is not None and round(intrusion*5000)<=end:
        return False
    return any(x['event']=='sustained_reload' and round(x['onset_s']*5000)==first
               and round(x['t']*5000)==end for x in history['events'])
