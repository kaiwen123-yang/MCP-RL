"""Score the registered engineering task from the simulator's event boundary records."""
import numpy as np


class FootprintEvents:
    def __init__(self, key):
        self.key = tuple(key)
        self.records = []
        self.last_xy = None

    def observe(self, joint, last_serial):
        g = joint.ground
        new = g.event_serial - last_serial
        xy = joint.force_boundary_bottom[:, :2]
        if new:
            for event in g.events[-new:]:
                key = tuple(np.floor(np.asarray(g.xy[event['patch']])/g.cell).astype(int))
                if key == self.key:
                    leg = int(event['leg'])
                    point = self.last_xy[leg] if event['type']=='release' else xy[leg]
                    self.records.append(dict(event, world_key=list(self.key), sole_xy=point.tolist()))
        self.last_xy = xy.copy()

    def score(self, start, end, gap_class, protocol):
        rows = [r for r in self.records if start-1e-8 <= r['time_s'] <= end+1e-8]
        source = {r['event_id']:r for r in rows if r['type'] != 'release' and r['leg']==protocol['source_leg']}
        released = {r['previous_load_event_id']:r for r in rows if r['type']=='release'}
        reloads = [r for r in rows if r['type']!='release' and r['leg']==protocol['target_leg']
                   and r['previous_load_event_id'] in source]
        lo, hi = protocol['predeclared_gap_s'][gap_class]
        half = np.sqrt(protocol['sole_area_m2'])/2.
        cell = protocol['cell_m']
        lower = np.asarray(self.key)*cell
        pairs = []
        for arrival in reloads:
            pre = source[arrival['previous_load_event_id']]
            departure = released.get(pre['event_id'])
            if departure is None:
                continue
            target_xy = np.asarray(arrival['sole_xy'])
            areas = []
            for row in (pre,departure):
                center = np.asarray(row['sole_xy'])
                left = np.maximum(np.maximum(target_xy,center)-half, lower)
                right = np.minimum(np.minimum(target_xy,center)+half,lower+cell)
                areas.append(float(np.maximum(right-left,0.).prod()))
            gap = arrival['time_s']-departure['time_s']
            valid_gap = (lo<gap<hi if gap_class=='short' else lo<=gap<=hi)
            pairs.append(dict(source_id=pre['event_id'],release_id=departure['event_id'],target_id=arrival['event_id'],
                source_s=pre['time_s'],release_s=departure['time_s'],target_s=arrival['time_s'],
                gap_s=gap,overlap_m2=max(areas),matched=bool(valid_gap and max(areas)>0.)))
        return dict(target_key=list(self.key),gap_class=gap_class,registered_targets=1,world_events=rows,
                    source_opportunities=len(source),first_next_RR=len(reloads),released_pairs=len(pairs),
                    matches=sum(p['matched'] for p in pairs),pairs=pairs)
