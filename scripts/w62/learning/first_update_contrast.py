"""Compare independently learned first updates on byte-matched real initial event observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.actions import active_fields,mode_prior,action_map
from w62.learning.policy import ROOT,RESULT,STUDY,heads


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def analyze(revision,method,seed,reference="e-fisher"):
    directory=ROOT/"work/w62/snapshots"/revision/"work/w62/learning"/STUDY
    heads_paths=[directory/(m+"-s"+str(seed)) for m in (reference,method)]
    ck=[load(d/"policy-001.pt") for d in heads_paths]
    initial=load(heads_paths[0]/"policy-000.pt")
    trained=[]
    all_rows=[]
    observations=[]
    for d,weights in zip(heads_paths,ck):
        actor,_=heads(seed,active_fields(),mode_prior())
        actor.load_state_dict(weights["actor"]);actor.eval()
        trained.append(actor)
        group=[]
        for case in ("A","B"):
            for path in sorted((d/("train-000-"+case)).glob("*/events.jsonl")):
                group.extend(json.loads(l) for l in path.read_text().splitlines())
        all_rows.append(group)
        observations.append(np.asarray([r["obs"] for r in group],np.float32))
    same_obs=np.array_equal(*observations)
    fields=("mode","raw","reward","dt_s","oldmean","oldlog","value","next_value","start_s")
    same={field:np.array_equal(*[np.asarray([r[field] for r in group]) for group in all_rows]) for field in fields}
    shared_initial_actor=initial["actor_sha"]==load(heads_paths[1]/"policy-000.pt")["actor_sha"]
    if not (same_obs and all(same.values()) and shared_initial_actor):
        raise ValueError("Different initial actor or on-policy data; cannot attribute paired directions")
    zero,_=heads(seed,active_fields(),mode_prior())
    zero.load_state_dict(initial["actor"])
    obs=torch.tensor(observations[0])
    with torch.no_grad():
        start=parameters_to_vector(zero.parameters())
        steps=[parameters_to_vector(a.parameters())-start for a in trained]
        lp_mu=[a(obs) for a in trained]
        shift=steps[1]-steps[0]
        cosine=(float(torch.nn.functional.cosine_similarity(steps[0][None],steps[1][None])[0])
                if all(step.norm()>0 for step in steps) else None)
        winners=[lp.argmax(1).numpy() for lp,mu in lp_mu]
        delta_probs=(lp_mu[0][0].exp()-lp_mu[1][0].exp()).abs().numpy()
        values=[]
        for lp,mu in lp_mu:
            a=mu.numpy()
            values.append(np.array([[action_map(m,y[m]) for m in range(len(y))] for y in a]))
        deltas=values[1]-values[0]
    eligible=obs[:,-len(active_fields()):].bool().numpy()
    change_modes={}
    for m,a in enumerate(active_fields()):
        v=deltas[:,m][eligible[:,m]]
        change_modes[str(m)]=dict(states=len(v),max_abs_difference_per_SI_field=np.max(abs(v),axis=0).tolist(),
                                  rms_difference_per_SI_field=np.sqrt(np.mean(v**2,axis=0)).tolist())
    rec=dict(reference=reference,comparison=method,learning_seed=seed,old_version=0,compared_version=1,
         used_per_method=len(all_rows[0]),same_observations=same_obs,pairing=same,starting_actor_sha=initial["actor_sha"],
         new_actor_sha256=[c["actor_sha"] for c in ck],new_checkpoint_sha256=[file_digest(d/"policy-001.pt") for d in heads_paths],
         identical_learned_critic=(ck[0]["critic_sha"]==ck[1]["critic_sha"]),reference_step_l2=float(steps[0].norm()),
         compared_step_l2=float(steps[1].norm()),step_difference_l2=float(shift.norm()),
         difference_relative_to_reference_norm=float(shift.norm()/steps[0].norm()) if steps[0].norm()>0 else None,direction_cosine=cosine,
         mode_probability_mean_abs=float(delta_probs.mean()),mode_probability_max_abs=float(delta_probs.max()),
         deterministic_winner_changes=int(np.sum(winners[0]!=winners[1])),change_by_mode=change_modes,
         scope="Frozen first updates on matching real version-zero data and identical initial weights. Output differences evaluated on the measured input states do not establish a closed-loop reward improvement.")
    path=RESULT/"runs"/revision/"first-updates"/f"{method}-vs-{reference.removeprefix('e-')}-s{seed}.json"
    atomic_json(path,rec)
    return rec


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("revision");p.add_argument("method",choices=["e-nominal","e-exec","ppo","spo"]);p.add_argument("seed",type=int)
    p.add_argument("--reference",choices=["e-fisher","e-nominal","ppo"],default="e-fisher")
    a=p.parse_args();r=analyze(a.revision,a.method,a.seed,a.reference)
    print(r["learning_seed"],r["difference_relative_to_reference_norm"],r["direction_cosine"],r["mode_probability_max_abs"],r["deterministic_winner_changes"],r["identical_learned_critic"])

