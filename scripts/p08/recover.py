"""Sealed P07 offline recovery. No optimizer, rollout, remote API or re-issue."""
from pathlib import Path
import hashlib
import json
import os
import re
import sys

from p07.common import BASE, POOL, ROOT, W, check, complete, now, put, read, revision, sha

PUB = BASE / 'P04-release-20261212-d57'
EXTRA = 'a73e19c2bfa8ba0098962c65134255fa8e0adc59'
WEIGHTS = {
    'plainmix': 'ce6a986e5188785b1207f8b6ec92f2d7cb159817f514cf7ced3bdf1a6edb1749',
    'rolemix': '90d91916d9bce6097c3b854cdd5f33b941006b2dcea1ae286fd7c25857366f88',
}
# SHA256 over the canonical JSON triple [W61 SHA, issued commit, exact file map].
# Derived by read-only inventory before dispatch. No arbitrary directory packaging.
SEAL = {
    'extra-large-plainmix': '25199ea23129ea44a624302dfde803a68ced98d3a97887476ef054eb5c09c118',
    'extra-large-rolemix': '172fc9845f3ac3e02aa0157a816d7fdcddcb991324138225680ec6d16cc147f9',
    'force-action': 'f17a63c34d6606cfb2bc813473b624f39986dbc4365643157fc0b5a9756e039b',
    'force-joint': 'd8ce263138dd1338f2bc405d8585bffbee84347b3709e3105526ec1561da09d0',
    'force-plain': 'cf7427a21779d4eae18c1e2e76047ca9194756f242b40cf0b4a7df930ef5da3a',
    'force-role': 'f891a9117be6c3bd8c7e2d0256d52e2e02c926c9ce676fa7155b7e98dbcac8cc',
    'stress-plain': 'ad8b405e7815e5c3c7454d8651d304d85d1c1bb8bbc3fbf3e275cd3de27f1f37',
    'stress-role': '08020a283e133c5d464a73ea6cf70e7e511678266ec1b6f472b7f798e141ed22',
}
INPUTS = {
    'S7-corpus': '21652ec1797bda980e72b1bfb5a97a718a22fbd2c894dddae95bbe7093beb513',
    'S7-augdata': '07b2194d9190fb7bf2f6645efa957f46c88f8621fcc642b52a8d644cbb690dea',
    'S7-wide-mixed-7661': 'cd71d33b8bf2108db8e01613fd47bff1bf2747fe3a1cd878844dfa53c06ba320',
    'S6-fusion-age-7661': 'c5021703049e88198e4b0c425aa4d3c4b9e00d940ad5d5d460eee2696288f723',
}


def closed(job, code):
    ticket = POOL / (job + '.json')
    r = read(ticket)
    root = Path(r['runtime'])
    check(r['job'] == job and r['state'] == 'ended' and r['exit_code'] == code, job)
    check(root.parent == BASE and root.resolve() == root, 'outside D57')
    folder = root / 'work/p04' / job
    source = (folder.parent / (job + '.issued')).read_text().strip()
    check(re.fullmatch('[0-9a-f]{40}', source) and root.name == 'MCP-RL-p04-' + source[:12]
          and folder.is_dir() and folder.resolve() == folder, 'original binding')
    return folder, source, sha(ticket)


def inspect(tag):
    job = 'P04-dev-S7-' + tag + '-7661'
    gradient = tag.startswith('force-')
    stress = tag.startswith('stress-')
    old, src, ticket = closed(job, -15 if gradient else 1)
    check(not (PUB / 'complete' / (job + '.json')).exists(), 'already delivered')
    allowed = {'live.json', 'start.json', 'progress.jsonl'}
    if stress:
        allowed = {'error.json'}
    elif not gradient:
        allowed.update(('error.json', 'weights.pt'))
    check(set(p.name for p in old.iterdir()) == allowed, 'unclassified original')
    files = {}
    for name in sorted(allowed):
        p = old / name
        check(p.resolve() == p and p.is_file(), 'unexpected file type')
        files[name] = sha(p)
        if name != 'weights.pt':
            check(p.stat().st_size < 100000, 'unexpected log')
            text = p.read_text()
            check(not re.search(r'(?i)(authorization:|bearer\s|github_pat_|gh[pousr]_|'
                                r'password|private.key|access.token|api.key|://[^/\s]+@)', text),
                  'unexpected sensitive content')
    actual = hashlib.sha256(json.dumps([ticket, src, files], sort_keys=True).encode()).hexdigest()
    check(actual == SEAL[tag], 'source inventory drift ' + tag)
    if stress or not gradient:
        e = read(old / 'error.json')
        check(e['id'] == job and e['source'] == src and
              e['message'] == ('comparison source binding' if stress else 'checkpoint lineage'),
              'unexpected failure')
    return old, dict(job=job, source=src, ticket_sha256=ticket, files=files,
                     seal=actual, excluded_from_original_success=True)


def preserve(old, manifest, target):
    target.mkdir()
    for name, expected in manifest['files'].items():
        os.link(old / name, target / name)
        check((old / name).samefile(target / name) and sha(target / name) == expected, 'link drift')


def delivered(job):
    folder, src, ticket = closed(job, 0)
    p = read(PUB / 'complete' / (job + '.json'))
    check(p['job'] == job and p['source'] == src and p['ticket_sha256'] == ticket
          and p['assets'], 'completion proof')
    for index, asset in enumerate(p['assets']):
        name = f'{job}-{index:04d}.tar'
        check(asset['name'] == name and asset['source'] == src and asset['size'] > 0
              and asset['state'] == 'uploaded' and re.fullmatch('[0-9a-f]{64}', asset['sha256'])
              and asset == read(PUB / 'proofs' / (name + '.json')), 'delivery proof')
        plan = read(PUB / 'plans' / name)
        check(all(asset[k] == plan[k] for k in ('name', 'source', 'size', 'members', 'sha256', 'rid')),
              'plan mismatch')
    r = read(folder / 'receipt.json')
    check(r['id'] == job and r['source'] == src and r['ok'] and
          r['files']['recovery.json'] == sha(folder / 'recovery.json'), 'recovery receipt')
    return folder, r, read(folder / 'recovery.json'), p


def verify_old(job):
    s6 = job.startswith('P04-dev-S6-panel-')
    old, src, ticket = closed(job, 1)
    new = job.replace('-panel-', '-rescore-') if s6 else job.replace('-forecast-', '-final-')
    dest, receipt, proof, delivery = delivered(new)
    check(proof['training_updates'] == 0, 'unexpected training')
    if s6:
        check(proof['original_sha'] == ticket and proof['issued'] == src and
              proof['original']['job'] == receipt['original'] == job and proof['new_physics_steps'] == 0
              and len(proof['files']) == 8, 'S6 rescore identity')
        files = proof['files']
        prefix = 'original/'
    else:
        check(proof['ticket_sha256'] == ticket and proof['original'] == job and
              proof['evaluation_error'] == read(old / 'error.json') and
              proof['prior_end'] == read(old / 'live.json') and
              proof['weight'] == receipt['checkpoint'] == receipt['files']['weights.pt'],
              'S7 forecast identity')
        files = {k: receipt['files'][k] for k in ('weights.pt', 'progress.jsonl', 'start.json')}
        prefix = ''
    check(set(p.name for p in old.iterdir()) ==
          (set(files) if s6 else set(files) | {'error.json', 'live.json'}), 'uncovered evidence')
    for k, expected in files.items():
        name = prefix + k
        a, b = old / k, dest / name
        check(a.resolve() == a and b.resolve() == b and a.samefile(b)
              and receipt['files'][name] == expected, 'unbound recovered file')
    return dict(original=job, replacement=new, same_inode_files=len(files),
                embedded_status_and_error=not s6, asset_ids=[a['id'] for a in delivery['assets']],
                ticket_sha256=ticket, receipt_sha256=sha(dest / 'receipt.json'))


def ledger(out):
    panels = sorted(x.stem for x in POOL.glob('P04-dev-S6-panel-*.json') if read(x).get('exit_code') == 1)
    forecasts = sorted(x.stem for x in POOL.glob('P04-dev-S7-forecast-*-7661.json'))
    check(len(panels) == 37 and len(forecasts) == 4, 'coverage changed')
    verified = [verify_old(k) for k in panels + forecasts]
    newly = []
    for tag in sorted(SEAL):
        if tag.startswith('extra-'):
            continue
        old, manifest = inspect(tag)
        preserve(old, manifest, out / tag)
        newly.append(dict(manifest, classification='gradients_without_updates'
                          if tag.startswith('force-') else 'loader_rejected'))
    put(out / 'lineage.json', dict(delivered_without_repack=verified, original_evidence=newly,
        scope='Local W61 receipts, recovery map, same inodes and delivery proofs. No live API or remote byte re-download.'))
    return dict(status='evidence_recorded', verified_s6=37, verified_s7=4, newly_bound_technical=6)


def check_model(arm):
    old, manifest = inspect('extra-large-' + arm)
    check(manifest['files']['weights.pt'] == WEIGHTS[arm] and manifest['source'] == EXTRA, 'weights')
    cfg = read(old / 'start.json')
    check(cfg['arm'] == arm and cfg['source'] == EXTRA and cfg['seed'] == 7661 and
          cfg['switches'] == [arm == 'rolemix', False] and cfg['perturbation'] == 'mixed'
          and (cfg['steps'], cfg['batch'], cfg['n_pairs'], cfg['samples']) == (2048, 1920, 240, 3932160),
          'extra registration')
    records = [json.loads(line) for line in (old / 'progress.jsonl').read_text().splitlines()]
    check([r['step'] for r in records] == [1, 2, 4, 8, 16] + list(range(32, 2049, 32))
          and records[-1] == read(old / 'live.json') and all(
              r['source'] == EXTRA and r['seed'] == 7661 and r['arm'] == arm and
              r['optimizer_steps'] == r['step'] and
              min(r['block_deltas']) > 0 for r in records), 'optimizer record')
    check(all(r['proof']['optimizer_steps'] == r['step'] and
              r['proof']['optimizer_tensors'] == 211 for r in (records[0], records[-1])),
          'endpoint optimizer records')
    for task, fingerprint in INPUTS.items():
        path, receipt = complete('P04-dev-' + task)
        check(sha(path / 'receipt.json') == fingerprint, 'input identity ' + task)
        if task == 'S7-wide-mixed-7661':
            check(receipt['checkpoint'] == cfg['reference'] == sha(path / 'weights.pt')
                  and all(receipt['config'][k] == cfg[k] for k in
                          ('schedule', 'delay_samples', 'initial', 'steps', 'batch', 'corpus', 'packets',
                           'predecessor')), 'reference drift')
    return old, manifest, cfg


def reload_model(path, cfg, wide, torch):
    check(sha(path) == WEIGHTS[cfg['arm']], 'weight drift')
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    check(set(bundle) == {'config', 'model', 'step'} and bundle['step'] == 2048 and
          json.loads(json.dumps(bundle['config'], allow_nan=False)) == cfg, 'checkpoint identity')
    model = wide.c.Comparison('full', len(cfg['corpus']['actions']))
    model.load_state_dict(bundle['model'], strict=True)
    check(all(t.dtype == bundle['model'][k].dtype and torch.equal(t, bundle['model'][k])
              and torch.isfinite(t).all().item() for k, t in model.state_dict().items()), 'inexact tensors')
    wide.switches(model, cfg['arm'])
    check([model.role_on, model.action_on] == cfg['switches'] and
          sum(p.numel() for p in model.parameters()) == cfg['parameters'], 'switch identity')
    return model.eval()


def evaluate(out, arm):
    old, manifest, cfg = check_model(arm)
    from p07 import wide
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(cfg['code'] == wide.code() and cfg['design'] == wide.aug.DESIGN, 'P07 code drift')
    d, a, ids, pairs, stats = wide.f.data('cuda')
    bank = wide.aug.pool('cuda')
    check(stats == cfg['corpus'] and stats['dataset'] == bank['original'] and
          bank['past_sha'] == cfg['packets'] and len(d['x']) == bank['n'] == 17206, 'data drift')
    grid, noise = wide.schedule(ids[0], pairs[0], 7661)
    check(hashlib.sha256(grid.tobytes()).hexdigest() == cfg['schedule'] and
          hashlib.sha256(noise.tobytes()).hexdigest() == cfg['delay_samples'], 'schedule drift')
    initial = wide.model(arm, 7661, a, ids)
    check(initial.predecessor == cfg['predecessor'] and wide.f.digest(initial) == cfg['initial'],
          'initial model')
    del initial
    preserve(old, manifest, out / 'original')
    probe = wide.prepare(d, bank, torch.as_tensor(grid[-1, :16], device='cuda'),
                         torch.as_tensor(noise[-1, :16], device='cuda'), 'mixed')
    inputs = tuple(probe[k] for k in wide.f.INPUTS)
    net = reload_model(old / 'weights.pt', cfg, wide, torch)
    digest = wide.f.digest(net)
    check(digest != cfg['initial'], 'unchanged state')
    with torch.inference_mode():
        ref = net.cuda()(*inputs)
        del net
        net = reload_model(out / 'original/weights.pt', cfg, wide, torch)
        check(wide.f.digest(net) == digest, 'reload digest')
        got = net.cuda()(*inputs)
        check(got.keys() == ref.keys() and all(torch.equal(got[k], ref[k]) for k in got),
              'repeat output mismatch')
        wide.evaluate(net, out, arm, d, a, ids, pairs, bank)
    put(out / 'lineage.json', dict(original=manifest, dependencies=INPUTS, model_digest=digest,
        strict_state_reload=True, repeated_current_fp32_equal=True, original_fp32_verified=False,
        reason='The original in-memory forward output was never persisted. Two fresh loads agree only with each other.',
        original_training_updates=2048, new_training_updates=0, test_queries=len(ids[2]),
        original_success_reclassified=False, closed_loop=False))
    return dict(status='offline_rescored', arm=arm, seed=7661, checkpoint=WEIGHTS[arm],
                original_fp32_verified=False, recovered_repeat_equal=True, test_queries=len(ids[2]),
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def main(job, kind):
    rev = revision()
    check(kind in (*WEIGHTS, 'ledger') and re.fullmatch(r'P04-dev-P8-[A-Za-z0-9_-]+', job), 'scope')
    check(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK') == '0' and ROOT.parent == BASE
          and ROOT == Path.cwd() and ROOT.name == 'MCP-RL-p04-' + rev[:12]
          and (W / (job + '.issued')).read_text().strip() == rev, 'unleased job')
    ticket = read(POOL / (job + '.json'))
    check(ticket['job'] == job and ticket['runtime'] == str(ROOT)
          and ticket['command'][1:] == ['-B', '-u', '-m', 'p08.recover', job, kind], 'ticket mismatch')
    out = W / job
    out.mkdir()
    base = dict(id=job, source=rev, positions=0, physical=0, new_training_updates=0, deadline=None,
                wall_deadline_enabled=False, kill_on_conversation_end=False)
    try:
        result = ledger(out) if kind == 'ledger' else evaluate(out, kind)
        files = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
        put(out / 'result.json', dict(base, **result, completed=now(), files=files, blocked=False))
    except Exception:
        put(out / 'result.json', dict(base, status='recovery_blocked', blocked=True, at=now()))
        raise


if __name__ == '__main__':
    main(*sys.argv[1:])
