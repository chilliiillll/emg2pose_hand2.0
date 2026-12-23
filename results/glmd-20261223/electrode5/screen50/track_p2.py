from tracking import *
import fcntl


@torch.inference_mode()
def main():
    lock = open('track_p2.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue = ['C0'] + [f'C{i}-{tag}' for tag in ('epoch20', 'epoch50', 'best')
                      for i in (1, 2, 3)]
    while not Path('C3-epoch50.pt').exists():
        time.sleep(10)
    model = net().cuda()
    stats = json.loads(Path('../gru/normalization.json').read_text())
    tr.LEFT = model.history_samples - 1
    ref = {(r['filename'], r['target_start']): r['q0']
           for i in range(2) for r in json.loads(Path(f'track{i}.json').read_text())}
    assert len(ref) == 39806
    while queue:
        ready = [k for k in queue if k == 'C0' or
                 (Path(k+'.pt').exists() and
                  (not k.endswith('best') or Path(k[:2]+'-epoch50.pt').exists()))]
        if not ready:
            time.sleep(15)
            continue
        rows = {}
        decoders = {}
        for k in ready:
            queue.remove(k)
            folder = Path('eval') / k
            folder.mkdir(parents=True, exist_ok=True)
            if (folder/'tracking.json').exists():
                continue
            dec = net().decoder
            if k != 'C0':
                dec.load_state_dict(load(k+'.pt'))
            decoders[k] = dec.cuda().eval()
            rows[k] = []
        if not rows:
            continue
        print(time.ctime(), list(rows))
        batch = []
        seen = set()
        def flush():
            emg = torch.from_numpy(np.stack([b[1] for b in batch])).cuda().transpose(1, 2)
            drives = model.encode_drives(emg)
            for k, dec in decoders.items():
                def predict(signal, q0):
                    return dec(drives, q0)
                rows[k].extend(tr.score_batch(predict, batch, 'cuda', True))
            batch.clear()
        for info, x, y in tr.windows(items('test'), stats, 2, True):
            key = info['filename'], info['target_start']
            assert key not in seen and np.array_equal(y[0], ref[key]), key
            seen.add(key)
            batch.append((info, x, y))
            if len(batch) == 128:
                flush()
                if len(seen) % 2048 == 0:
                    print(time.ctime(), len(seen))
        if batch:
            flush()
        assert seen == ref.keys()
        for k, values in rows.items():
            summary = tr.summarize(values, True)
            print(k, {g:s['mae_deg'] for g,s in summary.items()})
            tmp = Path('eval') / k / 'tracking.tmp'
            tmp.write_text(json.dumps(dict(summary=summary, windows=values), allow_nan=False))
            tmp.replace(tmp.with_suffix('.json'))


if __name__ == '__main__':
    main()
