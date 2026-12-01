#!/usr/bin/env python3
"""Standalone process-worker trial on saved inputs; never connects to the camera."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))


def child(connection):
    import cv2
    from oak_color_geometry import refine
    cv2.setNumThreads(1)
    connection.send('ready')
    try:
        while True:
            item = connection.recv()
            if item is None:
                break
            sequence, captured, inputs = item
            if time.monotonic()-captured > .5:
                connection.send((sequence, captured, None, None, 'stale'))
                continue
            try:
                timings = {}
                outputs = refine(*inputs, timings=timings)
                connection.send((sequence, captured, outputs, timings, None))
            except Exception as exc:
                connection.send((sequence, captured, None, None, str(exc)))
    except EOFError:
        pass
    finally:
        connection.close()


class TrialWorker:
    """One in-flight request plus one replaceable pending input, using spawn.

    Inputs copied on submit; parent owns pending arrays. Pipe transfer may block,
    so this prototype is NOT suitable for the server event loop.
    """
    def __init__(self):
        ctx = mp.get_context('spawn')
        self.connection, remote = ctx.Pipe()
        self.process = ctx.Process(target=child, args=(remote,))
        self.process.start(); remote.close()
        self.pending = None
        self.inflight = False
        self.replaced = self.stale = 0
        if not self.connection.poll(15) or self.connection.recv() != 'ready':
            self.close()
            raise RuntimeError('worker startup failed')

    def submit(self, sequence, captured, inputs):
        if self.pending is not None:
            self.replaced += 1
        self.pending = (sequence, captured, tuple(np.array(a, copy=True) for a in inputs))
        self._dispatch()

    def _dispatch(self):
        if not self.inflight and self.pending is not None:
            item, self.pending = self.pending, None
            if time.monotonic()-item[1] > .5:
                self.stale += 1
                return
            self.connection.send(item)
            self.inflight = True

    def poll(self):
        result = None
        if self.inflight and self.connection.poll():
            result = self.connection.recv()
            self.inflight = False
            if time.monotonic()-result[1] > .5 or result[4] == 'stale':
                self.stale += 1
                result = None
        self._dispatch()
        return result

    def close(self):
        if getattr(self, 'process', None) is None:
            return
        # Graceful idle shutdown; busy/broken workers are bounded by terminate.
        if not self.inflight and self.process.is_alive():
            try:
                self.connection.send(None)
            except (BrokenPipeError, EOFError):
                pass
        self.process.join(1)
        if self.process.is_alive():
            self.process.terminate(); self.process.join(2)
        self.connection.close()
        self.pending = None


def wait_result(worker, timeout=3):
    end = time.monotonic()+timeout
    while time.monotonic()<end:
        result = worker.poll()
        if result is not None:
            return result
        if not worker.inflight and worker.pending is None:
            return None
        time.sleep(.001)
    raise TimeoutError('worker did not finish')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.capture/'manifest.json').read_text())
    from oak_color_geometry import refine
    samples = []
    saved_xyz_error = 0.
    for row in manifest['frames']:
        with np.load(args.capture/row['file'], allow_pickle=False) as f:
            inputs = [f[k] for k in ('rgb','depth','support','k','correction')]
            expected = refine(*inputs)
            # Different CPU/NumPy builds may round XYZ by a float32 ULP.
            np.testing.assert_allclose(expected[0],f['xyz'],rtol=3e-7,atol=2e-7)
            saved_xyz_error = max(saved_xyz_error,float(np.max(np.abs(expected[0]-f['xyz']))))
            for actual,name in zip(expected[1:],('colors','confidence','pixels')):
                np.testing.assert_array_equal(actual,f[name])
            samples.append((inputs,expected))
    start = time.monotonic(); worker = TrialWorker(); startup = time.monotonic()-start
    durations, compute, submits = [], [], []
    try:
        for repeat in range(4):
            for index,(inputs,expected) in enumerate(samples):
                started = time.monotonic()
                worker.submit(repeat*10+index, started, inputs)
                submitted = time.monotonic()
                result = wait_result(worker)
                elapsed = (time.monotonic()-started)*1000
                assert result is not None and result[4] is None
                for a,b in zip(result[2],expected):
                    np.testing.assert_array_equal(a,b)
                if repeat:
                    durations.append(elapsed); submits.append((submitted-started)*1000)
                    compute.append(result[3]['total']['wall_ms'])
        # Overload: pending work must collapse to the latest sequence.
        for i in range(20):
            worker.submit(100+i,time.monotonic(),samples[0][0])
        sequences = []
        while worker.inflight or worker.pending is not None:
            result = wait_result(worker)
            if result is not None:
                sequences.append(result[0])
        assert sequences == [100,119] and worker.replaced == 18
        worker.submit(200,time.monotonic()-1,samples[0][0])
        assert wait_result(worker) is None and worker.stale == 1
        # A fresh computation becomes unusable if the consumer waits too long.
        worker.submit(201,time.monotonic(),samples[0][0])
        time.sleep(.55)
        assert wait_result(worker) is None and worker.stale == 2
        # Bad work reports an error; the same child must recover.
        bad = list(samples[0][0]); bad[0] = bad[0][:1]
        worker.submit(202,time.monotonic(),bad)
        error = wait_result(worker)
        assert error is not None and error[4] is not None
        worker.submit(203,time.monotonic(),samples[0][0])
        assert wait_result(worker)[4] is None
    finally:
        worker.close()
    assert not worker.process.is_alive()
    report = {'frames':len(samples),'measured_runs':len(durations),'startup_s':startup,
              'exact_outputs_against_same_host':True,'max_xyz_error_vs_saved_m':saved_xyz_error,'overload_sequences':sequences,'replaced':worker.replaced,
              'stale_drops':worker.stale,'error_recovery':True,'child_exited':True,
              'summary_ms':{name:{'median':float(np.median(values)), 'p95':float(np.percentile(values,95))}
                            for name,values in [('roundtrip',durations),('submit_copy_send',submits),('child_geometry',compute)]},
              'roundtrip_ms':durations,'submit_ms':submits,'compute_ms':compute,
              'limits':'Saved frames, standalone parent and child. Includes copy/IPC/polling, excludes capture/rectification/TF and in-server parent contention. Synthetic capture times test freshness. No live publisher replacement.'}
    (args.capture/'worker-trial.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('roundtrip_ms','submit_ms','compute_ms')},indent=2))


if __name__ == '__main__':
    main()
