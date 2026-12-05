#!/usr/bin/env python3
"""Laptop side: different spoken cues in each ear for two walkers sharing a pair of earbuds.

    ssh jetson@orin 'cd x3_ws && bash scripts/record_pose_traj.sh free p01+p02' | python3 scripts/pair_cues.py
    python3 scripts/pair_cues.py --test      # check which ear is which

The left earbud is the first person code, the right the second.  The robot's own cues set the start and
end ("move naturally" .. "finished"); in between each walker gets their own random cues, logged to
artifacts/pair_cues/<run>.ndjson.  As with every run, the label is the Livox path, not the cue.
Needs ffmpeg with flite (speech to a file) and paplay.
"""
import json, pathlib, random, subprocess, sys, tempfile, threading, time

EARS = {'left': ('slt', 'c0=c0|c1=0*c0'), 'right': ('rms', 'c0=0*c0|c1=c0')}   # voice, stereo pan
MOVING = ['stop', 'turn left', 'turn right', 'turn around', 'keep walking']
tmp = tempfile.TemporaryDirectory()
wavs = {}


def render(ear, text):
    if (ear, text) not in wavs:
        voice, pan = EARS[ear]
        path = f'{tmp.name}/{ear}-{len(wavs)}.wav'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i', f'flite=text={text}:voice={voice}',
                        '-af', f'pan=stereo|{pan}', '-ar', '44100', path], check=True, stdin=subprocess.DEVNULL)
        wavs[ear, text] = path
    return wavs[ear, text]


def say(ear, text):
    subprocess.run(['paplay', render(ear, text)], check=False, stdin=subprocess.DEVNULL)


def both(text):
    t = [threading.Thread(target=say, args=(e, text)) for e in EARS]
    for x in t:
        x.start()
    for x in t:
        x.join()


def walker(ear, stop, log):
    rng = random.Random()
    moving = False
    stop.wait(rng.uniform(0, 1.5))
    while not stop.is_set():
        cue = rng.choice(MOVING) if moving else 'walk'
        moving = cue != 'stop'
        log.append({'stamp': time.time(), 't_mono': time.monotonic(), 'ear': ear, 'cue': cue})
        print(f'  {ear:5} {cue}', flush=True)
        say(ear, cue)
        stop.wait(rng.uniform(2.5, 4.5))


def main():
    for ear in EARS:                                     # render first so no cue waits on ffmpeg
        for text in ['walk', 'get ready', 'finished', f'this is the {ear} ear', *MOVING]:
            render(ear, text)
    if '--test' in sys.argv:
        for ear in EARS:
            say(ear, f'this is the {ear} ear')
            time.sleep(0.7)
        return
    stop, log, threads, run = threading.Event(), [], [], None

    def end():
        stop.set()
        for t in threads:
            t.join()

    try:
        for line in sys.stdin:
            line = line.rstrip('\n')
            print(line, flush=True)
            if line == 'CUE get ready':
                both('get ready')
            elif line == 'CUE move naturally' and not threads:
                threads = [threading.Thread(target=walker, args=(e, stop, log), daemon=True) for e in EARS]
                for t in threads:
                    t.start()
            elif line == 'CUE finished':
                end()
                both('finished')
            elif line.startswith('recording '):
                run = line.split()[1]
    finally:
        end()
        if log:
            out = pathlib.Path(__file__).resolve().parent.parent / 'artifacts' / 'pair_cues'
            out.mkdir(parents=True, exist_ok=True)
            f = out / f'{time.strftime("%F-%H%M%S")}-{run or "run"}.ndjson'
            f.write_text(''.join(json.dumps(c) + '\n' for c in sorted(log, key=lambda c: c['stamp'])))
            print(f'ear cues saved: {f}')


if __name__ == '__main__':
    main()
