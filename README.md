# satellite-detector

A Python script that finds satellites in a video of the night sky.

I like satellites, and I'd worked on a small Python program about orbits for a class. I kept going because I wanted to actually find one.

## How it works

Stars stay still and satellites don't.

1. It takes the last 31 frames and keeps the middle value of every pixel. That gives you the sky with no satellites in it.
2. It subtracts that from the current frame, so only things that moved are left.
3. It follows each moving dot from frame to frame.
4. A dot counts as a satellite if it lasts 1.5 seconds, keeps a steady speed and goes in a straight line.

## Run it

```bash
pip install -r requirements.txt
python satellite_detector.py your_clip.mp4 --show --csv tracks.csv
```

You get `annotated.mp4` with satellites in green. `--csv` saves where each one was in every frame. The settings are at the top of the file.

## What it can't do yet

- **It isn't live.** Eight seconds of 1080p video takes about a minute, mostly because it works out the empty sky again for every frame.
- **It can count the same satellite twice** if one fades and comes back.
- **It doesn't know which satellite it found.** I want to match the paths with public orbit data next.
- The camera has to stay still.
