# satellite-detector

Python script that finds satellites in a video of the night sky.

## How it works

1. Takes the median of the last 31 frames to get the sky without anything moving
2. Subtracts it from the current frame
3. Follows each moving dot
4. Keeps the ones that last 1.5 seconds and move in a straight line at a steady speed

## Run it

```bash
pip install -r requirements.txt
python satellite_detector.py your_clip.mp4 --show --csv tracks.csv
```

It saves `annotated.mp4` with the satellites in green. `--csv` saves their positions.

## Limits

- The camera has to stay still
- Not real time, 8 seconds of 1080p takes about a minute
- A satellite that fades and comes back is counted twice

## Built with

OpenCV, NumPy

## AI use

I wrote the first version. I used AI to find and fix two bugs and simplify the code.
