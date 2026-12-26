# Stereo Vision for ADAS on Raspberry Pi 4

A port of [tkwoo/StereoVisionforADAS](https://github.com/tkwoo/StereoVisionforADAS) to OpenCV 4 and a headless Raspberry Pi 4, plus a small web server that shows two live cameras and runs the stereo pipeline on them.

The algorithm is the original one: stereo matching (StereoBM), stixel estimation, stixel segmentation into objects with distances, and surface normal estimation.

On a Raspberry Pi 4 the pipeline takes about 90 ms per frame on the KITTI sample images (about 11 fps). The original reports 24 ms per frame on a desktop Core i7.

## What is here

| Path | What it is |
|---|---|
| `stereo/` | The stereo pipeline in C++, ported to OpenCV 4 |
| `camserver/server.py` | Web page with both cameras live and the stereo simulation |

## Changes from the original

- Builds with OpenCV 4: version checks changed from `CV_MAJOR_VERSION==3` to `>=3`, and renamed constants updated (`COLOR_BGR2GRAY`, `COLOR_GRAY2BGR`, `THRESH_BINARY`).
- Runs without a display: `main.cpp` saves each frame's results to `out/NNNNNNNNNN.jpg` and writes `out/index.html`, instead of opening windows. Build with `-DSHOW_WINDOWS` to get the windows back.
- New `--live` mode: reads two video streams, crops each frame to the KITTI image size, runs the pipeline, and writes the results to stdout as an MJPEG stream.
- A `Makefile` that builds with `-O2` against `opencv4`.

## Hardware used

- Raspberry Pi 4 Model B, Raspberry Pi OS (Debian 13)
- IMX219 8 MP camera on the CSI port (left eye)
- USB webcam with MJPEG output (right eye)

These two cameras are not a matched, calibrated stereo pair, so the live mode is a simulation: it runs, but the distances it shows are not accurate. Use two identical cameras mounted side by side and calibrated to get real depth.

A non-official IMX219 module is not detected automatically. Add this to `/boot/firmware/config.txt` and reboot:

```
camera_auto_detect=0
dtoverlay=imx219
```

## Build

```bash
sudo apt-get install --no-install-recommends libopencv-dev pkg-config
cd stereo
make -j4
```

## Run on the KITTI sample images

The sample images are not included here. Copy the `data` folder from the original repository:

```bash
git clone --depth 1 https://github.com/tkwoo/StereoVisionforADAS /tmp/svadas
cp -r /tmp/svadas/data stereo/data
cd stereo
./stereovisionforadas ./data ./out
```

Open `out/index.html` to see the results.

## Run the live cameras and the simulation

The server expects the compiled program at `~/stereo/stereovisionforadas`; change `STEREO_BIN` in `server.py` if it is elsewhere.

```bash
nohup python3 camserver/server.py > camserver/server.log 2>&1 &
```

Then open `http://<pi-address>:8000`. The page shows:

- the IMX219 camera (1920x1080, rotated 180°)
- the USB webcam (1280x720)
- the stereo view, with objects, distances and the disparity map (the webcam is the left eye, the IMX219 the right)
- the KITTI results at `/kitti/`, if `~/stereo/out` exists

Each camera starts when someone opens the page and stops 10 seconds after the last viewer leaves. The page has no password: anyone on the same network can see the cameras.

## Calibrate the two cameras

Open `http://<pi-address>:8000/calib`:

1. Show the chessboard from `/calib/board` full screen on a laptop or phone, and measure one square with a ruler.
2. Hold it where both cameras see the whole board, keep it still, and press **Chụp cặp ảnh** (capture). Repeat from 15 to 25 positions: near, far, left, right, tilted.
3. Press **Tính hiệu chỉnh** (compute). A stereo error under 1 px is good. The rectified preview should show each point on the same green line in both images.

The result is saved to `~/stereo/calib/stereo.yml`. From then on the live stereo view rectifies both frames, processes them at 960x540, and uses the measured focal length and baseline instead of the KITTI values (`--calib`). Recalibrate if the cameras move.

## License

GPL-2.0, the license of the original project. See [LICENSE](LICENSE).

Original work by tkwoo, CVLab, Inha University. The KITTI sample images in the original repository belong to the [KITTI dataset](https://www.cvlibs.net/datasets/kitti/) (CC BY-NC-SA 3.0).
