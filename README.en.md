# JETANK AGV Digital Twin

[한국어](README.md)

JETANK is a tracked automated guided vehicle. A forward-facing fisheye camera lets the vehicle follow a black line. A Raspberry Pi 5 builds a floor map from successive views and lets an operator choose a colored work area in Qt. The vehicle handles steering and track output locally.

[Watch a synthetic lap](docs/media/lap.gif) · [Demo controls](demo/README.md) · [Field results](docs/results.md)

## Run the offline demo

On Windows x64 with Python 3.12, open PowerShell in the repository root. Run the setup command once. It creates a separate environment and installs the PC packages. An internet connection is needed for installation unless you supply local wheels with `--wheels`.

```powershell
python -I -B scripts/setup_pc.py
.\.venv-pc\Scripts\python.exe -B -m demo
```

To reopen the player, double-click [start_demo.cmd](demo/start_demo.cmd). On first launch it generates about 14 MB of synthetic recordings. Playback needs no device, server, model weights or Blender. If an existing data directory is incomplete, supply a new path with `--data .local/sample2`.

| Korean control | What it does |
|---|---|
| 재생 / 일시정지 | Play or pause with Space. Select 0.5× to 4× speed. |
| 반시계 방향 / 시계 방향 | Start a fresh map for a counterclockwise or clockwise lap. |
| 보정 전 보기 / 보정 후 보기 | Compare the original and corrected maps after a lap. |
| 조작 체험 | Try the simulated control panel. Pick a colored area, approve the route with **경로 승인**, then start with **주행 시작**. |
| 종료 | Exit. Saved simulation maps remain on this PC. |

The map assumes a flat floor. It estimates planar position and heading, accumulates visible ground texture and identifies colored regions. A small endpoint gap can coexist with a large trajectory error. The simulated control panel approximates movement using nearby frames.

## What the team tested

An earlier field Qt panel sent two missions to the AGV. The vehicle turned in place and rejoined the track on one run, then accepted a destination change during the other. Each scenario was run once. An overhead camera provided an independent reference. The current Pi panel supports manual control, basic line following and route previews. Destination execution uses the separate field panel. Continuous manual control on the congested wireless link remains unverified. The collision head is for observation only.

The [system guide](docs/system.md), [device environments](ENVIRONMENT.md), [model contracts](models/README.md) and [contribution and asset notes](docs/credits.md) are in Korean. The repository includes a synthetic sample generator. Field footage, credentials, trained weights and device-specific engines stay outside the repository.

## Copyright and permissions

This project was developed for education and portfolio use. **There is no repository-wide license.** Copyright remains with the respective rights holders.

- The [37 Blender integration files](docs/blender-licensing.md) are available under the [GNU GPL, version 3 or later](LICENSES/GPL-3.0-or-later.txt). You may modify and redistribute them under its terms.
- For code and documentation without a separate license, obtain permission from the relevant rights holders before copying, modifying, redistributing or using the work commercially beyond what applicable law and the [GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service) allow.
- Third-party libraries, models and datasets remain subject to their own terms. See the [contribution and asset notes](docs/credits.md).
