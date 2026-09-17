# Series 1: Perception Capstone

**Vamshikrishna Gadde | MS Robotics and Autonomous Systems, ASU, Dec 2026**

---

## What This Is

Eleven perception projects. Each one built on the previous. Each one on real sensor data with real numbers. Every finding raised a question the next project answered.

This is not a tutorial collection. Every project has something nobody measured at student level before it.

---

## Capstone Video

[![Series 1 Capstone](https://drive.google.com/thumbnail?id=1s65BKqvUQzPcdGB2qv0QXHKWCKKKOO5K&sz=w1280)](https://drive.google.com/file/d/1s65BKqvUQzPcdGB2qv0QXHKWCKKKOO5K/view)

*All 11 projects. Every visual output. Every finding. Click to watch.*

---

## The 11 Projects

### Day 01: LiDAR Obstacle Detection
[github.com/GVK-Engine/day-001-lidar-obstacle-detection](https://github.com/GVK-Engine/day-001-lidar-obstacle-detection)

Raw Velodyne HDL-64E point clouds through voxelization, RANSAC ground removal, and DBSCAN clustering. 28 objects in 86ms on real KITTI data.

The finding: voxel size is a safety decision. At 0.4m the pipeline creates 8.5 ghost clusters where only 3-4 real objects exist. That 1.6ms speed gain is not worth phantom braking events.

```
28 objects per frame   86ms pipeline   KITTI HDL-64E
```

---

### Day 02: Stereo Camera Depth Safety
[github.com/GVK-Engine/day-002-stereo-depth-analysis](https://github.com/GVK-Engine/day-002-stereo-depth-analysis)

Stereo disparity on KITTI pairs benchmarked across 9 frames. MAE 1.04m at 0-10m. MAE 8.81m beyond 50m. Standard deviation at 50m grows to 2.14m, meaning the error is not just large, it is unpredictable frame to frame.

A consistent 2m error can be compensated for. A 2m average with 2m standard deviation cannot.

```
MAE 1.04m at 0-10m   MAE 8.81m at 50m+   unsafe beyond 35m
```

---

### Day 03: PointPillars 3D Detector
[github.com/GVK-Engine/day-003-pointpillars-3d-detector](https://github.com/GVK-Engine/day-003-pointpillars-3d-detector)

PointPillars built from scratch. Pillar feature extraction, scatter to pseudo-image, 2D backbone, detection head. 2.5M parameters trained on KITTI from random initialization. 98.9% loss reduction in 10 epochs.

The finding: train and validation loss track together throughout. The architecture learns to generalize, not memorize, from the first epoch.

```
2.5M parameters from scratch   98.9% loss reduction   1.48 hours CPU
```

---

### Day 04: Multi-Camera BEV Perception
[github.com/GVK-Engine/day-004-bev-perception](https://github.com/GVK-Engine/day-004-bev-perception)

Six cameras projected into a unified bird's eye view using Inverse Perspective Mapping. 178 objects visible simultaneously on nuScenes Singapore. Full 360 coverage with no LiDAR.

The finding: IPM assumes z=0 for every world point. A 3m truck at 15m has its roof projecting 2-3m behind its actual BEV position. This systematic error is invisible until you implement the math yourself.

```
178 objects from 6 cameras   nuScenes Singapore   full 360 BEV
```

---

### Day 05: Multi-Object Tracking SORT
[github.com/GVK-Engine/day-005-multi-object-tracking](https://github.com/GVK-Engine/day-005-multi-object-tracking)

Kalman filter prediction, Hungarian algorithm assignment, IoU matching. 95.1% MOTP on MOT17, beating the paper's 77.5%. 1158 FPS on CPU.

The finding: MOTA is low because the pre-computed detection file provides 5.8 detections per frame. The tracker cannot track what the detector never found. The bottleneck is always the detector.

```
95.1% MOTP beats paper 77.5%   1158 FPS   detector is the bottleneck
```

---

### Day 06: Semantic Segmentation ROS2
[github.com/GVK-Engine/day-006-semantic-segmentation](https://github.com/GVK-Engine/day-006-semantic-segmentation)

DeepLabV3 with MobileNetV3 deployed inside a ROS2 Humble subscriber-publisher node. 52.6 FPS steady state on RTX 4050. Frame 1 runs at 4.5 FPS.

The finding: the first inference triggers CUDA JIT kernel compilation. Production systems always run a warmup pass. Most benchmarks hide this cost. I measured it explicitly.

```
52.6 FPS steady state   4.5 FPS frame 1   3 ROS2 topics published
```

---

### Day 07: Adverse Weather LiDAR Analysis
[github.com/GVK-Engine/day-007-adverse-weather-perception](https://github.com/GVK-Engine/day-007-adverse-weather-perception)

Marshall-Palmer rain attenuation and Koschmieder fog extinction applied to real KITTI LiDAR scans. 42 rain and fog combinations benchmarked.

The finding: rain at 100mm/hr (Phoenix monsoon) achieves 88.8% detection. Fog below 75m visibility drops to 80% and falls fast. They are not symmetric failures. Rain adds ghost points. Fog removes real ones. They require different safety responses.

```
Rain safe at 100mm/hr   fog unsafe below 75m   42 conditions tested
```

---

### Day 08: LiDAR-Camera Depth Completion
[github.com/GVK-Engine/day-008-depth-completion](https://github.com/GVK-Engine/day-008-depth-completion)

Day 2 proved cameras fail at range. Day 7 proved LiDAR survives rain. Day 8 fuses both. Sparse LiDAR projected onto camera, IP-Basic guided completion fills the remaining 95.9% of pixels.

44x MAE improvement at 0-10m over camera alone. 100% spatial coverage from 4.1% sparse input. Evaluated on honest 80/20 holdout.

```
44x MAE improvement 0-10m   100% coverage   80/20 holdout evaluation
```

---

### Day 09: Domain Shift Analysis
[github.com/GVK-Engine/day-009-domain-shift](https://github.com/GVK-Engine/day-009-domain-shift)

Same detector on KITTI Germany and nuScenes Singapore. Zero retuning. 58.4% detection drop. Point cloud density dropped 71.5% across the same transition.

The finding: the drops are proportional. The scene did not cause the failure. The sensor did. HDL-64E produces 121k points per scan. HDL-32E produces 34k. DBSCAN parameters tuned for one do not transfer to the other.

```
58.4% detection drop   71.5% point drop   root cause: sensor not scene
```

---

### Day 10: Neural Occupancy Network
[github.com/GVK-Engine/day-010-occupancy-network](https://github.com/GVK-Engine/day-010-occupancy-network)

4-state voxel classification: OCCUPIED-CONFIRMED, FREE-CONFIRMED, FREE-ASSUMED, UNKNOWN-DANGER. 3D CNN trained on 400k KITTI samples, 100% accuracy. 282ms pipeline on RTX 4050.

The finding: at 40-50m the FREE-CONFIRMED to FREE-ASSUMED ratio reaches 1:1. The system cannot distinguish confirmed free space from assumed free space. A path planner operating beyond 40m on this sensor is making guesses, not decisions.

```
4-state uncertainty   unsafe boundary at 40m   72k parameter CNN   282ms
```

---

### Day 11: ASU Campus Perception
[github.com/GVK-Engine/day-011-asu-perception](https://github.com/GVK-Engine/day-011-asu-perception)

KITTI-trained YOLOv8 on real ASU Tempe footage filmed with a phone. 2,565 frames, 8 scenarios.

The finding: sun glare caused a 56.5% detection collapse. YOLOv8x (68M parameters) performed worse than nano (3.2M) in glare. More parameters do not fix a training distribution mismatch. The model needs Arizona data, not more capacity.

```
56.5% glare drop   YOLOv8x worse than nano   golf cart: 0 detections
```

---

## The Connected Story

```
Day 2:  cameras fail beyond 35m
Day 7:  LiDAR survives rain, fails in dense fog
Day 8:  fuse both, 44x improvement, full coverage

Day 9:  same detector, different sensor, 58.4% drop
Day 11: same detector, different continent, same problem
        root cause confirmed both times: distribution mismatch

Day 10: not just where objects are
        but where space is safe to plan through
        the representation that connects perception to planning
```

Every finding was a setup for the next project. The series reads as a single engineering argument.

---

## What I Learned Across 11 Projects

Real sensor data humbles you in ways simulation never does. Ghost detections from 0.4m voxels, LiDAR occlusion shadows, GPU warmup costs, DBSCAN parameters that break on a different sensor type, none of these appeared in any paper I read. They appeared when I ran real data and looked carefully at the output.

The most recurring lesson: what you measure depends entirely on how you measure it. MOTA is not tracker quality. It is detector quality. MOTP is tracker quality. Standard deviation at 50m tells you more about sensor reliability than mean MAE. The 80/20 holdout makes the depth completion result honest. Understanding what each metric actually measures is the skill that separates good engineering from running benchmarks.

---

## What Comes Next

Series 2 builds planning and control on top of Series 1 perception. Series 3 integrates everything into a running autonomous system.

The perception problems measured here, domain shift, adverse weather, vocabulary gaps, uncertainty quantification, are exactly the problems that make AV deployment in new cities hard. Series 2 starts knowing where the boundaries are.

---

## Run the Capstone Video Builder

```bash
git clone https://github.com/GVK-Engine/day-012-series1-capstone
cd day-012-series1-capstone
pip install -r requirements.txt
py -3.11 capstone_video.py
```

Update all project paths in `capstone_video.py` to your local directories. Builds `series1_capstone.mp4` pulling every visual from all 11 project folders.

---

## Stack

`Python 3.11` `PyTorch 2.6` `OpenCV` `Matplotlib` `imageio` `NumPy` `YOLOv8` `ROS2 Humble` `KITTI` `nuScenes`
