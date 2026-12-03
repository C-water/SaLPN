
# [ACM MM 2026] [Scale-adaptive UAV Geo-Localization via Height-aware Partition Learning](https://dl.acm.org/doi/abs/10.1145/3767308.3835561)



## Dataset & Preparation
1. Download [University-1652](https://github.com/layumi/University1652-Baseline) upon request. You may use the request [template](https://github.com/layumi/University1652-Baseline/blob/master/Request.md).

2. Generate derivative test set:

2.1 Download based test set: Long, Middle, Short

Baidu Netdisk:(通过网盘分享的文件：Testset_multiheight.zip 链接: https://pan.baidu.com/s/1h5eR6km3dqYkNgEObwlNpw?pwd=puqa 提取码: puqa)

2.2 Generate more test set: Long_25,Long_50,Long_75,Long_100,Long_150, Short_25,Short_50,Short_75,Short_100,Short_150

run Long_Short_plus.py

(tips: Please carefully review the code comments and select different image processing codes.)

## Evaluation University-1652
```
1.  Download the pre-trained weight: net_117.pth
Baidu Netdisk: (通过网盘分享的文件：net_117.pth 链接: https://pan.baidu.com/s/1P6qGC1lOxL1zyDB5dXLF8g?pwd=g4gu 提取码: g4gu)

2.  Move the weight to ./model/0401_Resnet_in512_lpnb4_sx_adaptive_scale0_heatmapv2_all_up128_CMC_dyLPN_alphax35_traintest/

3.  sh run_train_test.sh
```


## Our Related Works
```bibtex
@article{chen2024sdpl,
  title={SDPL: Shifting-dense partition learning for UAV-view geo-localization},
  author={Chen, Quan and Wang, Tingyu and Yang, Zihao and Li, Haoran and Lu, Rongfeng and Sun, Yaoqi and Zheng, Bolun and Yan, Chenggang},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  volume={34},
  number={11},
  pages={11810--11824},
  year={2024},
  publisher={IEEE}
}
```
```bibtex
@inproceedings{chen2023cross,
  title={A Cross-View Matching Method Based on Dense Partition Strategy for UAV Geolocalization},
  author={Chen, Yireng and Yang, Zihao and Chen, Quan},
  booktitle={Proceedings of the 2023 Workshop on UAVs in Multimedia: Capturing the World from a New Perspective},
  pages={19--23},
  year={2023}
}
```
```bibtex
@inproceedings{li2023drone,
  title={Drone Satellite Matching based on Multi-scale Local Pattern Network},
  author={Li, Haoran and Chen, Quan and Yang, Zhiwen and Yin, Jiong},
  booktitle={Proceedings of the 2023 Workshop on UAVs in Multimedia: Capturing the World from a New Perspective},
  pages={51--55},
  year={2023}
}
```


## Acknowledgement
The codes are based on LPN and FSRA. Please consider citing them.
```bibtex
@ARTICLE{wang2021LPN,
  title={Each Part Matters: Local Patterns Facilitate Cross-View Geo-Localization}, 
  author={Wang, Tingyu and Zheng, Zhedong and Yan, Chenggang and Zhang, Jiyong and Sun, Yaoqi and Zheng, Bolun and Yang, Yi},
  journal={IEEE Transactions on Circuits and Systems for Video Technology}, 
  year={2022},
  volume={32},
  number={2},
  pages={867-879},
  doi={10.1109/TCSVT.2021.3061265}}
```
```bibtex
@ARTICLE{9648201,
  author={Dai, Ming and Hu, Jianhong and Zhuang, Jiedong and Zheng, Enhui},
  journal={IEEE Transactions on Circuits and Systems for Video Technology}, 
  title={A Transformer-Based Feature Segmentation and Region Alignment Method for UAV-View Geo-Localization}, 
  year={2022},
  volume={32},
  number={7},
  pages={4376-4389},
  keywords={Transformers;Heating systems;Feature extraction;Drones;Satellites;Task analysis;Location awareness;Image retrieval;geo-localization;transformer;drone},
  doi={10.1109/TCSVT.2021.3135013}}
```
