# Tomato Leaf Disease Classification via Tree-Based Knowledge Distillation

## Overview
My undergraduate thesis project explores how to classify tomato leaf diseases with a smaller XGBoost model. I studied whether a high-capacity XGBoost teacher could transfer useful information to a shallow XGBoost student for use on compute-limited devices.

## Abstract
**Background:** The rapid aging of the agricultural workforce necessitates highly efficient smart farming systems. While deep learning approaches achieve high accuracy, their computational requirements limit deployment on resource-constrained edge devices. 

**Methodology:** Utilizing a 10-class tomato leaf image dataset, I engineered 768-dimensional log-transformed RGB frequency distributions from alpha-masked images. To overcome the structural limitations of decision trees, I designed a novel XGBoost-to-XGBoost distillation pipeline. Knowledge was transferred from a high-capacity Teacher model to a shallow Student model via temperature scaling, top-m pseudo-label expansion, and dynamic sample weighting.

**Results:** In the reported configuration, the distilled student (Student-KD) achieved 80.07% accuracy and 98.93% disease recall. It took about **10.09% less inference time than the undistilled student (Student-Base)**. In a separate comparison, the teacher took about **7.7 times as long as Student-Base**. These are different comparisons; the 7.7× figure is not the speedup attributable to distillation.

## Files
* `xgbKD.py`: The main XGBoost Knowledge Distillation experimental script.
* [卒業論文.pdf](./%E5%8D%92%E6%A5%AD%E8%AB%96%E6%96%87.pdf): Full undergraduate thesis (Japanese).
