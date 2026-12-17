# Source and license

A verbatim copy of the H1-2 part of Unitree's **LAFAN1 Retargeting Dataset** (downloaded 2026-11-04 from the
Hugging Face mirror `lvhaidong/LAFAN1_Retargeting_Dataset`; the official `unitreerobotics/LAFAN1_Retargeting_Dataset`
returned 401). Only `h1_2/` (40 clips) and `robot_description/h1_2/` are included; the H1 and G1 parts are not.
Nothing is modified.

- Motion: [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Ubisoft La Forge), retargeted by
  Unitree Robotics. LAFAN1 is licensed under **CC BY-NC-ND 4.0** (attribution, non-commercial, no derivatives); the
  retargeted clips derive from it, so use them non-commercially and redistribute them unmodified with this attribution.
- Unitree's files (`LICENSE`): BSD 3-Clause, Copyright (c) 2016-2024 HangZhou YuShu TECHNOLOGY CO., LTD.

Format: CSV at 30 fps; root xyz, root quaternion **xyzw**, then the 27 joints in Unitree's motor order. The leg link
offsets and limits equal CL_Assets' h1_2_magpie. Stored in Git LFS (`*.csv` under data/, `*.STL`).
