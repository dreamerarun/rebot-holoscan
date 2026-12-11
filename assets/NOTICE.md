The reBot B601-DM robot description in this folder (URDF, and the USD converted from it) is derived from
ReBot_Arm_DM.urdf in https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_DM (modified here: mesh paths and
conversion to USD for Isaac Sim). It remains under the CERN Open Hardware Licence Version 2 - Weakly Reciprocal,
see LICENSE-CERN-OHL-W-2.0.txt. The MIT license of this repository does not apply to these files.

The mesh paths in `rebot_b601_dm.urdf` start with the placeholder `/path/to/ReBot_Arm_DigitalTwin_DM/`. The
committed USD already contains the geometry and the kinematics do not need the meshes, so this only matters when
you regenerate the USD with `sim/convert_urdf.py`. Clone the upstream repository and point the paths at it first:

```bash
git clone https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_DM ~/ReBot_Arm_DigitalTwin_DM
sed -i "s#/path/to/ReBot_Arm_DigitalTwin_DM/#$HOME/ReBot_Arm_DigitalTwin_DM/#g" assets/rebot_b601_dm.urdf
```
