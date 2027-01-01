"""An export with one fault, to see the gate fail on it: python -m evals.deploy.break_export <export folder> <new folder> --fault <name>

  swapped_outputs   legs.pt gives the left hip pitch's action to the left knee and the other way round
  swapped_default   export.yaml has the default angles of the same two joints swapped
  swapped_arms      export.yaml has the arms' two wrist poses at rest swapped
Then: python -m evals.deploy.gate --checkpoint <the good export's checkpoint> --export <new folder> --out <dir> --only parity"""
import argparse
import shutil
import sys
from pathlib import Path

import torch
import yaml

PITCH, KNEE = 1, 3  # the left hip pitch and knee, in the legs' order and the export's


class Swapped(torch.nn.Module):
    hidden_size: int
    num_layers: int

    def __init__(self, actor):
        super().__init__()
        self.actor, self.hidden_size, self.num_layers = actor, actor.hidden_size, actor.num_layers
        order = list(range(12))
        order[PITCH], order[KNEE] = KNEE, PITCH
        self.register_buffer("order", torch.tensor(order))

    def forward(self, obs: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action, h, c = self.actor(obs, h, c)
        return action[:, self.order], h, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("good", type=Path)
    ap.add_argument("broken", type=Path)
    ap.add_argument("--fault", choices=("swapped_outputs", "swapped_default", "swapped_arms"), required=True)
    a = ap.parse_args()
    shutil.copytree(a.good, a.broken)
    if a.fault == "swapped_outputs":
        torch.jit.script(Swapped(torch.jit.load(str(a.good / "legs.pt"), map_location="cpu"))).save(str(a.broken / "legs.pt"))
        return
    file = a.broken / "export.yaml"
    export = yaml.safe_load(file.read_text())
    if a.fault == "swapped_default":
        q = export["default_joint_pos"]
        q[PITCH], q[KNEE] = q[KNEE], q[PITCH]
    else:
        export["rest_pose"].reverse()
    file.write_text(yaml.safe_dump(export, sort_keys=False))


if __name__ == "__main__":
    sys.exit(main())
