from pathlib import Path

from manipulation.utils import ConfigureParser
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    DiagramBuilder,
    MeshcatVisualizer,
    Parser,
    RigidTransform,
    RotationMatrix,
    StartMeshcat,
)
from pydrake.multibody.parsing import (
    LoadModelDirectivesFromString,
    ProcessModelDirectives,
)

GRIPPER_POSITIONS = (-0.0025, 0.0025)
SOCKET_DEPTH = 0.040
SOCKET_ENTRANCE = (0.55, 0.0, SOCKET_DEPTH)

ASSEMBLY = """
directives:
- add_directives:
    file: package://manipulation/iiwa_and_wsg.dmd.yaml

- add_model:
    name: peg
    file: package://project_assets/peg.sdf

- add_weld:
    parent: wsg::body
    child: peg::peg_base
    X_PC:
        translation: [0.0, 0.11, 0.0]
        rotation: !Rpy {deg: [-90.0, 0.0, 0.0]}

- add_model:
    name: table
    file: package://project_assets/table.sdf
- add_weld:
    parent: world
    child: table::link
    X_PC:
        translation: [0.5, 0.0, -0.7645]
"""

def add_socket(plant, parser):
    """Weld the 40 mm-deep socket with an 11 mm bore and 3 mm chamfer."""
    socket_path = Path(__file__).resolve().parents[1] / "assets" / "socket.sdf"
    socket = parser.AddModels(str(socket_path))[0]
    plant.WeldFrames(
        plant.world_frame(),
        plant.GetFrameByName("socket_body", socket),
        RigidTransform(RotationMatrix.MakeXRotation(3.141592653589793),
                       SOCKET_ENTRANCE),
    )


def build_assembly(meshcat=None):
    """Build the Drake diagram and return it alongside the plant."""
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(
        builder, time_step=0.001
    )

    parser = Parser(plant)
    ConfigureParser(parser)
    assets = Path(__file__).resolve().parents[1] / "assets"
    parser.package_map().Add("project_assets", str(assets))

    directives = LoadModelDirectivesFromString(ASSEMBLY)
    ProcessModelDirectives(directives, parser)
    add_socket(plant, parser)
    for name, position in zip(
        ("left_finger_sliding_joint", "right_finger_sliding_joint"),
        GRIPPER_POSITIONS,
    ):
        plant.GetJointByName(name).set_default_translation(position)
    plant.Finalize()

    if meshcat is not None:
        MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat)

    return builder.Build(), plant


def main():
    meshcat = StartMeshcat()
    diagram, _ = build_assembly(meshcat)
    context = diagram.CreateDefaultContext()
    diagram.ForcedPublish(context)

    print(f"Open Meshcat: {meshcat.web_url()}")
    input("Press Enter to close Meshcat. ")


if __name__ == "__main__":
    main()
