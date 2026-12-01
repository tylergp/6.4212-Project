"""Load the socket and weld its entrance frame to the scene."""

from pathlib import Path

from pydrake.all import Parser


SOCKET_PATH = Path(__file__).resolve().parents[1] / "assets" / "socket.sdf"


def add_socket(plant, parent_frame, X_PS):
    """Attach the socket at X_PS relative to parent_frame before Finalize().

    The socket body origin is the center of the mouth and +Z points inward.
    """
    model_instance = Parser(plant).AddModels(str(SOCKET_PATH))[0]
    socket_frame = plant.GetFrameByName("socket_body", model_instance)
    plant.WeldFrames(parent_frame, socket_frame, X_PS)
    return model_instance


if __name__ == "__main__":
    from pydrake.all import ModelVisualizer, StartMeshcat

    meshcat = StartMeshcat()
    visualizer = ModelVisualizer(meshcat=meshcat)
    visualizer.AddModels(filename=SOCKET_PATH)
    meshcat.SetCameraPose([0.045, -0.055, -0.065], [0, 0, 0.008])
    print(f"Open the socket preview: {meshcat.web_url()}", flush=True)
    visualizer.Run()
