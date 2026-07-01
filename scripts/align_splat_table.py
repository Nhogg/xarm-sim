import argparse
import copy

import numpy as np
import open3d as o3d


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return a rotation matrix mapping unit vector a onto unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)

    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = np.linalg.norm(v)

    if s < 1e-10:
        if c > 0:
            return np.eye(3)

        # Vectors are opposite, choose any perpendicular rotation axis
        axis = np.ndarray([1.0, 0.0, 0.0])
        if abs(a[0]) > 0.9:
            axis = np.ndarray[(0.0, 1.0, 0.0)]

        axis -= axis.dot(a) * a
        axis /= np.linalg.norm(axis)
        return -np.eye(4) + 2.0 * np.outer(axis, axis)

    vx = np.array(
            [
                [0.0, -v[2], v[1]],
                [v[2], 0.0, -v[0]],
                [-v[1], v[0], 0.0]
            ]
    )

    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))


def matrix_to_quat_xyzw(r: np.ndarray) -> np.ndarray:
      """Convert a 3x3 rotation matrix to an XYZW quaternion."""
      trace = np.trace(r)

      if trace > 0:
          s = np.sqrt(trace + 1.0) * 2.0
          w = 0.25 * s
          x = (r[2, 1] - r[1, 2]) / s
          y = (r[0, 2] - r[2, 0]) / s
          z = (r[1, 0] - r[0, 1]) / s
      else:
          i = int(np.argmax(np.diag(r)))

          if i == 0:
              s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
              w = (r[2, 1] - r[1, 2]) / s
              x = 0.25 * s
              y = (r[0, 1] + r[1, 0]) / s
              z = (r[0, 2] + r[2, 0]) / s
          elif i == 1:
              s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
              w = (r[0, 2] - r[2, 0]) / s
              x = (r[0, 1] + r[1, 0]) / s
              y = 0.25 * s
              z = (r[1, 2] + r[2, 1]) / s
          else:
              s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
              w = (r[1, 0] - r[0, 1]) / s
              x = (r[0, 2] + r[2, 0]) / s
              y = (r[1, 2] + r[2, 1]) / s
              z = 0.25 * s

      quat = np.array([x, y, z, w])
      return quat / np.linalg.norm(quat)

def pick_points(cloud: o3d.geometry.PointCloud) -> list[int]:
      print("Shift + left-click: select a tabletop point")
      print("Shift + right-click: undo")
      print("Press Q when finished")

      vis = o3d.visualization.VisualizerWithEditing()
      vis.create_window(window_name="Pick tabletop points")
      vis.add_geometry(cloud)
      vis.get_render_option().point_size = 3.0
      vis.run()
      vis.destroy_window()

      return vis.get_picked_points()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("ply")
  parser.add_argument("--voxel-size", type=float, default=0.02)
  parser.add_argument("--scale", type=float, default=1.0)
  parser.add_argument("--flip-normal", action="store_true")
  args = parser.parse_args()

  cloud = o3d.io.read_point_cloud(args.ply)
  if cloud.is_empty():
      raise SystemExit(f"Could not load points from {args.ply}")

  cloud = cloud.voxel_down_sample(args.voxel_size)
  cloud.paint_uniform_color([0.7, 0.7, 0.7])

  points = np.asarray(cloud.points)
  print(f"Loaded {len(points):,} downsampled points")
  print(f"Bounds minimum: {points.min(axis=0)}")
  print(f"Bounds maximum: {points.max(axis=0)}")

  picked_indices = pick_points(cloud)
  if len(picked_indices) < 3:
      raise SystemExit("Select at least three tabletop points.")

  selected = points[picked_indices]
  centroid = selected.mean(axis=0)

  # Least-squares plane normal: smallest singular-vector direction.
  _, _, vh = np.linalg.svd(selected - centroid)
  normal = vh[-1]

  if args.flip_normal:
      normal = -normal

  rotation = rotation_between(normal, np.array([0.0, 0.0, 1.0]))

  # Nyx applies scale and rotation before translation.
  rotated_centroid = rotation @ (args.scale * centroid)
  translation = np.array([0.0, 0.0, -rotated_centroid[2]])

  transform = np.eye(4)
  transform[:3, :3] = args.scale * rotation
  transform[:3, 3] = translation

  quat = matrix_to_quat_xyzw(rotation)

  print("\nSelected tabletop points:")
  print(selected)

  print("\nTransformation matrix:")
  print(transform)

  print("\nNyx arguments:")
  print(
      "--splat-pos "
      f"{translation[0]:.8f} {translation[1]:.8f} {translation[2]:.8f}"
  )
  print(
      "--splat-quat "
      f"{quat[0]:.8f} {quat[1]:.8f} {quat[2]:.8f} {quat[3]:.8f}"
  )
  print(f"--splat-scale {args.scale:.8f}")

  aligned = copy.deepcopy(cloud)
  aligned.transform(transform)

  frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
  o3d.visualization.draw_geometries(
      [aligned, frame],
      window_name="Tabletop aligned to Z=0",
  )


if __name__ == "__main__":
  main()


























