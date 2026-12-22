import unittest
import numpy as np
import train_camera as t


def car(length=32, width=11, height=14):
    grid = np.zeros(t.GRID, bool)
    grid[:length, :width, :height] = True
    return grid


class CameraTests(unittest.TestCase):
    def test_extents_are_last_occupied_index(self):
        np.testing.assert_array_equal(t.shape_extents(car()[None]), [[31, 10, 13]])

    def test_box_centre_projects_to_image_centre(self):
        extents = np.array([[31., 10., 14.]])
        pixels, depth = t.project(extents, (extents / 2)[:, None])
        np.testing.assert_allclose(pixels[0, 0], [112, 112], atol=1e-3)
        self.assertAlmostEqual(float(depth[0, 0]), 0, places=5)

    def test_image_and_projected_points_move_together(self):
        image = np.full((4, t.IMAGE, t.IMAGE, 1), 255, 'float32')
        image[:, 90:95, 130:135] = 0
        points = np.full((4, 1, 2), [92., 132.], 'float32')
        moved, pixels, _ = t.move_images(image, points, points, np.random.default_rng(0))
        for picture, point in zip(np.asarray(moved)[..., 0], pixels[:, 0]):
            np.testing.assert_allclose(np.argwhere(picture < 128).mean(axis=0), point, atol=.5)

    def test_iou(self):
        a, b = car(), car(width=5)
        self.assertAlmostEqual(float(t.per_example_iou(a[None], b[None])[0]), 5 / 11)


if __name__ == '__main__':
    unittest.main()
