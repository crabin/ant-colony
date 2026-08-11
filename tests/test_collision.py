from ant_foraging.collision import CollisionMap
from ant_foraging.entities import CircleObstacle, RectObstacle


def test_world_edges_are_solid() -> None:
    collision = CollisionMap(100, 80, 4)
    assert collision.is_position_free(2.0, 2.0, 2.0)
    assert not collision.is_position_free(1.0, 2.0, 2.0)
    assert not collision.is_position_free(99.0, 40.0, 2.0)


def test_rectangle_and_circle_respect_ant_radius() -> None:
    collision = CollisionMap(
        120,
        80,
        4,
        [RectObstacle(1, 30, 20, 20, 20), CircleObstacle(2, 80, 40, 10)],
    )
    assert not collision.is_position_free(25.0, 30.0, 6.0)
    assert not collision.is_position_free(92.0, 40.0, 3.0)
    assert collision.is_position_free(60.0, 10.0, 2.0)
    assert not collision.is_probe_free(35.0, 25.0)
