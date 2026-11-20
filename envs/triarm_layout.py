def should_create_wall(robot_mode: str) -> bool:
    return robot_mode != "tri_arm"
