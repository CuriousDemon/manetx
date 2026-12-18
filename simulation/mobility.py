"""Canonical public API. Implement bodies; do not rename signatures."""

import math
from dataclasses import replace


def update_positions(nodes, waypoints, cfg, rng):
    """Return new node records after one tick of waypoint movement."""

    updated_nodes = []

    for node in nodes:

        # Step 1: Handle stationary nodes
        if node.speed_mps == 0:
            updated_nodes.append(replace(node))
            continue

        # Step 2: Retrieve the current waypoint
        target = waypoints.get(node.node_id)

        # Step 3: Validate the existing waypoint
        invalid_target = (
            not isinstance(target, (tuple, list))
            or len(target) != 2
            or not all(
                isinstance(coord, (int, float))
                and 0 <= coord <= cfg.area_m
                for coord in target
            )
        )

        # Step 4: Generate a valid waypoint if needed
        if invalid_target or tuple(target) == (node.x_m, node.y_m):

            target = (
                rng.uniform(0, cfg.area_m),
                rng.uniform(0, cfg.area_m)
            )

            waypoints[node.node_id] = target

        # Step 5: Extract waypoint coordinates
        target_x, target_y = target

        # Step 6: Calculate direction and distance
        dx = target_x - node.x_m
        dy = target_y - node.y_m

        distance = math.hypot(dx, dy)

        # Step 7: Calculate movement limit
        max_move = node.speed_mps * cfg.tick_s

        # Step 8: Prevent overshooting
        if distance <= max_move:

            new_x = target_x
            new_y = target_y

        else:

            fraction = max_move / distance

            new_x = node.x_m + dx * fraction
            new_y = node.y_m + dy * fraction

        # Step 9: Create a new immutable node record
        updated_node = replace(
            node,
            x_m=new_x,
            y_m=new_y
        )

        updated_nodes.append(updated_node)

    # Step 10: Return all updated nodes
    return updated_nodes
