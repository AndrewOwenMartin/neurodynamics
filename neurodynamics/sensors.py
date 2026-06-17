def contact(agent1, agent2, threshold: float, env) -> float:
    return 1.0 if abs(env.distance(agent1.position, agent2.position)) <= threshold else 0.0


def distance(pos1: float, pos2: float, env) -> float:
    return abs(env.distance(pos1, pos2))


def self_position(agent) -> float:
    return agent.position
