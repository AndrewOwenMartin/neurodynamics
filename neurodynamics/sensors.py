def contact(agent1, agent2, threshold: float) -> float:
    return 1.0 if abs(agent1.position - agent2.position) <= threshold else 0.0


def distance(pos1: float, pos2: float) -> float:
    return abs(pos1 - pos2)


def self_position(agent) -> float:
    return agent.position
