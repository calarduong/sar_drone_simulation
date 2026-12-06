import numpy as np

from common import cells_seen, planner_scores, step_toward, bayes, resolved, lawn_target, map_size


def predict_first_look(S, start, region, unresolved, belief, centers, horizon, l=None, plan=None):
    # replay neighbor l's own public planner for `horizon` seconds and record, for each cell,
    # the first second l would look at it (-1 means not within the horizon)
    size = map_size(S)
    first = np.full(belief.size, -1, int)
    b = belief.copy()
    todo_all = unresolved.copy()
    todo = region & todo_all
    pos = np.array(start, float)
    for k in range(1, int(horizon) + 1):
        target = _next_target(S, pos, todo, todo_all, b, centers, l, plan)
        if target is None:
            break
        # fly one second, then mark the cells the camera sees for the first time
        pos, _ = step_toward(S, pos, target, size)
        seen = cells_seen(S, pos)
        new = seen[first[seen] < 0]
        first[new] = k
        # update the predicted belief as if the camera saw nobody, and drop resolved cells
        b[seen] = bayes(S, b[seen], np.zeros(seen.size, bool))
        done = seen[resolved(S, b[seen])]
        todo_all[done] = False
        todo[done] = False
    return first


def _next_target(S, pos, todo, todo_all, b, centers, l, plan):
    # pick neighbor l's next target with the same rule l uses
    if S["planner"] == "lawnmower":
        return lawn_target(S, pos, todo_all, l, plan, centers)
    if not todo.any():
        # own region finished: the planner moves on to any unresolved cell
        todo[:] = todo_all
        if not todo.any():
            return None
    return centers[np.argmax(planner_scores(S, pos, todo, b, centers))]


def message_value(S, at_risk, p_il, E_cell):
    # value of sending each cell: sum over neighbors of
    # (chance the message arrives) x (flight energy saved) x (cell at risk of a wasted look)
    v = None
    for l, mask in at_risk.items():
        term = p_il[l] * E_cell * mask
        v = term if v is None else v + term
    return v
